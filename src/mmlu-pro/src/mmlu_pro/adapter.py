"""Generate Harbor tasks from MMLU-Pro (https://github.com/TIGER-AI-Lab/MMLU-Pro).

MMLU-Pro is a multiple-choice benchmark: 12,032 test questions in 14 subject
categories, most with ten answer options. Each test question becomes one Harbor
task. The agent writes the letter of its answer to ``/app/answer.txt`` and the
verifier compares it with the reference letter.

The data is read from the Hugging Face dataset ``TIGER-Lab/MMLU-Pro`` at a
pinned revision, so regenerating the tasks always gives the same result.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import shutil
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PACKAGE_DIR / "task-template"

DATASET_REPO = "TIGER-Lab/MMLU-Pro"
DATASET_REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
DATA_URL = (
    f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}"
    "/data/{split}-00000-of-00001.parquet"
)
CACHE_DIR = Path.home() / ".cache" / "harbor-mmlu-pro" / DATASET_REVISION

EXPECTED_TEST_SIZE = 12032
# SHA-256 of the test parquet file at DATASET_REVISION (the LFS object id that
# Hugging Face lists for that revision). The adapter reads only the test split;
# the validation split (upstream's few-shot examples) is used only by the
# parity agent, through parity/cot_examples.json.
DATA_SHA256 = {
    "test": "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
}
TASK_PREFIX = "mmlu-pro__"
LETTERS = "ABCDEFGHIJ"

# Parity subset: a fixed number of questions per category, drawn with a fixed
# seed from the question ids of that category in ascending order.
PARITY_SEED = 42
PARITY_PER_CATEGORY = 30

_OPTION_RE = re.compile(r"\n\(([A-J])\) ")


def task_id_for(question_id: int) -> str:
    return f"{TASK_PREFIX}{int(question_id):05d}"


def clean_options(options: list[str]) -> list[str]:
    """Drop the "N/A" placeholder options, as upstream ``preprocess`` does."""
    return [option for option in options if option != "N/A"]


def render_instruction(category: str, question: str, options: list[str]) -> str:
    """Return ``instruction.md`` for one question."""
    template = (TEMPLATE_DIR / "instruction.md").read_text(encoding="utf-8")
    option_lines = "\n".join(
        f"({LETTERS[index]}) {option}" for index, option in enumerate(options)
    )
    return (
        template.replace("{{CATEGORY}}", category)
        .replace("{{LAST_LETTER}}", LETTERS[len(options) - 1])
        .replace("{{QUESTION}}", question)
        .replace("{{OPTIONS}}", option_lines)
    )


def parse_instruction(instruction: str) -> dict:
    """Recover category, question and options from a generated instruction.

    Inverse of :func:`render_instruction`. Raises ``ValueError`` when the text
    does not round-trip, so a caller never works from a wrong reading.
    """
    category_match = re.search(r"multiple-choice question about (.+?)\.", instruction)
    q_open, q_close = "<question>\n", "\n</question>"
    o_open, o_close = "<options>\n", "\n</options>"
    try:
        question = instruction[
            instruction.index(q_open) + len(q_open) : instruction.index(q_close)
        ]
        block = instruction[
            instruction.rindex(o_open) + len(o_open) : instruction.rindex(o_close)
        ]
    except ValueError as exc:
        raise ValueError("not an MMLU-Pro task instruction") from exc
    if category_match is None:
        raise ValueError("no category in instruction")

    # Option markers are taken in order: "(A) " first, then the next "(B) "
    # at a line start, and so on. The round-trip check below rejects any
    # reading that an option containing such a marker would throw off.
    rest = "\n" + block
    starts: list[tuple[int, int]] = []
    for match in _OPTION_RE.finditer(rest):
        if len(starts) < len(LETTERS) and match.group(1) == LETTERS[len(starts)]:
            starts.append((match.start(), match.end()))
    options = [
        rest[end : starts[index + 1][0] if index + 1 < len(starts) else len(rest)]
        for index, (_, end) in enumerate(starts)
    ]

    parsed = {
        "category": category_match.group(1),
        "question": question,
        "options": options,
    }
    if not options or render_instruction(**parsed) != instruction:
        raise ValueError("instruction does not round-trip through the parser")
    return parsed


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_digest(path: Path, split: str) -> None:
    digest = _sha256(path)
    if digest != DATA_SHA256[split]:
        raise ValueError(
            f"{path} is not the {split} split of {DATASET_REPO} at revision "
            f"{DATASET_REVISION}: SHA-256 {digest}, expected {DATA_SHA256[split]}"
        )


def _download(split: str) -> Path:
    """Return the cached file of ``split``, downloading it if needed.

    Only a file whose SHA-256 matches is ever put in the cache. A cached file
    that does not match (for example one left by an older version) is
    downloaded again.
    """
    path = CACHE_DIR / f"{split}.parquet"
    if path.is_file() and _sha256(path) == DATA_SHA256[split]:
        return path
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    url = DATA_URL.format(split=split)
    logger.info("Downloading %s", url)
    tmp = path.with_suffix(".tmp")
    try:
        with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
            tmp.write_bytes(response.read())
        _check_digest(tmp, split)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)
    return path


def load_split(split: str, data_dir: Path | None = None) -> list[dict]:
    """Load the ``test`` split as a list of dicts, in file order."""
    import pyarrow.parquet as pq

    path = data_dir / f"{split}.parquet" if data_dir else _download(split)
    _check_digest(path, split)
    return pq.read_table(path).to_pylist()


def parity_question_ids(examples: list[dict]) -> set[int]:
    by_category: dict[str, list[int]] = {}
    for example in examples:
        by_category.setdefault(example["category"], []).append(example["question_id"])
    selected: set[int] = set()
    rng = random.Random(PARITY_SEED)
    for category in sorted(by_category):
        ids = sorted(by_category[category])
        selected.update(rng.sample(ids, min(PARITY_PER_CATEGORY, len(ids))))
    return selected


def _normalize_task_id(value: str) -> str:
    value = value.strip()
    if value.startswith(TASK_PREFIX):
        value = value[len(TASK_PREFIX) :]
    if not value.isdigit():
        raise ValueError(f"not an MMLU-Pro task id: {value!r}")
    return task_id_for(int(value))


class MMLUProAdapter:
    def __init__(
        self,
        output_dir: Path,
        limit: int | None = None,
        overwrite: bool = False,
        task_ids: list[str] | None = None,
        split: str = "full",
        data_dir: Path | None = None,
        **kwargs,
    ):
        """
        Args:
            output_dir: Directory to write the generated tasks to.
            limit: Generate at most this many tasks.
            overwrite: Replace task directories that already exist.
            task_ids: Only generate these tasks (``70``, ``00070`` or
                ``mmlu-pro__00070``).
            split: ``full`` for all test questions, ``parity`` for the fixed
                parity subset.
            data_dir: Directory holding ``test.parquet`` (instead of
                downloading the pinned revision).
        """
        if split not in ("full", "parity"):
            raise ValueError(f"unknown split: {split}")
        self.output_dir = Path(output_dir)
        self.limit = limit
        self.overwrite = overwrite
        self.task_ids = task_ids
        self.split = split
        self.data_dir = data_dir

    def _load_examples(self) -> list[dict]:
        examples = load_split("test", self.data_dir)
        if len(examples) != EXPECTED_TEST_SIZE:
            raise RuntimeError(
                f"expected {EXPECTED_TEST_SIZE} test questions, found {len(examples)}"
            )
        examples.sort(key=lambda example: example["question_id"])
        if self.split == "parity":
            keep = parity_question_ids(examples)
            examples = [e for e in examples if e["question_id"] in keep]
        if self.task_ids:
            wanted = {_normalize_task_id(value) for value in self.task_ids}
            examples = [e for e in examples if task_id_for(e["question_id"]) in wanted]
            missing = wanted - {task_id_for(e["question_id"]) for e in examples}
            if missing:
                raise ValueError(f"unknown task ids: {sorted(missing)}")
        if self.limit is not None:
            if self.limit < 0:
                raise ValueError(f"--limit must not be negative, got {self.limit}")
            examples = examples[: self.limit]
        return examples

    def run(self) -> None:
        examples = self._load_examples()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        written = skipped = 0
        for example in examples:
            task_id = task_id_for(example["question_id"])
            task_dir = self.output_dir / task_id
            if task_dir.exists():
                if not self.overwrite:
                    skipped += 1
                    continue
                shutil.rmtree(task_dir)
            self._write_task(task_dir, example)
            written += 1
        logger.info(
            "Wrote %d task(s) to %s (%d skipped, already present)",
            written,
            self.output_dir,
            skipped,
        )

    def _write_task(self, task_dir: Path, example: dict) -> None:
        options = clean_options(example["options"])
        answer = example["answer"]
        answer_index = example["answer_index"]
        if (
            not isinstance(answer_index, int)
            or not 0 <= answer_index < len(options)
            or LETTERS[answer_index] != answer
        ):
            raise RuntimeError(f"inconsistent answer for question {example['question_id']}")

        shutil.copytree(
            TEMPLATE_DIR,
            task_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        question_id = f"{int(example['question_id']):05d}"

        def write(relative: str, text: str) -> None:
            # newline="\n" keeps LF endings when generating on Windows.
            with (task_dir / relative).open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)

        write(
            "instruction.md",
            render_instruction(example["category"], example["question"], options),
        )
        task_toml = (TEMPLATE_DIR / "task.toml").read_text(encoding="utf-8")
        write(
            "task.toml",
            task_toml.replace("{task_id}", question_id).replace(
                "{category}", example["category"]
            ),
        )
        write(
            "tests/task_data.json",
            json.dumps(
                {
                    "question_id": example["question_id"],
                    "category": example["category"],
                    "src": example["src"],
                    "n_options": len(options),
                    "answer": answer,
                    "answer_index": answer_index,
                },
                indent=2,
            )
            + "\n",
        )
        solve = (TEMPLATE_DIR / "solution" / "solve.sh").read_text(encoding="utf-8")
        write("solution/solve.sh", solve.replace("{{ANSWER}}", answer))
        for script in ("solution/solve.sh", "tests/test.sh"):
            (task_dir / script).chmod(0o755)
