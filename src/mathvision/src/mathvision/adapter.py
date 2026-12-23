"""Generate Harbor tasks from MATH-Vision (https://github.com/mathllm/MATH-V).

MATH-Vision (MathVision) is a benchmark of 3,040 competition math problems
that refer to a figure. Each problem, except the twelve in ``LEFT_OUT``, becomes
one Harbor task: the agent gets the problem text and the image, writes its final
answer to ``/app/answer.txt``, and the verifier scores that file with the
unmodified upstream scorer.

The question files come from the upstream repository at a pinned commit and the
images from the Hugging Face dataset ``MathLLMs/MathVision`` at a pinned
revision. All downloads are checked by SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PACKAGE_DIR / "task-template"

UPSTREAM_COMMIT = "96ba562222af7a3206b6c3cdd0cd63df1e963971"
DATASET_REVISION = "11fe880400c565c9ce3674c458227973f85452d8"
_RAW = f"https://raw.githubusercontent.com/mathllm/MATH-V/{UPSTREAM_COMMIT}/data"
_HF = f"https://huggingface.co/datasets/MathLLMs/MathVision/resolve/{DATASET_REVISION}"
# file name -> (URL, SHA-256)
SOURCES = {
    "test.jsonl": (
        f"{_RAW}/test.jsonl",
        "c6fd0741f583079854675df98b714e269f02e8f58c014f012721be6c12dd0e61",
    ),
    "testmini.jsonl": (
        f"{_RAW}/testmini.jsonl",
        "cca11ea02bcba4b66f3d3fee742bbde5c4a1612f7260c7802bcaa16f365091cf",
    ),
    "images.zip": (
        f"{_HF}/images.zip",
        "d571d5178c14e7a713c52c0131aa7be9e20bf6498e7fb3dbd400abb673c07e1f",
    ),
}
CACHE_DIR = Path.home() / ".cache" / "harbor-mathvision" / UPSTREAM_COMMIT[:12]

EXPECTED_SIZE = {"test": 3040, "testmini": 304}
TASK_PREFIX = "mathvision__"
LETTERS = "ABCDE"
# Upstream's level (1 to 5) to the difficulty in task.toml.
DIFFICULTY = {1: "easy", 2: "easy", 3: "medium", 4: "hard", 5: "hard"}

# Problems without a task, because a correct answer would score 0. None is in
# testmini. README.md has the details for each.
_REJECTED = "upstream's scorer rejects its own reference answer"
_WRONG_KEY = "the reference answer is wrong"
_NO_CHOICES = "the question needs answer choices that the data does not have"
LEFT_OUT = {
    "691": _REJECTED,
    "2804": _REJECTED,
    "2866": _REJECTED,
    "1342": _WRONG_KEY,
    "1577": _WRONG_KEY,
    "720": _NO_CHOICES,
    "780": _NO_CHOICES,
    "1294": _NO_CHOICES,
    "2424": _NO_CHOICES,
    "2455": _NO_CHOICES,
    "2563": _NO_CHOICES,
    "2622": _NO_CHOICES,
}

# References that contain a unit, such as "69{degrees}". Upstream's scorer accepts
# "69\text{ degrees}" there but not "69", so the instruction asks for the unit.
REFERENCE_HAS_UNIT = frozenset({"2947", "3007", "3008"})

_IMAGE_TAG = re.compile(r"<image\d+>")
_OPTIONS_NOTE = "The answer options are labelled A, B, C, D and E in the image."
# The two problems whose image does not show the letters.
OPTIONS_NOTES = {
    "2497": "The answer options are the rectangles A, B, C, D and E named in the question.",
    "2697": (
        "The answer options are the five figures at `<image2>`. They have no letters "
        "in the image: from left to right they are A, B, C, D and E."
    ),
}


def task_id_for(question_id: str) -> str:
    return f"{TASK_PREFIX}{int(question_id):04d}"


def options_are_in_image(options: list[str]) -> bool:
    """True when the options are just "A".."E" (upstream then omits them)."""
    return "".join(options) == LETTERS


def render_instruction(
    question: str,
    options: list[str],
    *,
    with_unit: bool = False,
    options_note: str = _OPTIONS_NOTE,
) -> str:
    """Return ``instruction.md`` for one problem."""
    template = (TEMPLATE_DIR / "instruction.md").read_text(encoding="utf-8")
    text = question + "".join(options)
    if _IMAGE_TAG.search(text):
        image_note = (
            "Its figures are in the image file `/app/image.jpg`, which you need to "
            "look at. Tags such as `<image1>` mark where each figure belongs in the "
            "text; when there are several figures, they are all in that one file."
        )
    else:
        image_note = (
            "It goes with the image file `/app/image.jpg`, which you need to look at."
        )
    if options:
        answer_note = (
            "This is a multiple-choice question with exactly one correct option. "
            "Write the letter of your answer (A, B, C, D or E) to the file "
            "`/app/answer.txt`. The file must contain that single letter and "
            "nothing else."
        )
        block = (
            options_note
            if options_are_in_image(options)
            else "\n".join(
                f"({LETTERS[index]}) {option}" for index, option in enumerate(options)
            )
        )
        options_block = f"\n\n<options>\n{block}\n</options>"
    else:
        rules = (
            "with the full name of its unit in `\\text{}` (such as `5\\text{ minutes}`) "
            "and without explanation or an equals sign."
            if with_unit
            else "without units, explanation or an equals sign."
        )
        answer_note = (
            "Write your final answer to the file `/app/answer.txt`. The file must "
            "contain only the answer itself: a number, a word, a letter or a LaTeX expression "
            f"such as `\\frac{{1}}{{3}}`, {rules} Write numbers as plain digits, "
            "without thousands separators."
        )
        options_block = ""
    # The question goes in last, so that text in it is never substituted.
    return (
        template.replace("{{IMAGE_NOTE}}", image_note)
        .replace("{{ANSWER_NOTE}}", answer_note)
        .replace("\n{{OPTIONS_BLOCK}}", options_block)
        .replace("{{QUESTION}}", question)
    )


def parse_instruction(instruction: str) -> dict:
    """Recover question and options from a generated instruction.

    Inverse of :func:`render_instruction`. Raises ``ValueError`` when the text
    does not round-trip, so a caller never works from a wrong reading.
    """
    match = re.search(
        r"<question>\n(.*)\n</question>(?:\n\n<options>\n(.*)\n</options>)?\s*\Z",
        instruction,
        re.DOTALL,
    )
    if match is None:
        raise ValueError("not a MATH-Vision task instruction")
    question, block = match.groups()
    note = _OPTIONS_NOTE
    if block is None:
        options = []
    elif block in (_OPTIONS_NOTE, *OPTIONS_NOTES.values()):
        options, note = list(LETTERS), block
    else:
        parts = re.split(r"(?:^|\n)\(([A-E])\) ", block)
        options = parts[2::2]
    if instruction not in (
        render_instruction(question, options, options_note=note),
        render_instruction(question, options, with_unit=True),
    ):
        raise ValueError("instruction does not round-trip through the parser")
    return {"question": question, "options": options}


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _check_digest(path: Path, name: str) -> None:
    digest, expected = _sha256(path), SOURCES[name][1]
    if digest != expected:
        raise ValueError(f"{path}: SHA-256 is {digest}, expected {expected} for {name}")


def fetch(name: str, data_dir: Path | None = None) -> Path:
    """Return a verified local copy of ``name``.

    Only a file whose SHA-256 matches is ever put in the cache, and a cached
    file that does not match is downloaded again.
    """
    if data_dir is not None:
        path = data_dir / name
        _check_digest(path, name)
        return path
    path = CACHE_DIR / name
    if path.is_file() and _sha256(path) == SOURCES[name][1]:
        return path
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    url = SOURCES[name][0]
    logger.info("Downloading %s", url)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            tmp.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle)
        _check_digest(tmp, name)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)
    return path


def load_split(split: str, data_dir: Path | None = None) -> list[dict]:
    """Load ``test`` or ``testmini`` as a list of dicts, ordered by id."""
    text = fetch(f"{split}.jsonl", data_dir).read_text(encoding="utf-8")
    examples = [json.loads(line) for line in text.split("\n") if line.strip()]
    if len(examples) != EXPECTED_SIZE[split]:
        raise RuntimeError(
            f"expected {EXPECTED_SIZE[split]} questions in {split}, found {len(examples)}"
        )
    return sorted(examples, key=lambda example: int(example["id"]))


def _normalize_task_id(value: str) -> str:
    value = value.strip().removeprefix("mathllm/").removeprefix(TASK_PREFIX)
    if not (value.isascii() and value.isdigit()):
        raise ValueError(f"not a MATH-Vision task id: {value!r}")
    return task_id_for(value)


class MathVisionAdapter:
    def __init__(
        self,
        output_dir: Path,
        limit: int | None = None,
        overwrite: bool = False,
        task_ids: list[str] | None = None,
        split: str = "test",
        data_dir: Path | None = None,
    ):
        """
        Args:
            output_dir: Directory to write the generated tasks to.
            limit: Generate at most this many tasks.
            overwrite: Replace task directories that already exist.
            task_ids: Only generate these tasks (``12``, ``0012`` or
                ``mathvision__0012``).
            split: ``test`` for the whole test split without the twelve
                problems in ``LEFT_OUT``, ``testmini`` for upstream's
                304-problem subset. ``parity`` is the same as ``testmini``.
            data_dir: Directory holding ``test.jsonl``, ``testmini.jsonl`` and
                ``images.zip`` (instead of downloading them).
        """
        if split == "parity":
            split = "testmini"
        if split not in EXPECTED_SIZE:
            raise ValueError(f"unknown split: {split}")
        if limit is not None and limit < 0:
            raise ValueError(f"--limit must not be negative, got {limit}")
        self.output_dir = Path(output_dir)
        self.limit = limit
        self.overwrite = overwrite
        self.task_ids = task_ids
        self.split = split
        self.data_dir = data_dir

    def _load_examples(self) -> list[dict]:
        examples = [
            example
            for example in load_split(self.split, self.data_dir)
            if example["id"] not in LEFT_OUT
        ]
        if self.task_ids:
            wanted = {_normalize_task_id(value) for value in self.task_ids}
            left_out = {
                task_id_for(value): reason
                for value, reason in LEFT_OUT.items()
                if task_id_for(value) in wanted
            }
            if left_out:
                raise ValueError(f"left out, see README.md: {left_out}")
            examples = [e for e in examples if task_id_for(e["id"]) in wanted]
            missing = wanted - {task_id_for(e["id"]) for e in examples}
            if missing:
                raise ValueError(f"unknown task ids: {sorted(missing)}")
        return examples if self.limit is None else examples[: self.limit]

    def run(self) -> None:
        examples = self._load_examples()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        written = skipped = 0
        with zipfile.ZipFile(fetch("images.zip", self.data_dir)) as images:
            for example in examples:
                task_dir = self.output_dir / task_id_for(example["id"])
                if task_dir.exists():
                    if not self.overwrite:
                        skipped += 1
                        continue
                    shutil.rmtree(task_dir)
                # Build next to the target, so that an interrupted run leaves no
                # half-written task that a later run would skip as present.
                partial = self.output_dir / f".{task_dir.name}.partial"
                shutil.rmtree(partial, ignore_errors=True)
                self._write_task(partial, example, images.read(example["image"]))
                partial.rename(task_dir)
                written += 1
        logger.info(
            "Wrote %d task(s) to %s (%d skipped, already present)",
            written,
            self.output_dir,
            skipped,
        )

    def _write_task(self, task_dir: Path, example: dict, image: bytes) -> None:
        question_id, options = example["id"], example["options"]
        answer = str(example["answer"])
        if options and (len(options) != len(LETTERS) or answer not in tuple(LETTERS)):
            raise RuntimeError(
                f"inconsistent options or answer in question {question_id}"
            )
        if not answer.strip() or "\n" in answer:
            raise RuntimeError(f"unexpected answer in question {question_id}")

        shutil.copytree(
            TEMPLATE_DIR,
            task_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

        def write(relative: str, text: str) -> None:
            # newline="\n" keeps LF endings when generating on Windows.
            with (task_dir / relative).open(
                "w", encoding="utf-8", newline="\n"
            ) as handle:
                handle.write(text)

        def template(relative: str) -> str:
            return (TEMPLATE_DIR / relative).read_text(encoding="utf-8")

        write(
            "instruction.md",
            render_instruction(
                example["question"],
                options,
                with_unit=question_id in REFERENCE_HAS_UNIT,
                options_note=OPTIONS_NOTES.get(question_id, _OPTIONS_NOTE),
            ),
        )
        write(
            "task.toml",
            template("task.toml")
            .replace("{task_id}", f"{int(question_id):04d}")
            .replace("{subject}", example["subject"])
            .replace("{level}", str(example["level"]))
            .replace("{difficulty}", DIFFICULTY[example["level"]]),
        )
        write(
            "tests/task_data.json",
            json.dumps(
                {
                    "id": question_id,
                    "answer": answer,
                    "options": options,
                    "level": example["level"],
                    "subject": example["subject"],
                },
                indent=2,
            )
            + "\n",
        )
        write(
            "solution/solve.sh",
            template("solution/solve.sh").replace("{{ANSWER}}", answer),
        )
        (task_dir / "environment" / "image.jpg").write_bytes(image)
        for script in ("solution/solve.sh", "tests/test.sh"):
            (task_dir / script).chmod(0o755)
