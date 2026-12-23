"""Generate Harbor tasks from ChartMuseum (https://github.com/Liyan06/ChartMuseum).

ChartMuseum asks questions about real-world chart images. Each of the 1,000
questions of its test split becomes one Harbor task: the agent gets the
question and the image and writes a short answer to ``/app/answer.txt``. The
verifier compares it with the reference answer with upstream's LLM judge.

The questions and images come from the Hugging Face dataset
``lytang/ChartMuseum`` at a pinned revision. Every file is checked by SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import shutil
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PACKAGE_DIR / "task-template"

DATASET_REVISION = "462d46deb187d8a40c5a9de4e69e14f1df982e58"
DATASET_URL = (
    f"https://huggingface.co/datasets/lytang/ChartMuseum/resolve/{DATASET_REVISION}"
)
TEST_FILE = "data/test-00000-of-00001-d549f7069f75a077.parquet"
TEST_SHA256 = "9d33f64cf90fabcb8a6dfa61b094450e8addee1d1e5211f20183b80db2fb0393"
CACHE_DIR = Path.home() / ".cache" / "harbor-chartmuseum" / DATASET_REVISION[:12]
DOWNLOAD_WORKERS = 8

EXPECTED_SIZE = 1000
TASK_PREFIX = "chartmuseum__"

PARITY_SIZE = 200
PARITY_SEED = 42


def task_id_for(index: int) -> str:
    return f"{TASK_PREFIX}{index:04d}"


def image_name_for(example: dict) -> str:
    """Neutral file name: many upstream names describe the chart or its source."""
    return "image" + Path(example["image"]).suffix


def render_instruction(question: str, image_name: str) -> str:
    """Return ``instruction.md`` for one question."""
    template = (TEMPLATE_DIR / "instruction.md").read_text(encoding="utf-8")
    # The question goes in last, so that text in it is never substituted.
    return template.replace("{{IMAGE_NAME}}", image_name).replace(
        "{{QUESTION}}", question
    )


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_checksums() -> dict[str, str]:
    """Path in the dataset repository -> SHA-256, for every file that is read."""
    text = (PACKAGE_DIR / "images.sha256").read_text(encoding="utf-8")
    pairs = (line.split("  ", 1) for line in text.splitlines())
    return {TEST_FILE: TEST_SHA256, **{path: digest for digest, path in pairs}}


def _check_digest(path: Path, name: str, expected: str) -> None:
    digest = _sha256(path)
    if digest != expected:
        raise ValueError(f"{path}: SHA-256 is {digest}, expected {expected} for {name}")


def fetch(name: str, expected: str, data_dir: Path | None = None) -> Path:
    """Return a verified local copy of the dataset file ``name``.

    Only a file whose SHA-256 matches is ever put in the cache, and a cached
    file that does not match is downloaded again.
    """
    if data_dir is not None:
        path = data_dir / name
        _check_digest(path, name, expected)
        return path
    path = CACHE_DIR / name
    if path.is_file() and _sha256(path) == expected:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{DATASET_URL}/{urllib.parse.quote(name)}"
    logger.debug("Downloading %s", url)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            tmp.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle)
        _check_digest(tmp, name, expected)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)
    return path


def load_examples(data_dir: Path | None = None) -> list[dict]:
    """Load the test split in file order, with the row number as ``index``."""
    rows = pq.read_table(fetch(TEST_FILE, TEST_SHA256, data_dir)).to_pylist()
    if len(rows) != EXPECTED_SIZE:
        raise RuntimeError(f"expected {EXPECTED_SIZE} questions, found {len(rows)}")
    return [{**row, "index": index} for index, row in enumerate(rows)]


def parity_indices(examples: list[dict]) -> set[int]:
    """Fixed subset of PARITY_SIZE questions with the split's reasoning types.

    Each reasoning type gets its proportional share (largest remainder), drawn
    with a fixed seed. The result is listed in ``parity/parity_question_ids.txt``.
    """
    groups: dict[str, list[int]] = {}
    for example in examples:
        groups.setdefault(example["reasoning_type"], []).append(example["index"])
    names = sorted(groups)
    shares = {n: PARITY_SIZE * len(groups[n]) / len(examples) for n in names}
    counts = {n: int(shares[n]) for n in names}
    by_remainder = sorted(names, key=lambda n: counts[n] - shares[n])
    for name in by_remainder[: PARITY_SIZE - sum(counts.values())]:
        counts[name] += 1
    rng = random.Random(PARITY_SEED)
    return {i for n in names for i in rng.sample(sorted(groups[n]), counts[n])}


def _normalize_task_id(value: str) -> str:
    value = value.strip().removeprefix("lytang/").removeprefix(TASK_PREFIX)
    if not (value.isascii() and value.isdigit()):
        raise ValueError(f"not a ChartMuseum task id: {value!r}")
    return task_id_for(int(value))


class ChartMuseumAdapter:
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
                ``chartmuseum__0012``).
            split: ``test`` for all 1,000 questions, ``parity`` for the fixed
                200-question subset used for parity.
            data_dir: Local copy of the dataset repository (``data/`` and
                ``images/``) to read instead of downloading.
        """
        if split not in ("test", "parity"):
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
        examples = load_examples(self.data_dir)
        if self.split == "parity":
            keep = parity_indices(examples)
            examples = [e for e in examples if e["index"] in keep]
        if self.task_ids:
            wanted = {_normalize_task_id(value) for value in self.task_ids}
            examples = [e for e in examples if task_id_for(e["index"]) in wanted]
            missing = wanted - {task_id_for(e["index"]) for e in examples}
            if missing:
                raise ValueError(f"unknown task ids: {sorted(missing)}")
        return examples if self.limit is None else examples[: self.limit]

    def run(self) -> None:
        examples = self._load_examples()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if not self.overwrite:
            new = [
                e
                for e in examples
                if not (self.output_dir / task_id_for(e["index"])).exists()
            ]
        else:
            new = examples
        checksums = load_checksums()
        names = sorted({example["image"] for example in new})
        logger.info("Reading %d image(s) for %d task(s)", len(names), len(new))
        with ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool:
            paths = pool.map(lambda n: fetch(n, checksums[n], self.data_dir), names)
            images = dict(zip(names, paths, strict=True))
        for example in new:
            task_dir = self.output_dir / task_id_for(example["index"])
            # Build next to the target, so that an interrupted run leaves no
            # half-written task that a later run would skip as present.
            partial = self.output_dir / f".{task_dir.name}.partial"
            shutil.rmtree(partial, ignore_errors=True)
            self._write_task(partial, example, images[example["image"]])
            if task_dir.exists():
                shutil.rmtree(task_dir)
            partial.rename(task_dir)
        logger.info(
            "Wrote %d task(s) to %s (%d skipped, already present)",
            len(new),
            self.output_dir,
            len(examples) - len(new),
        )

    def _write_task(self, task_dir: Path, example: dict, image: Path) -> None:
        question, answer = example["question"], example["answer"]
        if not question.strip() or not answer.strip() or "\n" in answer:
            raise RuntimeError(f"unexpected question or answer in row {example}")
        image_name = image_name_for(example)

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

        write("instruction.md", render_instruction(question, image_name))
        write(
            "task.toml",
            template("task.toml")
            .replace("{task_id}", f"{example['index']:04d}")
            .replace("{reasoning_type}", example["reasoning_type"]),
        )
        write(
            "environment/Dockerfile",
            template("environment/Dockerfile").replace("{image_name}", image_name),
        )
        write(
            "tests/task_data.json",
            json.dumps(
                {
                    "index": example["index"],
                    "hash": example["hash"],
                    "question": question,
                    "answer": answer,
                    "reasoning_type": example["reasoning_type"],
                    "source": example["source"],
                    "upstream_image": example["image"],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
        )
        write(
            "solution/solve.sh",
            template("solution/solve.sh").replace("{{ANSWER}}", answer),
        )
        shutil.copyfile(image, task_dir / "environment" / image_name)
        for script in ("solution/solve.sh", "tests/test.sh"):
            (task_dir / script).chmod(0o755)
