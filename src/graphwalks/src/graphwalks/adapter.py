"""Generate Harbor tasks from GraphWalks.

GraphWalks (https://huggingface.co/datasets/openai/graphwalks) is OpenAI's
multi-hop, long-context reasoning benchmark. Each question gives a directed
graph as an edge list and asks for the parents of a node or for the nodes that
a breadth-first search reaches at an exact depth. Each question becomes one
Harbor task: the agent reads the unmodified prompt from ``/app/prompt.txt``,
writes ``Final Answer: [...]`` to ``/app/answer.txt``, and the verifier scores
the F1 of the two node sets with the code published on the dataset card.

The data are the two parquet files of the dataset at a pinned revision, checked
by SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PACKAGE_DIR / "task-template"

HF_REVISION = "be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7"
BASE_URL = f"https://huggingface.co/datasets/openai/graphwalks/resolve/{HF_REVISION}"
CACHE_DIR = Path.home() / ".cache" / "harbor-graphwalks" / HF_REVISION[:12]

# split -> (file, SHA-256, number of questions, task id prefix)
SPLITS = {
    "128k_and_shorter": (
        "graphwalks_128k_and_shorter.parquet",
        "54036036c91d8e04bb2a5fcd9e36f8e2a852cacece5dfc2b1ee40e3a6182b516",
        750,
        "graphwalks__",
    ),
    "256k_to_1mil": (
        "graphwalks_256k_to_1mil.parquet",
        "537879431c72a42e3b500f80efc3047e7facb90390b6063d33679b4320985911",
        400,
        "graphwalks-long__",
    ),
}
# Parity uses every PARITY_STRIDE-th question of the first split.
PARITY_STRIDE = 5

_NODE = re.compile(r"[0-9a-f]{10}")


def task_id_for(index: int, split: str = "128k_and_shorter") -> str:
    """Task id of the question at 0-based row ``index`` of the split's file."""
    return f"{SPLITS[split][3]}{index:04d}"


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(split: str, data_dir: Path | None = None) -> Path:
    """Return a verified local copy of the split's parquet file.

    Only a file whose SHA-256 matches is ever put in the cache, and a cached
    file that does not match is downloaded again.
    """
    name, expected, _, _ = SPLITS[split]

    def check(path: Path) -> None:
        digest = _sha256(path)
        if digest != expected:
            raise ValueError(f"{path}: SHA-256 is {digest}, expected {expected}")

    if data_dir is not None:
        path = Path(data_dir) / name
        check(path)
        return path
    path = CACHE_DIR / name
    if path.is_file() and _sha256(path) == expected:
        return path
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{name}"
    logger.info("Downloading %s", url)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
            with tmp.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        check(tmp)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)
    return path


def iter_examples(split: str, data_dir: Path | None = None):
    """Yield the questions of ``split`` in file order, a few rows at a time."""
    expected = SPLITS[split][2]
    file = pq.ParquetFile(fetch(split, data_dir))
    if file.metadata.num_rows != expected:
        raise RuntimeError(
            f"expected {expected} questions, found {file.metadata.num_rows}"
        )
    index = 0
    for batch in file.iter_batches(batch_size=16):
        for row in batch.to_pylist():
            yield {"index": index, **row}
            index += 1


def _parse_index(value: str, split: str) -> int:
    value = value.strip().removeprefix(SPLITS[split][3])
    if not (value.isascii() and value.isdigit()):
        raise ValueError(f"not a task id of split {split}: {value!r}")
    return int(value)


class GraphWalksAdapter:
    def __init__(
        self,
        output_dir: Path,
        limit: int | None = None,
        overwrite: bool = False,
        task_ids: list[str] | None = None,
        split: str = "128k_and_shorter",
        data_dir: Path | None = None,
        **kwargs,
    ):
        """
        Args:
            output_dir: Directory to write the generated tasks to.
            limit: Generate at most this many tasks.
            overwrite: Replace task directories that already exist.
            task_ids: Only generate these tasks (``7``, ``0007`` or
                ``graphwalks__0007``).
            split: ``128k_and_shorter`` (750 questions), ``256k_to_1mil``
                (400 questions) or ``parity`` (questions 0, 5, 10, ... of
                ``128k_and_shorter``).
            data_dir: Directory with the parquet files (instead of
                downloading them).
        """
        if limit is not None and limit < 0:
            raise ValueError(f"--limit must not be negative, got {limit}")
        stride = 1
        if split == "parity":
            split, stride = "128k_and_shorter", PARITY_STRIDE
        if split not in SPLITS:
            raise ValueError(
                f"unknown split {split!r}, expected one of {[*SPLITS, 'parity']}"
            )
        self.output_dir = Path(output_dir)
        self.limit = limit
        self.overwrite = overwrite
        self.split = split
        self.data_dir = data_dir
        indices = range(0, SPLITS[split][2], stride)
        if task_ids:
            wanted = {_parse_index(value, split) for value in task_ids}
            missing = wanted - set(indices)
            if missing:
                raise ValueError(f"unknown task ids: {sorted(missing)}")
            indices = sorted(wanted)
        self.indices = list(indices)[:limit]

    def run(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        wanted = set(self.indices)
        written = skipped = 0
        if wanted:
            for example in iter_examples(self.split, self.data_dir):
                if example["index"] > self.indices[-1]:
                    break
                if example["index"] not in wanted:
                    continue
                task_dir = self.output_dir / task_id_for(example["index"], self.split)
                if task_dir.exists():
                    if not self.overwrite:
                        skipped += 1
                        continue
                    shutil.rmtree(task_dir)
                # Build next to the target, so that an interrupted run leaves no
                # half-written task that a later run would skip as present.
                partial = self.output_dir / f".{task_dir.name}.partial"
                shutil.rmtree(partial, ignore_errors=True)
                self._write_task(partial, task_dir.name, example)
                partial.rename(task_dir)
                written += 1
        logger.info(
            "Wrote %d task(s) to %s (%d skipped, already present)",
            written,
            self.output_dir,
            skipped,
        )

    def _write_task(self, task_dir: Path, task_id: str, example: dict) -> None:
        nodes = example["answer_nodes"]
        prompt, problem_type = example["prompt"], example["problem_type"]
        if problem_type not in ("bfs", "parents"):
            raise RuntimeError(f"{task_id}: unknown problem type {problem_type!r}")
        if len(set(nodes)) != len(nodes) or not all(map(_NODE.fullmatch, nodes)):
            raise RuntimeError(f"{task_id}: unexpected reference nodes")
        if not prompt.isascii() or "\r" in prompt:
            raise RuntimeError(f"{task_id}: unexpected characters in the prompt")

        shutil.copytree(
            TEMPLATE_DIR,
            task_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

        def write(relative: str, text: str) -> None:
            # newline="\n" keeps LF endings when generating on Windows.
            with (task_dir / relative).open("w", encoding="utf-8", newline="\n") as out:
                out.write(text)

        def template(relative: str) -> str:
            return (TEMPLATE_DIR / relative).read_text(encoding="utf-8")

        write("environment/prompt.txt", prompt)
        write(
            "instruction.md",
            template("instruction.md").replace("{{CHARS}}", f"{len(prompt):,}"),
        )
        write(
            "task.toml",
            template("task.toml")
            .replace("{task_id}", task_id)
            .replace("{problem_type}", problem_type)
            .replace("{prompt_chars}", str(len(prompt))),
        )
        write(
            "tests/task_data.json",
            json.dumps(
                {
                    "id": task_id,
                    "split": self.split,
                    "index": example["index"],
                    "problem_type": problem_type,
                    "prompt_chars": len(prompt),
                    "date_added": example["date_added"],
                    "answer_nodes": nodes,
                },
                indent=2,
            )
            + "\n",
        )
        write(
            "solution/solve.sh",
            template("solution/solve.sh").replace("{{NODES}}", ", ".join(nodes)),
        )
        for script in ("solution/solve.sh", "tests/test.sh"):
            (task_dir / script).chmod(0o755)
