"""Generate Harbor tasks from MultiChallenge (https://arxiv.org/abs/2501.17399).

MultiChallenge tests the last reply of a multi-turn conversation. Each of the
266 conversations of the Hugging Face dataset ``ScaleAI/MultiChallenge`` becomes
one Harbor task: the agent gets the conversation as ``/app/conversation.json``,
writes the assistant's next reply to ``/app/reply.txt``, and the verifier asks
an LLM judge, with upstream's prompt, whether that reply meets the criterion.

The dataset is pinned to a revision and checked by SHA-256. It has no reference
replies, so the oracle's replies are kept next to this file in
``oracle_replies.jsonl``.
"""

from __future__ import annotations

import collections
import hashlib
import json
import logging
import shutil
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PACKAGE_DIR / "task-template"
ORACLE_REPLIES = PACKAGE_DIR / "oracle_replies.jsonl"

DATASET_REVISION = "670fd81f270314d0f8f82b34fcfe2187fd28f699"
DATA_FILE = "test-00000-of-00001.parquet"
DATA_URL = (
    "https://huggingface.co/datasets/ScaleAI/MultiChallenge/resolve/"
    f"{DATASET_REVISION}/data/{DATA_FILE}"
)
DATA_SHA256 = "2711646aba61f814823297714aaf757e3a1b71c66c501402231de48490650515"
CACHE_DIR = Path.home() / ".cache" / "harbor-multichallenge" / DATASET_REVISION[:12]

TASK_PREFIX = "multichallenge__"
AXIS_SIZES = {
    "INFERENCE_MEMORY": 109,
    "INSTRUCTION_RETENTION": 69,
    "SELF_COHERENCE": 48,
    "RELIABLE_VERSION_EDITING": 40,
}
EXPECTED_SIZE = sum(AXIS_SIZES.values())
SPLITS = ("test", "parity")
# The same number per axis, so that the mean reward of the parity subset equals
# upstream's overall score, which is the mean of the four axis scores.
PARITY_PER_AXIS = 30
PARITY_SEED = 42


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(data_dir: Path | None = None) -> Path:
    """Return a verified local copy of the dataset's parquet file.

    Only a file whose SHA-256 matches is ever put in the cache, and a cached
    file that does not match is downloaded again.
    """
    if data_dir is not None:
        path = data_dir / DATA_FILE
        if (digest := _sha256(path)) != DATA_SHA256:
            raise ValueError(f"{path}: SHA-256 is {digest}, expected {DATA_SHA256}")
        return path
    path = CACHE_DIR / DATA_FILE
    if path.is_file() and _sha256(path) == DATA_SHA256:
        return path
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", DATA_URL)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with (
            urllib.request.urlopen(DATA_URL, timeout=120) as response,
            tmp.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle)
        if (digest := _sha256(tmp)) != DATA_SHA256:
            raise ValueError(f"{DATA_URL}: SHA-256 is {digest}, expected {DATA_SHA256}")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)
    return path


def _check(example: dict) -> None:
    question_id, conversation = example["question_id"], example["conversation"]
    roles = [message["role"] for message in conversation]
    if len(roles) % 2 == 0 or roles != ["user", "assistant"] * (len(roles) // 2) + [
        "user"
    ]:
        raise RuntimeError(f"unexpected roles in question {question_id}: {roles}")
    if example["num_turns"] != len(roles):
        raise RuntimeError(f"num_turns does not match in question {question_id}")
    if example["pass_criteria"] not in ("YES", "NO") or not example["target_question"]:
        raise RuntimeError(f"unexpected criterion in question {question_id}")


def load_examples(data_dir: Path | None = None) -> list[dict]:
    """Load the 266 conversations in dataset order.

    Each has ``question_id``, ``axis``, ``conversation`` (a list of messages
    with ``role`` and ``content``), ``target_question``, ``pass_criteria`` and
    ``num_turns``.
    """
    examples = []
    for row in pq.read_table(fetch(data_dir)).to_pylist():
        conversation = row["conversation"]
        if isinstance(conversation, dict):  # stored as a struct of two lists
            conversation = [
                {"role": role, "content": content}
                for role, content in zip(
                    conversation["role"], conversation["content"], strict=True
                )
            ]
        examples.append({**row, "conversation": conversation})
    for example in examples:
        _check(example)
    if len({example["question_id"] for example in examples}) != EXPECTED_SIZE:
        raise RuntimeError(f"expected {EXPECTED_SIZE} distinct question ids")
    sizes = collections.Counter(example["axis"] for example in examples)
    if sizes != AXIS_SIZES:
        raise RuntimeError(f"unexpected questions per axis: {dict(sizes)}")
    return examples


def parity_ids(examples: list[dict]) -> set[str]:
    """The parity subset: PARITY_PER_AXIS questions of each axis.

    Within an axis the questions are ordered by the SHA-256 of
    ``"<seed>:<question_id>"`` and the first ones are taken, so the choice does
    not depend on the Python version or on the order of the data.
    """
    chosen: set[str] = set()
    for axis in AXIS_SIZES:
        ids = [e["question_id"] for e in examples if e["axis"] == axis]
        ids.sort(
            key=lambda i: hashlib.sha256(f"{PARITY_SEED}:{i}".encode()).hexdigest()
        )
        chosen.update(ids[:PARITY_PER_AXIS])
    return chosen


def load_oracle_replies() -> dict[str, str]:
    lines = ORACLE_REPLIES.read_text(encoding="utf-8").split("\n")
    rows = [json.loads(line) for line in lines if line]
    return {row["question_id"]: row["reply"] for row in rows}


def task_id_for(question_id: str) -> str:
    return f"{TASK_PREFIX}{question_id}"


class MultichallengeAdapter:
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
            task_ids: Only generate these tasks (upstream question ids, with or
                without the ``multichallenge__`` prefix).
            split: ``test`` for all 266 conversations, ``parity`` for the
                120-question parity subset.
            data_dir: Directory holding the dataset's parquet file (instead of
                downloading it).
        """
        if split not in SPLITS:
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
            chosen = parity_ids(examples)
            examples = [e for e in examples if e["question_id"] in chosen]
        if self.task_ids:
            wanted = {
                value.strip().removeprefix("scaleai/").removeprefix(TASK_PREFIX)
                for value in self.task_ids
            }
            examples = [e for e in examples if e["question_id"] in wanted]
            missing = wanted - {e["question_id"] for e in examples}
            if missing:
                raise ValueError(f"unknown task ids: {sorted(missing)}")
        return examples if self.limit is None else examples[: self.limit]

    def run(self) -> None:
        examples = self._load_examples()
        replies = load_oracle_replies()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        written = skipped = 0
        for example in examples:
            task_dir = self.output_dir / task_id_for(example["question_id"])
            if task_dir.exists():
                if not self.overwrite:
                    skipped += 1
                    continue
                shutil.rmtree(task_dir)
            # Build next to the target, so that an interrupted run leaves no
            # half-written task that a later run would skip as present.
            partial = self.output_dir / f".{task_dir.name}.partial"
            shutil.rmtree(partial, ignore_errors=True)
            self._write_task(partial, example, replies[example["question_id"]])
            partial.rename(task_dir)
            written += 1
        logger.info(
            "Wrote %d task(s) to %s (%d skipped, already present)",
            written,
            self.output_dir,
            skipped,
        )

    def _write_task(self, task_dir: Path, example: dict, reply: str) -> None:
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

        def dump(relative: str, value: object) -> None:
            write(relative, json.dumps(value, indent=2, ensure_ascii=False) + "\n")

        write(
            "task.toml",
            (TEMPLATE_DIR / "task.toml")
            .read_text(encoding="utf-8")
            .replace("{task_id}", example["question_id"])
            .replace("{axis}", example["axis"].lower().replace("_", "-"))
            .replace("{num_turns}", str(example["num_turns"])),
        )
        dump("environment/conversation.json", example["conversation"])
        dump(
            "tests/task_data.json",
            {
                "question_id": example["question_id"],
                "axis": example["axis"],
                "target_question": example["target_question"],
                "pass_criteria": example["pass_criteria"],
            },
        )
        write("solution/reply.txt", reply)
        for script in ("solution/solve.sh", "tests/test.sh"):
            (task_dir / script).chmod(0o755)
