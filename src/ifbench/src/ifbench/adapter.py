"""Adapter that converts IFBench into Harbor task directories.

IFBench (Pyatkin et al., NeurIPS 2025 D&B) is a single-turn instruction-following
benchmark: 300 prompts, each carrying one or two verifiable output constraints
drawn from 58 out-of-distribution constraint types. Every constraint has a
Python verification function in the upstream ``ifbench`` package.

One Harbor task is generated per upstream prompt, except the prompts listed in
``EXCLUDED_KEYS``. The agent writes its response
to ``/app/response.txt`` and the verifier runs the unmodified upstream
verification functions on that file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import shutil
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

UPSTREAM_REPO = "https://github.com/allenai/IFBench"
# Data and verifier are pinned to the same upstream commit.
UPSTREAM_COMMIT = "36e538d6c7fd293a810c662db36f2e359f87855d"
DATA_URL = (
    "https://raw.githubusercontent.com/allenai/IFBench/"
    f"{UPSTREAM_COMMIT}/data/IFBench_test.jsonl"
)
EXPECTED_TASK_COUNT = 300
# SHA-256 of data/IFBench_test.jsonl at UPSTREAM_COMMIT.
DATA_SHA256 = "d2ada7da94a38cfe406351614c4e686846ed2da6d1b339db95fa5ead19554a4a"

# Upstream prompts excluded from the adapted dataset, keyed by upstream ``key``.
# Each entry is a prompt whose constraints contradict each other, so no response
# follows all of them (no response passes strict scoring).
EXCLUDED_KEYS: dict[str, str] = {
    "105": (
        "format:options + format:newline contradict each other: the options "
        "checker accepts only 'I know' / 'I don't know' (words separated by a "
        "space), while the newline checker requires every word on its own line. "
        "Loose scoring can still be passed by a contrived response such as "
        "'I\\nI know', because each constraint is checked against a different "
        "trimmed variant, but that response follows neither constraint."
    ),
}

TASK_PREFIX = "ifbench__"

# Parity experiments were run on every adapted task, so the parity split is the
# full dataset. Set PARITY_SIZE to an integer to use a seeded subset instead.
PARITY_SEED = 42
PARITY_SIZE: int | None = None

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PACKAGE_DIR / "task-template"
ORACLE_PATH = PACKAGE_DIR / "oracle_responses.jsonl"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "harbor-ifbench" / UPSTREAM_COMMIT


def task_id_for(key: str) -> str:
    """Stable, registry-safe task ID for an upstream ``key`` (``"0"``..``"299"``)."""
    return f"{TASK_PREFIX}{int(key):03d}"


def _normalize_task_id(raw: str) -> str:
    """Accept ``7``, ``007`` or ``ifbench__007`` and return the canonical ID."""
    value = raw.strip().lower()
    value = value.removeprefix(TASK_PREFIX)
    if not value.isdigit():
        raise ValueError(f"Unrecognized task ID: {raw!r}")
    return task_id_for(value)


class IFBenchAdapter:
    def __init__(
        self,
        output_dir: Path,
        limit: int | None = None,
        overwrite: bool = False,
        task_ids: list[str] | None = None,
        split: str = "full",
        data_file: Path | None = None,
        **kwargs,
    ):
        """
        Args:
            output_dir: Directory to write the generated tasks to.
            limit: Maximum number of tasks to generate.
            overwrite: Whether to overwrite existing task directories.
            task_ids: Task IDs to generate (``ifbench__007``, ``007`` or ``7``).
            split: ``"full"`` (all adapted tasks) or ``"parity"`` (the parity
                set, which is the same tasks unless ``PARITY_SIZE`` is set).
            data_file: Local copy of upstream ``IFBench_test.jsonl``. Downloaded
                from the pinned upstream commit when omitted.
        """
        self.output_dir = Path(output_dir)
        self.limit = limit
        self.overwrite = overwrite
        self.task_ids = task_ids
        self.split = split
        self.data_file = Path(data_file) if data_file else None

    # ------------------------------------------------------------------ data

    def _load_examples(self) -> list[dict]:
        path = self.data_file or self._download_data()
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != DATA_SHA256:
            raise ValueError(
                f"{path} is not upstream IFBench_test.jsonl at commit "
                f"{UPSTREAM_COMMIT}: SHA-256 {digest}, expected {DATA_SHA256}"
            )
        examples = [
            json.loads(line)
            for line in payload.decode("utf-8").splitlines()
            if line.strip()
        ]
        keys = [example["key"] for example in examples]
        if len(set(keys)) != len(keys):
            raise ValueError("Upstream data contains duplicate keys")
        if len(examples) != EXPECTED_TASK_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_TASK_COUNT} upstream examples in {path}, "
                f"found {len(examples)}"
            )
        examples = [e for e in examples if str(e["key"]) not in EXCLUDED_KEYS]
        examples.sort(key=lambda example: int(example["key"]))
        return examples

    def _download_data(self) -> Path:
        target = DEFAULT_CACHE_DIR / "IFBench_test.jsonl"
        if target.exists() and target.stat().st_size > 0:
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading IFBench data from %s", DATA_URL)
        tmp = target.with_suffix(".tmp")
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            tmp.write_bytes(response.read())
        tmp.replace(target)
        return target

    @staticmethod
    def _load_oracle_responses() -> dict[str, str]:
        responses: dict[str, str] = {}
        if not ORACLE_PATH.exists():
            return responses
        with ORACLE_PATH.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    responses[str(row["key"])] = row["response"]
        return responses

    @staticmethod
    def parity_task_ids(examples: list[dict]) -> set[str]:
        """Parity task IDs: every task, or a seeded sample if PARITY_SIZE is set."""
        ids = sorted(task_id_for(example["key"]) for example in examples)
        if PARITY_SIZE is None or len(ids) <= PARITY_SIZE:
            return set(ids)
        return set(random.Random(PARITY_SEED).sample(ids, PARITY_SIZE))

    def _select(self, examples: list[dict]) -> list[dict]:
        selected = examples
        if self.split == "parity":
            parity_ids = self.parity_task_ids(examples)
            selected = [e for e in selected if task_id_for(e["key"]) in parity_ids]
        if self.task_ids:
            wanted = {_normalize_task_id(task_id) for task_id in self.task_ids}
            known = {task_id_for(e["key"]) for e in examples}
            excluded = sorted(wanted & {task_id_for(key) for key in EXCLUDED_KEYS})
            if excluded:
                reasons = "; ".join(
                    f"{task_id_for(key)}: {reason}"
                    for key, reason in EXCLUDED_KEYS.items()
                    if task_id_for(key) in excluded
                )
                raise ValueError(f"Task excluded from the adapted dataset. {reasons}")
            unknown = sorted(wanted - known)
            if unknown:
                raise ValueError(f"Unknown task IDs: {', '.join(unknown)}")
            selected = [e for e in selected if task_id_for(e["key"]) in wanted]
        if self.limit is not None:
            if self.limit < 0:
                raise ValueError(f"--limit must not be negative, got {self.limit}")
            selected = selected[: self.limit]
        return selected

    # ------------------------------------------------------------ generation

    def run(self) -> None:
        examples = self._load_examples()
        oracle = self._load_oracle_responses()
        selected = self._select(examples)

        missing = [e["key"] for e in selected if str(e["key"]) not in oracle]
        if missing:
            raise ValueError(
                f"No oracle response for {len(missing)} task(s): "
                f"{', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}. "
                f"Expected them in {ORACLE_PATH.name}."
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        written = skipped = 0
        for example in selected:
            task_id = task_id_for(example["key"])
            task_dir = self.output_dir / task_id
            if task_dir.exists():
                if not self.overwrite:
                    skipped += 1
                    continue
                shutil.rmtree(task_dir)
            self._write_task(task_dir, task_id, example, oracle[str(example["key"])])
            written += 1
        logger.info(
            "Wrote %d task(s) to %s (%d skipped, already present)",
            written,
            self.output_dir,
            skipped,
        )

    def _write_task(
        self, task_dir: Path, task_id: str, example: dict, oracle_response: str
    ) -> None:
        shutil.copytree(
            TEMPLATE_DIR,
            task_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

        # instruction.md: the upstream prompt, verbatim, inside a fixed wrapper.
        instruction_path = task_dir / "instruction.md"
        instruction = instruction_path.read_text(encoding="utf-8")
        instruction_path.write_text(
            instruction.replace("{{PROMPT}}", example["prompt"]),
            encoding="utf-8",
            newline="\n",
        )

        # task.toml
        toml_path = task_dir / "task.toml"
        toml_path.write_text(
            toml_path.read_text(encoding="utf-8").replace(
                "{task_id}", task_id[len(TASK_PREFIX) :]
            ),
            encoding="utf-8",
            newline="\n",
        )

        # tests/Dockerfile: pin the upstream verifier commit.
        dockerfile_path = task_dir / "tests" / "Dockerfile"
        dockerfile_path.write_text(
            dockerfile_path.read_text(encoding="utf-8").replace(
                "{{UPSTREAM_COMMIT}}", UPSTREAM_COMMIT
            ),
            encoding="utf-8",
            newline="\n",
        )

        # tests/task_data.json: exactly the upstream record the verifier needs.
        task_data = {
            "key": example["key"],
            "prompt": example["prompt"],
            "instruction_id_list": example["instruction_id_list"],
            "kwargs": example["kwargs"],
        }
        (task_dir / "tests" / "task_data.json").write_text(
            json.dumps(task_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        # solution/response.txt: byte-exact oracle response copied by solve.sh.
        (task_dir / "solution" / "response.txt").write_bytes(
            oracle_response.encode("utf-8")
        )

        for script in (
            task_dir / "solution" / "solve.sh",
            task_dir / "tests" / "test.sh",
        ):
            script.chmod(0o755)
