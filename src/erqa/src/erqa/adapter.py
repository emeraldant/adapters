"""Generate Harbor tasks from ERQA (https://github.com/embodiedreasoning/ERQA).

ERQA (Embodied Reasoning QA) is a benchmark of 400 multiple-choice questions
about real robot and first-person images. Each question becomes one Harbor
task: the agent gets the question and its images, writes one letter to
``/app/answer.txt``, and the verifier compares it with the reference letter.

The data is ``data/erqa.tfrecord`` of the upstream repository at a pinned
commit, checked by SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import urllib.request
from pathlib import Path

from .tfrecord import parse_example, read_records

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = PACKAGE_DIR / "task-template"

UPSTREAM_COMMIT = "5bba488252c5b345a43335bfb9239b6bf12bd91c"
DATA_FILE = "erqa.tfrecord"
DATA_URL = (
    "https://raw.githubusercontent.com/embodiedreasoning/ERQA/"
    f"{UPSTREAM_COMMIT}/data/{DATA_FILE}"
)
DATA_SHA256 = "1974f5e587eac144cc3ba325477477b8ad6a56c22ce4e419c34229520b4c93e2"
CACHE_DIR = Path.home() / ".cache" / "harbor-erqa" / UPSTREAM_COMMIT[:12]

EXPECTED_SIZE = 400
TASK_PREFIX = "erqa__"
LETTERS = ("A", "B", "C", "D")

_IMAGE_TAG = re.compile(r"<image_(\d+)>")


def task_id_for(index: int) -> str:
    """Task id of the record at 0-based position ``index`` in the TFRecord."""
    return f"{TASK_PREFIX}{index:03d}"


def interleave(question: str, n_images: int, visual_indices: list[int]) -> list:
    """Order text and images as upstream ``eval_harness.py`` ``main()`` does.

    Returns a list of text segments (``str``) and 0-based image numbers
    (``int``). ``visual_indices[i]`` is the character position in the question
    at which image ``i`` belongs; without positions the images come first.
    """
    if visual_indices and len(visual_indices) != n_images:
        # Upstream would zip() the two lists and silently drop images.
        raise ValueError("number of visual indices and images differ")
    if not any(visual_indices):
        return [*range(n_images), question]
    contents: list = []
    last_pos = 0
    for number, index in sorted(enumerate(visual_indices), key=lambda pair: pair[1]):
        if index > len(question):
            raise ValueError("visual index beyond the end of the question")
        if index > 0:
            segment = question[last_pos:index]
            if segment:
                contents.append(segment)
            last_pos = index
        contents.append(number)
    if last_pos < len(question):
        contents.append(question[last_pos:])
    return contents


def render_instruction(contents: list) -> str:
    """Return ``instruction.md`` for a list made by :func:`interleave`."""
    template = (TEMPLATE_DIR / "instruction.md").read_text(encoding="utf-8")
    n_images = sum(isinstance(item, int) for item in contents)
    if n_images == 1:
        image_note = (
            "The question goes with the image `/app/images/image_1.jpg`, which you "
            "need to look at. The tag `<image_1>` marks where it belongs in the "
            "question."
        )
    else:
        image_note = (
            f"The question goes with {n_images} images, `/app/images/image_1.jpg` to "
            f"`/app/images/image_{n_images}.jpg`, which you need to look at. The tags "
            f"`<image_1>` to `<image_{n_images}>` mark where each one belongs in the "
            "question."
        )
    question = "".join(
        f"<image_{item + 1}>" if isinstance(item, int) else item for item in contents
    )
    return (
        template.replace("{{WHAT}}", "an image" if n_images == 1 else "a set of images")
        .replace("{{IMAGE_NOTE}}", image_note)
        .replace("{{QUESTION}}", question)
    )


def parse_instruction(instruction: str) -> list:
    """Recover the interleaved contents from a generated instruction.

    Inverse of :func:`render_instruction`. Raises ``ValueError`` when the text
    does not round-trip, so a caller never works from a wrong reading.
    """
    match = re.search(r"<question>\n(.*)\n</question>\s*\Z", instruction, re.DOTALL)
    if match is None:
        raise ValueError("not an ERQA task instruction")
    contents: list = []
    for position, part in enumerate(_IMAGE_TAG.split(match.group(1))):
        if position % 2:
            contents.append(int(part) - 1)
        elif part:
            contents.append(part)
    if render_instruction(contents) != instruction:
        raise ValueError("instruction does not round-trip through the parser")
    return contents


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _check_digest(path: Path) -> None:
    digest = _sha256(path)
    if digest != DATA_SHA256:
        raise ValueError(f"{path}: SHA-256 is {digest}, expected {DATA_SHA256}")


def fetch(data_file: Path | None = None) -> Path:
    """Return a verified local copy of the TFRecord file.

    Only a file whose SHA-256 matches is ever put in the cache, and a cached
    file that does not match is downloaded again.
    """
    if data_file is not None:
        _check_digest(data_file)
        return data_file
    path = CACHE_DIR / DATA_FILE
    if path.is_file() and _sha256(path) == DATA_SHA256:
        return path
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", DATA_URL)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with urllib.request.urlopen(DATA_URL, timeout=120) as response:  # noqa: S310
            with tmp.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        _check_digest(tmp)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)
    return path


def load_examples(data_file: Path | None = None) -> list[dict]:
    examples = []
    for index, record in enumerate(read_records(fetch(data_file).read_bytes())):
        features = parse_example(record)
        labels = [value.decode("utf-8") for value in features.get("question_type", [])]
        examples.append(
            {
                "index": index,
                "question": features["question"][0].decode("utf-8"),
                "answer": features["answer"][0].decode("utf-8"),
                "images": features["image/encoded"],
                "visual_indices": features.get("visual_indices", []),
                # Upstream reports accuracy by the first label only.
                "question_type": labels[0] if labels else "Unknown",
                "question_type_labels": labels,
            }
        )
    if len(examples) != EXPECTED_SIZE:
        raise RuntimeError(f"expected {EXPECTED_SIZE} questions, found {len(examples)}")
    return examples


def _parse_index(value: str) -> int:
    value = value.strip().removeprefix(TASK_PREFIX)
    if not (value.isascii() and value.isdigit()):
        raise ValueError(f"not an ERQA task id: {value!r}")
    return int(value)


class ERQAAdapter:
    def __init__(
        self,
        output_dir: Path,
        limit: int | None = None,
        overwrite: bool = False,
        task_ids: list[str] | None = None,
        data_file: Path | None = None,
        **kwargs,
    ):
        """
        Args:
            output_dir: Directory to write the generated tasks to.
            limit: Generate at most this many tasks.
            overwrite: Replace task directories that already exist.
            task_ids: Only generate these tasks (``7``, ``007`` or
                ``erqa__007``).
            data_file: Local ``erqa.tfrecord`` (instead of downloading it).
        """
        if limit is not None and limit < 0:
            raise ValueError(f"--limit must not be negative, got {limit}")
        self.output_dir = Path(output_dir)
        self.limit = limit
        self.overwrite = overwrite
        self.task_ids = task_ids
        self.data_file = data_file

    def _load_examples(self) -> list[dict]:
        examples = load_examples(self.data_file)
        if self.task_ids:
            wanted = {_parse_index(value) for value in self.task_ids}
            missing = wanted - {example["index"] for example in examples}
            if missing:
                raise ValueError(f"unknown task ids: {sorted(missing)}")
            examples = [e for e in examples if e["index"] in wanted]
        return examples if self.limit is None else examples[: self.limit]

    def run(self) -> None:
        examples = self._load_examples()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        written = skipped = 0
        for example in examples:
            task_dir = self.output_dir / task_id_for(example["index"])
            if task_dir.exists():
                if not self.overwrite:
                    skipped += 1
                    continue
                shutil.rmtree(task_dir)
            # Build next to the target, so that an interrupted run leaves no
            # half-written task that a later run would skip as present.
            partial = self.output_dir / f".{task_dir.name}.partial"
            shutil.rmtree(partial, ignore_errors=True)
            self._write_task(partial, example)
            partial.rename(task_dir)
            written += 1
        logger.info(
            "Wrote %d task(s) to %s (%d skipped, already present)",
            written,
            self.output_dir,
            skipped,
        )

    def _write_task(self, task_dir: Path, example: dict) -> None:
        index, answer, images = example["index"], example["answer"], example["images"]
        if answer not in LETTERS:
            raise RuntimeError(f"unexpected answer {answer!r} in question {index}")
        if not images or not all(image.startswith(b"\xff\xd8\xff") for image in images):
            raise RuntimeError(f"question {index} has no images or a non-JPEG image")
        if _IMAGE_TAG.search(example["question"]):
            raise RuntimeError(f"question {index} already contains an image tag")
        contents = interleave(
            example["question"], len(images), example["visual_indices"]
        )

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

        write("instruction.md", render_instruction(contents))
        write(
            "task.toml",
            template("task.toml")
            .replace("{task_id}", f"{index:03d}")
            .replace("{question_type}", example["question_type"].lower()),
        )
        write(
            "tests/task_data.json",
            json.dumps(
                {
                    "index": index,
                    "answer": answer,
                    "question_type": example["question_type"],
                    "question_type_labels": example["question_type_labels"],
                    "n_images": len(images),
                },
                indent=2,
            )
            + "\n",
        )
        write(
            "solution/solve.sh",
            template("solution/solve.sh").replace("{{ANSWER}}", answer),
        )
        image_dir = task_dir / "environment" / "images"
        image_dir.mkdir()
        for number, image in enumerate(images, start=1):
            (image_dir / f"image_{number}.jpg").write_bytes(image)
        for script in ("solution/solve.sh", "tests/test.sh"):
            (task_dir / script).chmod(0o755)
