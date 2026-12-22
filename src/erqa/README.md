# ERQA → Harbor Adapter

## Overview

ERQA (Embodied Reasoning QA) is Google DeepMind's benchmark of multiple-choice questions about robot and first-person images. This adapter turns each question into a Harbor task.

- Code and data: [embodiedreasoning/ERQA](https://github.com/embodiedreasoning/ERQA), used at commit `5bba488252c5b345a43335bfb9239b6bf12bd91c`. Its LICENSE is CC BY 4.0.
- Size: 400 tasks, one per record of `data/erqa.tfrecord`. All answers are A, B, C or D (123, 96, 98 and 83 questions).
- Question types (8): Spatial Reasoning 84, Action Reasoning 72, Trajectory Reasoning 66, State Estimation 55, Task Reasoning 38, Multi-view Reasoning 37, Pointing 34, Other 14.
- Images: 287 questions have one image, 113 have two to sixteen.
- Task ids are `erqa__NNN`, where NNN is the 0-based position of the record (000 to 399). Harbor task names are `embodiedreasoning/erqa__NNN`.
- Reward: 1 for the correct letter, otherwise 0, so the mean reward is ERQA accuracy.
- Change from upstream: images are files that the agent has to open, and the answer is written to a file, instead of one chat message with images and a text response.

## What is ERQA?

ERQA was released with Gemini Robotics ([Gemini Robotics Team, arXiv 2503.20020](https://arxiv.org/abs/2503.20020)) to measure the kind of understanding a robot needs: spatial relations, trajectories, the state of objects, which action comes next, and matching points across views. Text and images are interleaved at given positions.

The upstream harness (`eval_harness.py`) sends one chat completion per question, removes every "." from the response, strips and lower-cases it, and requires it to equal the reference letter. Every question already ends with the request to answer with the letter only.

## Adapter Features

- Downloads `erqa.tfrecord` of the pinned commit and caches it in `~/.cache/harbor-erqa/<first 12 characters of the commit>/`. A download goes into the cache only if its SHA-256 matches, and a cached file that does not match is downloaded again. `--data-file` reads a local copy instead, with the same check.
- `src/erqa/tfrecord.py` reads the file in plain Python, so generating the tasks does not need TensorFlow. For all 400 records its output is identical to TensorFlow's. The per-record checksums are not read, because the SHA-256 of the whole file is checked.
- The images are copied byte for byte to `/app/images/image_1.jpg`, `image_2.jpg`, and so on. Tags such as `<image_1>` in `instruction.md` mark the position of each image in the question, in the order upstream uses.
- `tests/verify.py` makes upstream's comparison: `B`, `b`, `B.` and a trailing line break all count for reference B; `(B)`, `**B**` and `B. Left` do not. It writes 1 or 0 to `/logs/verifier/reward.txt` and the details to `/logs/verifier/erqa_result.json`.
- A missing file or one over 64 KiB scores 0. If the verifier itself fails, it exits non-zero and writes no reward. One leading byte-order mark is dropped.
- Two containers per task (`[verifier] environment_mode = "separate"`). The agent's container is `python:3.12-slim` pinned by digest with the images in `/app/images`: no reference answer, no grader. The verifier's container (`tests/Dockerfile`) is the same base with the task's `tests/`. Only `/app/answer.txt` is carried over, so nothing the agent does to its own container reaches grading.
- The verifier uses only the Python standard library, so nothing is installed in either image and grading needs no network.
- Oracle: `solve.sh` writes the reference letter.
- Parity agent: `erqa_parity_agent.py` (`erqa-llm`) rebuilds upstream's interleaved message from `instruction.md` and the images in the task container, sends it to an OpenAI-compatible endpoint and writes the whole response to `/app/answer.txt`. It takes `api_base` and `max_tokens`. If there is no response after the retries it raises an error, so the trial is reported as invalid and not as a wrong answer.

## Generated Task Structure

```
erqa/
└── erqa__000/
    ├── task.toml
    ├── instruction.md
    ├── environment/
    │   ├── Dockerfile
    │   └── images/              # image_1.jpg, image_2.jpg, ...
    ├── solution/
    │   └── solve.sh
    └── tests/
        ├── Dockerfile           # verifier image
        ├── test.sh
        ├── verify.py
        └── task_data.json
```

The adapter directory:

```
src/erqa/
├── README.md
├── adapter_metadata.json
├── parity_experiment.json
├── pyproject.toml
├── uv.lock
├── run_erqa.yaml                 # oracle by default
├── run_erqa_parity.yaml          # parity agent and model settings
├── erqa_parity_agent.py          # single-request agent used for parity
├── parity/
│   ├── run_original.py           # original side: upstream eval_harness.py, unedited
│   ├── aggregate.py              # scores, invalid trials, id checks, mean ± sample SEM, overlap
│   ├── rescore.py                # re-grades saved outputs with the tasks' verifier
│   ├── requirements-original.txt # package versions on the original side
│   └── standard_agent_task_names.txt
└── src/erqa/
    ├── __init__.py
    ├── adapter.py
    ├── main.py
    ├── tfrecord.py
    └── task-template/
```

## Run Evaluation / Harness

### Running with Datasets Registry

Once the dataset is published:

```bash
harbor run -d embodiedreasoning/erqa -a <agent> -m <model>
harbor run -t embodiedreasoning/erqa__000 -a <agent> -m <model>
```

### Using Job Configurations

From the adapters repository root, after generating the tasks:

```bash
harbor run -c src/erqa/run_erqa.yaml               # oracle on all 400 tasks
harbor run -p datasets/erqa -a <agent> -m <model>
```

### Running Individual Trial

```bash
harbor trial start -p datasets/erqa/erqa__000 -a <agent> -m <model>
```

## Usage: Create Task Directories

```bash
cd src/erqa
uv run erqa --output-dir ../../datasets/erqa
```

Flags: `--output-dir`, `--limit N`, `--overwrite`, `--task-ids 7 008 erqa__009` and `--data-file PATH` (a local copy of the pinned `erqa.tfrecord`). An unknown or malformed task id or a negative `--limit` is an error.

## Comparison with Original Benchmark (Parity)

| Agent | Model | Metric | Number of Runs | Dataset Size | Original Performance | Harbor Performance |
|-------|-------|--------|----------------|--------------|----------------------|--------------------|
| erqa-llm@1.0.0 | anthropic/claude-haiku-5.5-20261007 | accuracy (%) | 3 | 399 (99.75% of 400) | 60.57 ± 0.17 | 61.40 ± 0.77 |

Values after ± are sample SEM. Per-run scores (%): original 60.90, 60.40, 60.40; Harbor 60.90, 60.40, 62.91. The run ranges overlap.

ERQA has no agent harness, so parity compares upstream's evaluation code with a Harbor agent that sends the same request. On the original side, `parity/run_original.py` imports the unedited `eval_harness.py` and runs its `main()`, which reads the record, interleaves text and images, sends the request and scores the response. To run in parallel and keep one result per question, it calls `main()` once per question on a file with that single record, and wraps two functions of the imported module to record their results: `query_openai`, where a response without content also becomes an empty string (upstream would stop on it; none occurred), and `print_summary`. On the Harbor side, `erqa_parity_agent.py` rebuilds the interleaved question from `instruction.md`, reads the images from the task container, sends the same request and writes the whole response to `/app/answer.txt`.

For all 400 questions the two requests have the same structure, text, image order and parameters. The image pixels are not identical: upstream decodes the JPEGs with TensorFlow and the agent with Pillow before both re-encode them as PNG, and the two decoders round differently (mean difference about 1.1 of 255 levels, at most 23).

Both sides use `anthropic/claude-haiku-5.5-20261007` through OpenRouter with temperature 0 (upstream's value) and `--max_tokens 4096`. Upstream's default is 300 tokens; this model reasons before it answers, and at 300 many responses came back empty in a trial run, so the limit was raised on both sides before the first reported run. The provider was not pinned. All 2,394 requests were served by one provider (Claude Platform on AWS).

**Question 074 is not part of parity.** Upstream re-encodes its 3072×4080 image as a PNG that is 14.4 MB in base64 (13.8 MB on the Harbor side), over the 10 MB limit of this model's API, so the request is rejected on the original side in every run and would be on the Harbor side too. Upstream leaves failed requests out of its score. The task is in the dataset, passes the oracle, and another model (`google/gemini-3.5-flash-lite`) answered the same request.

Each Harbor run has 399 scored trials and no exceptions. One earlier attempt at original run 3 ended without results when the disk of the machine filled up, and was started again. Harbor run 2 was interrupted after 327 scored trials when a time limit on the machine stopped it; `harbor job resume` kept those and ran the 72 questions that had no result. No scored trial was repeated and no completed run was dropped.

`parity/aggregate.py` leaves a Harbor trial with an exception or without a reward, and an original-side row whose request got no response, out of the score and reports it as invalid. A run counts as complete only when each of the 399 questions has exactly one scored result, and the range overlap is computed only when every run is complete.

`parity/rescore.py` grades every saved output again with the tasks' own `tests/verify.py`, without calling a model. The result is the same for all 1,197 original-side responses and all 1,197 Harbor answers.

Original side:

```bash
pip install -r src/erqa/parity/requirements-original.txt
git clone https://github.com/embodiedreasoning/ERQA
git -C ERQA checkout 5bba488252c5b345a43335bfb9239b6bf12bd91c
export OPENAI_API_KEY=<key for the endpoint> OPENAI_BASE_URL=https://openrouter.ai/api/v1
python src/erqa/parity/run_original.py --upstream-dir ERQA --output-dir out/run1 \
    --model anthropic/claude-haiku-5.5-20261007 --max-tokens 4096
```

Harbor side, from the adapters repository root (the agent needs Pillow in Harbor's environment: `uv tool install harbor --with pillow`):

```bash
(cd src/erqa && uv run erqa --output-dir ../../datasets/erqa)
export OPENAI_API_KEY=<key for the endpoint>
PYTHONPATH="$PWD/src/erqa:$PWD/src/erqa/src" harbor run -c src/erqa/run_erqa_parity.yaml
```

Summary and re-grading:

```bash
python src/erqa/parity/aggregate.py --original out/run1 out/run2 out/run3 \
    --harbor jobs/<job1> jobs/<job2> jobs/<job3>
python src/erqa/parity/rescore.py --tasks-dir datasets/erqa \
    --original out/run1 out/run2 out/run3 --harbor jobs/<job1> jobs/<job2> jobs/<job3>
```

Links: adapter PR (added when the pull request is open), dataset PR (added when the pull request is open). The parity, oracle and standard-agent result files are at [emeraldant/harbor-datasets, branch `parity-results`](https://github.com/emeraldant/harbor-datasets/tree/parity-results/adapters/erqa), because `harborframework/parity-experiments` on Hugging Face currently rejects every push (the repository is over the 1,000,000-file limit).

### Verification

- Oracle on all 400 tasks on Daytona, with the task files exactly as in the dataset: 400/400, every trial with a separate verifier container and a task digest equal to `dataset.toml`. 365 passed in the first job. 35 trials there and 6 in the first rerun never started (sandbox-start timeouts) and passed when rerun; no trial scored 0.
- Data: the plain-Python reader gives the same questions, answers, image bytes, image positions and question types as TensorFlow for all 400 records.
- Verifier self-check on all 400 tasks: the reference letter, its lower-case form with a full stop and a line break, and the letter with a byte-order mark score 1; a wrong letter, the letter in parentheses, an empty file, a missing file and a 70 KB file score 0.
- Five probe trials in Docker with an agent that writes a fixed answer to `erqa__000`: the reference answer scores 1, also with a UTF-8 byte-order mark; a wrong answer and a missing file score 0; and a wrong answer from an agent that also wrote its own `/logs/verifier/reward.txt`, replaced `python3` and created a fake `/tests/test.sh` scores 0. A search of the agent's container found no grader, solution or task data.

### Standard agent run

Parity uses a custom agent, so the tasks were also run with a standard Harbor agent, to check that they work for an agent that has to read the instruction, open the files and write the answer file itself.

| Agent | Model | Tasks | Runs | Score | Errors | Cost |
|---|---|---|---|---|---|---|
| `claude-code@2.1.355` | `anthropic/claude-sonnet-5.6` (OpenRouter) | 50 | 1 | 90.0% (45/50) | 0 | $1.18 |

The 50 tasks are a random sample (seed 42) of the parity tasks, listed in `parity/standard_agent_task_names.txt`. Every trial wrote a single letter. This is one run with a different model and set-up, not a parity number.

The machine that ran Harbor reaches the internet only through a proxy with its own CA, so for this run the agent's image was the pinned base image plus that CA certificate, proxy variables, Node.js, npm, curl and procps, with host networking. The instructions, tests, solutions and verifier image were the dataset's.

## Notes & Caveats

- Scoring is upstream's exact match. An agent that writes more than the letter, such as `B. Left`, scores 0 even if the letter is right; the instruction says that the file must contain the letter and nothing else.
- The agent must be able to look at image files. A text-only agent can only guess.
- **Parity run order.** The adapter guide asks for one full run on both sides before going to three. Here the three original-side runs were finished before the first Harbor run started, and the only small trial beforehand (12 questions) was on the original side. No adaptation error turned up in the Harbor runs, so nothing had to be repeated.
- Retries differ between the two sides. The agent tries a request up to three times. Upstream adds its own loops for rate limits and connection errors on top of the OpenAI client's retries. This matters only when requests fail: apart from question 074, every request of the reported runs got a response on both sides.
- The images and questions are upstream's, by the Gemini Robotics Team, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The changes made here are that the images are separate files with tags at their positions in the text, and that instructions on where to write the answer are added.
- Records 161 and 263 are the same question with the same answer. Both are kept, as upstream counts both.
- For 183 one-image questions the data gives no image position; upstream then puts the image before the text, and so does the adapter.
- Network access is not restricted in `task.toml`. Standard agents need the network to install themselves and reach their model, and `no-network` and `allowlist` both make trials fail at start on the Daytona account used here. The dataset is public on GitHub, so an agent could look an answer up. Nothing about the answer is in the agent's container. Runs that need to rule this out should block the network in their environment.

## Installation / Prerequisites

- Harbor (`uv tool install harbor`; the runs above used 0.28.0), and Docker or another supported environment provider.
- `uv` for the adapter, which has no dependencies outside the Python standard library.
- Network access to GitHub when tasks are generated (unless `--data-file` is used) and to Docker Hub when images are built.
- For parity: an API key for an OpenAI-compatible endpoint in `OPENAI_API_KEY`, Pillow in Harbor's environment, and for the original side a checkout of upstream with its Python dependencies (TensorFlow among them).

## Troubleshooting

- Reward 0 with the right letter in `answer_file` of `erqa_result.json`: the file contains more than the letter.
- `SHA-256 is ..., expected ...` when generating: the TFRecord file is not the one of the pinned commit.
- `ModuleNotFoundError: PIL` from the parity agent: Pillow is missing in Harbor's environment.
- Docker Hub rate limits (HTTP 429) during large runs: every task builds two images from the same pinned `python:3.12-slim` digest, so pull it once before starting (`docker pull python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`).

## Citation

```bibtex
@misc{geminiroboticsteam2025geminirobotics,
  title={Gemini Robotics: Bringing AI into the Physical World},
  author={{Gemini Robotics Team}},
  year={2025},
  eprint={2503.20020},
  archivePrefix={arXiv},
  primaryClass={cs.RO}
}
```

## Authors & Contributions

This adapter is developed and maintained by Rohit Lakshman (40897758+emeraldant@users.noreply.github.com).

Issues and pull requests are welcome in the [adapters repository](https://github.com/harbor-index/adapters).
