# GraphWalks → Harbor Adapter

## Overview

GraphWalks is OpenAI's long-context, multi-hop reasoning benchmark. The model gets a directed graph as a list of edges and has to return a set of nodes: the parents of a node, or the nodes a breadth-first search reaches at an exact depth. This adapter turns its questions into Harbor tasks.

- Data and grading code: [openai/graphwalks](https://huggingface.co/datasets/openai/graphwalks) (MIT), pinned to revision `be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7`. This revision has the corrected answers and the clearer BFS wording of 2026-02-27.
- Size: 750 tasks, one per row of `graphwalks_128k_and_shorter.parquet`: 400 `parents` and 350 `bfs` questions with prompts of 2,709 to 219,589 characters.
- The second file, `graphwalks_256k_to_1mil.parquet` (400 questions, prompts up to about 1.75 million characters), can be generated with `--split 256k_to_1mil`. It is not part of the registry dataset because of its size.
- Task ids are `graphwalks__NNNN`, where NNNN is the 0-based row number (`graphwalks-long__NNNN` for the second file). Harbor task names are `openai/graphwalks__NNNN`.
- Reward: the F1 score between the returned and the reference node set, a number from 0 to 1, computed with the code on the dataset card. The mean reward is the benchmark's mean F1.
- Change from upstream: the prompt is a file, `/app/prompt.txt`, instead of a chat message (see Notes).

## What is GraphWalks?

GraphWalks was published with GPT-4.1 ([OpenAI, April 2025](https://openai.com/index/gpt-4-1/)) to test whether a model can reason across a long context rather than find one passage in it. Each prompt has worked examples, then a graph whose nodes are 10-character hexadecimal strings, then one operation. The dataset card says the prompt is "mean to be supplied to the model as a user message" and gives the Python code that extracts the list after `Final Answer:` on the last line and scores it. There is no published runner.

## Adapter Features

- Downloads the parquet file of the pinned revision and caches it in `~/.cache/harbor-graphwalks/<first 12 characters of the revision>/`. A download goes into the cache only if its SHA-256 matches, and a cached file that does not match is downloaded again. `--data-dir` reads a local copy instead, with the same check.
- `environment/prompt.txt` is the upstream prompt, byte for byte. `instruction.md` tells the agent to read it and to write the answer to `/app/answer.txt`, with `Final Answer: [...]` as the last line.
- `tests/grading_upstream.py` holds the card's extraction and grading code; only the wrapping into two functions is new. `tests/verify.py` applies it to `/app/answer.txt`, writes the F1 score to `/logs/verifier/reward.txt`, and writes precision, recall and the parsed line to `/logs/verifier/graphwalks_result.json`.
- One step is added before grading: trailing line breaks are removed. Upstream reads the text after the last line break, so a file that ends with a line break, as most do, would always score 0.
- A missing file, a file over 1 MiB, or a last line without `Final Answer: [...]` scores 0. If the verifier itself fails, it exits non-zero and writes no reward. One leading byte-order mark is dropped.
- Two containers per task (`[verifier] environment_mode = "separate"`). The agent's container is `python:3.12-slim` pinned by digest with `prompt.txt` in `/app`: no reference answer, no grader. The verifier's container (`tests/Dockerfile`) is the same base with the task's `tests/`. Only `/app/answer.txt` is carried over, so nothing the agent does to its own container reaches grading.
- The verifier uses only the Python standard library, so nothing is installed in either image and grading needs no network.
- Oracle: `solve.sh` writes the reference node set in the requested format.
- `--split parity` generates the 150 parity questions, every fifth one of `128k_and_shorter`.
- Parity agent: `graphwalks_parity_agent.py` (`graphwalks-llm`) reads `/app/prompt.txt` from the task container, sends it unchanged as the only user message to an OpenAI-compatible endpoint, and writes the whole response to `/app/answer.txt`. It takes `api_base` and `max_tokens`, and retries a failed request up to twice, as the OpenAI client on the original side does. If there is still no response it raises an error, so the trial is reported as invalid and not as a wrong answer.
- `prompt_chars` in `task.toml` and `task_data.json` is the real length of the prompt. The upstream column of the same name is 71 (parents) or 138 (bfs) lower in every row.

## Generated Task Structure

```
graphwalks/
└── graphwalks__0000/
    ├── task.toml
    ├── instruction.md
    ├── environment/
    │   ├── Dockerfile
    │   └── prompt.txt           # the upstream prompt, unmodified
    ├── solution/
    │   └── solve.sh
    └── tests/
        ├── Dockerfile           # verifier image
        ├── test.sh
        ├── verify.py
        ├── grading_upstream.py  # extraction and grading code of the dataset card
        └── task_data.json
```

The adapter directory:

```
src/graphwalks/
├── README.md
├── adapter_metadata.json
├── parity_experiment.json
├── pyproject.toml
├── uv.lock
├── run_graphwalks.yaml           # oracle by default
├── run_graphwalks_parity.yaml    # parity agent and model settings
├── graphwalks_parity_agent.py    # single-request agent used for parity
├── parity/
│   ├── run_original.py           # original side, without Harbor
│   ├── aggregate.py              # scores, invalid trials, id checks, mean ± sample SEM, overlap
│   ├── rescore.py                # re-grades saved outputs with the tasks' verifier
│   ├── check_references.py       # recomputes the reference answers from the prompts
│   ├── requirements-original.txt # package versions on the original side
│   └── standard_agent_task_names.txt
└── src/graphwalks/
    ├── __init__.py
    ├── adapter.py
    ├── main.py
    └── task-template/
```

## Run Evaluation / Harness

### Running with Datasets Registry

Once the dataset is published:

```bash
harbor run -d openai/graphwalks -a <agent> -m <model>
harbor run -t openai/graphwalks__0000 -a <agent> -m <model>
```

### Using Job Configurations

From the adapters repository root, after generating the tasks:

```bash
harbor run -c src/graphwalks/run_graphwalks.yaml               # oracle on all 750 tasks
harbor run -p datasets/graphwalks -a <agent> -m <model>
harbor run -p datasets/graphwalks-parity -a <agent> -m <model>
```

### Running Individual Trial

```bash
harbor trial start -p datasets/graphwalks/graphwalks__0000 -a <agent> -m <model>
```

## Usage: Create Task Directories

```bash
cd src/graphwalks
uv run graphwalks --output-dir ../../datasets/graphwalks                                # all 750 tasks
uv run graphwalks --split parity --output-dir ../../datasets/graphwalks-parity         # the 150 parity tasks
uv run graphwalks --split 256k_to_1mil --output-dir ../../datasets/graphwalks-long      # the 400 longer ones
```

Flags: `--output-dir`, `--limit N`, `--overwrite`, `--task-ids 7 0008 graphwalks__0009`, `--split {128k_and_shorter,256k_to_1mil,parity}` and `--data-dir PATH` (a directory with the pinned parquet files). An unknown or malformed task id or a negative `--limit` is an error.

## Comparison with Original Benchmark (Parity)

| Agent | Model | Metric | Number of Runs | Dataset Size | Original Performance | Harbor Performance |
|-------|-------|--------|----------------|--------------|----------------------|--------------------|
| graphwalks-llm@1.0.0 | anthropic/claude-haiku-5.5-20261007 | mean F1 (%) | 3 | 150 (20% of 750) | 94.99 ± 0.40 | 95.43 ± 0.30 |

Values after ± are sample SEM. Per-run scores (%): original 94.21, 95.55, 95.22; Harbor 95.32, 95.99, 94.98. The run ranges overlap.

GraphWalks has no agent harness and no runner, so parity compares the evaluation the dataset card describes with a Harbor agent that sends the same request. On the original side, `parity/run_original.py` reads the parquet file, sends each prompt as the only user message, and grades the response by executing the two code blocks taken from the card itself. It shares no code with the adapter. On the Harbor side, `graphwalks_parity_agent.py` reads `/app/prompt.txt` from the task container, sends the same request and writes the whole response to `/app/answer.txt`; both sides log the SHA-256 of the prompt they sent, and these are equal for all 150 questions in every run.

Both sides use `anthropic/claude-haiku-5.5-20261007` through OpenRouter with `max_tokens` 16384 and no other sampling parameter, since the card specifies none. The provider was not pinned. All 900 requests were served by one provider (Claude Platform on AWS).

The parity subset is every fifth question (rows 0, 5, 10, ...). It keeps the proportions of the full file exactly: the file has 25 or 50 questions for each combination of problem type and prompt size (eight sizes), and the subset has 5 or 10 of each. A subset was used because of the cost of the longest prompts.

Each Harbor run has 150 scored trials and no exceptions. No run was dropped or repeated.

`parity/aggregate.py` leaves a Harbor trial with an exception or without a reward, and an original-side row whose request got no response, out of the score and reports it as invalid. A run counts as complete only when each of the 150 questions has exactly one scored result, and the range overlap is computed only when every run is complete. Responses cut off at the token limit, per run: original 7, 6, 6; Harbor 6, 5, 7. They are scored like any other response.

`parity/rescore.py` grades every saved output again with the tasks' own `tests/verify.py`, without calling a model. The result is the same for all 450 original-side responses and all 450 Harbor answers.

Original side:

```bash
pip install -r src/graphwalks/parity/requirements-original.txt
export OPENAI_API_KEY=<key for the endpoint> OPENAI_BASE_URL=https://openrouter.ai/api/v1
python src/graphwalks/parity/run_original.py --data-dir data --output-dir out/run1 \
    --model anthropic/claude-haiku-5.5-20261007 --max-tokens 16384 --workers 8
```

Harbor side, from the adapters repository root:

```bash
(cd src/graphwalks && uv run graphwalks --split parity --output-dir ../../datasets/graphwalks-parity)
export OPENAI_API_KEY=<key for the endpoint>
PYTHONPATH="$PWD/src/graphwalks" harbor run -c src/graphwalks/run_graphwalks_parity.yaml
```

Summary and re-grading:

```bash
python src/graphwalks/parity/aggregate.py --original out/run1 out/run2 out/run3 \
    --harbor jobs/<job1> jobs/<job2> jobs/<job3>
python src/graphwalks/parity/rescore.py --tasks-dir datasets/graphwalks-parity \
    --original out/run1 out/run2 out/run3 --harbor jobs/<job1> jobs/<job2> jobs/<job3>
```

Links: adapter PR (added when the pull request is open), dataset PR (added when the pull request is open). The parity, oracle and standard-agent result files are at [emeraldant/harbor-datasets, branch `parity-results`](https://github.com/emeraldant/harbor-datasets/tree/parity-results/adapters/graphwalks), because `harborframework/parity-experiments` on Hugging Face currently rejects every push (the repository is over the 1,000,000-file limit).

### Verification

- Reference answers: `parity/check_references.py`, which solves every question from the graph in its prompt (parents by edge lookup, breadth-first search with visited nodes excluded), agrees with the reference node set for all 750 questions, and for all 400 questions of the longer file (`python parity/check_references.py <parquet file>`).
- Oracle on all 750 tasks, with the task files exactly as in the dataset: 750/750, every trial with a separate verifier container and a task digest equal to `dataset.toml`. Docker stopped once during the job; the trials without a result (49) were rerun and passed. No trial scored 0.
- Verifier self-check: on 7,500 generated answers (ten variants for each of the 750 questions: correct, partial, malformed, empty) the verifier's copy of the grading code gives the same result as the code executed from the dataset card.
- Five probe trials in Docker with an agent that writes a fixed answer to `graphwalks__0000`: the reference answer scores 1, also with a UTF-8 byte-order mark; a wrong answer and a missing file score 0; and a wrong answer from an agent that also wrote its own `/logs/verifier/reward.txt`, replaced `python3` and created a fake `/tests/test.sh` scores 0. A search of the agent's container found no grader, solution or task data.

### Standard agent run

Parity uses a custom agent, so the tasks were also run with a standard Harbor agent, to check that they work for an agent that has to read the instruction, open the files and write the answer file itself.

| Agent | Model | Tasks | Runs | Score | Errors | Cost |
|---|---|---|---|---|---|---|
| `claude-code@2.1.355` | `anthropic/claude-sonnet-5.6` (OpenRouter) | 50 | 1 | 100.0% (50/50) | 0 | $1.38 |

The 50 tasks are a random sample (seed 42) of the parity tasks, listed in `parity/standard_agent_task_names.txt`. All 50 scored an F1 of 1. The agent may use programs to work through the graph, which the parity agent cannot (see Notes). This is one run with a different model and set-up, not a parity number.

The machine that ran Harbor reaches the internet only through a proxy with its own CA, so for this run the agent's image was the pinned base image plus that CA certificate, proxy variables, Node.js, npm, curl and procps, with host networking. The instructions, tests, solutions and verifier image were the dataset's.

## Notes & Caveats

- **The prompt is a file.** Upstream puts the whole graph in the model's context. Here the agent finds it in `/app/prompt.txt`, because many Harbor agents receive `instruction.md` as one command-line argument, which Linux limits to 128 KiB; the longest prompts are over 200 KB. An agent with a shell can therefore load the graph into a program and compute the answer. Its score then measures whether it does that correctly, not long-context reasoning, and is not comparable with published GraphWalks numbers. The parity agent does put the whole prompt in the model's context.
- `max_tokens` is 16384 on both parity sides; the card gives no limit. Most of the points lost in parity come from this limit: all 37 responses that were cut off, on both sides, score 0, because this model reasons first and the response ends before the answer line.
- **Parity run order.** The adapter guide asks for one full run on both sides before going to three. Here the three original-side runs were finished before the first Harbor run was, and there was no separate small parity trial first. No adaptation error turned up in the Harbor runs, so nothing had to be repeated.
- Trailing line breaks are removed from the answer file before grading (see Adapter Features). Any other text after the `Final Answer:` line scores 0, as it does upstream.
- An empty reference set (113 of 750 questions) needs `Final Answer: []`, which scores 1; any node listed there scores 0.
- Network access is not restricted in `task.toml`. Standard agents need the network to install themselves and reach their model, and `no-network` and `allowlist` both make trials fail at start on the Daytona account used here. The dataset is public on Hugging Face, so an agent could look an answer up. Nothing about the answer is in the agent's container. Runs that need to rule this out should block the network in their environment.

## Installation / Prerequisites

- Harbor (`uv tool install harbor`; the runs above used 0.28.0), and Docker or another supported environment provider.
- `uv` for the adapter. Its only dependency is `pyarrow`, to read the parquet file.
- Network access to Hugging Face when tasks are generated (unless `--data-dir` is used) and to Docker Hub when images are built.
- For parity: an API key for an OpenAI-compatible endpoint in `OPENAI_API_KEY`.

## Troubleshooting

- Reward 0 with `"failed_to_parse": true` in `graphwalks_result.json`: the last line of the answer file is not `Final Answer: [...]`.
- `SHA-256 is ..., expected ...` when generating: the parquet file is not the one of the pinned revision.
- Docker Hub rate limits (HTTP 429) during large runs: every task builds two images from the same pinned `python:3.12-slim` digest, so pull it once before starting (`docker pull python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`).

## Citation

```bibtex
@misc{openai2025graphwalks,
  title={GraphWalks},
  author={OpenAI},
  year={2025},
  howpublished={\url{https://huggingface.co/datasets/openai/graphwalks}}
}
```

## Authors & Contributions

This adapter is developed and maintained by Rohit Lakshman (40897758+emeraldant@users.noreply.github.com).

Issues and pull requests are welcome in the [adapters repository](https://github.com/harbor-index/adapters).
