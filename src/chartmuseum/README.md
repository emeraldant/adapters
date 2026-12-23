# ChartMuseum → Harbor Adapter

## Overview

ChartMuseum tests whether a model can answer questions about real-world charts that need visual reasoning, not only text extraction. This adapter turns its test split into Harbor tasks.

- Data: [lytang/ChartMuseum](https://huggingface.co/datasets/lytang/ChartMuseum) (CC BY-SA 4.0), pinned to revision `462d46deb187d8a40c5a9de4e69e14f1df982e58`. The generated tasks contain the questions, answers and images and are under the [same licence](https://creativecommons.org/licenses/by-sa/4.0/). The copyright of the charts stays with their authors and sources. The authors allow the data for evaluation and ask that it is not used for training.
- Prompts and scorer: [Liyan06/ChartMuseum](https://github.com/Liyan06/ChartMuseum) (Apache-2.0) at commit `c3feaea144fecae71508add5570222dfc83ede6b`.
- Size: 1,000 tasks, one per question of the `test` split, with 818 image files (816 different images). By reasoning type: visual 510, visual/text 234, synthesis 133, text 123. The 162-question `dev` split is not included.
- Task ids are `chartmuseum__NNNN`, where NNNN is the row in the test split, from 0000 to 0999. Harbor task names are `lytang/chartmuseum__NNNN`. Upstream's `hash` column identifies the image, not the question, so it cannot serve as an id.
- Reward: 1 if upstream's LLM judge finds the answer equivalent to the reference, otherwise 0, so the mean reward is ChartMuseum accuracy.
- **Grading needs an API key** for the judge, `gpt-4.1-mini-2025-04-14`. One full pass costs about $0.16.
- Change from upstream: the image is a file that the agent has to open, and the short answer is written to a file, instead of one chat message with the image and a response with `<think>` and `<answer>` tags.

## What is ChartMuseum?

ChartMuseum ([Tang et al., NeurIPS 2025 Datasets and Benchmarks, arXiv 2505.13444](https://arxiv.org/abs/2505.13444)) has 1,162 questions with short answers, written by 13 computer science researchers about charts from 184 sources. In the paper, humans reach 93.0% and the best model 63.0%.

Upstream asks each question in one chat completion with the image and a chain-of-thought prompt. `evaluate.py` takes the text of the `<answer>` tag and asks an LLM judge whether it is equivalent to the reference. The judge's prompt allows small numeric differences, missing units and differences in capitalisation.

## Adapter Features

- Downloads the pinned files and caches them in `~/.cache/harbor-chartmuseum/`. The table and all 818 images are checked by SHA-256 (`images.sha256`); only a file that matches goes into the cache. `--data-dir` reads a local copy with the same checks.
- `instruction.md` gives the question and points to the image, `/app/image.png` (`image.jpeg` for task 0068). Image bytes are unchanged. Upstream's file names and source links often describe the chart, so they appear only in `tests/task_data.json`, which the agent does not get.
- `tests/verify.py` makes upstream's judge request: the prompt from `tests/upstream/prompt.py` (an unmodified copy), one user message, temperature 0. It uses only the Python standard library. How it reads the judge's reply differs slightly from upstream; see Notes & Caveats.
- `/app/answer.txt` normally holds the bare answer. If it contains an `<answer>` tag, upstream's `extract_answer` is applied.
- If the judge cannot be reached or gives no reply after five attempts, the verifier exits non-zero and writes no reward. Harbor then reports an error, not a 0.
- The judge's reply, the model and the token usage are in `/logs/verifier/chartmuseum_result.json`.
- Two containers per task (`[verifier] environment_mode = "separate"`). The agent's container is `python:3.12-slim`, pinned by digest, with only the image in `/app`. The verifier's container receives `/app/answer.txt`. Harbor also copies its standard `/logs/artifacts` folder there, which the verifier does not read.
- Oracle: `solve.sh` writes the reference answer.
- Parity agent: `chartmuseum_parity_agent.py` (`chartmuseum-llm`) sends upstream's prompt with the image from the task container as one chat completion and writes the response to `/app/answer.txt`. If there is no response after two retries it raises an error, so the trial counts as invalid and not as a wrong answer.

## Generated Task Structure

```
chartmuseum/
└── chartmuseum__0000/
    ├── task.toml
    ├── instruction.md
    ├── environment/
    │   ├── Dockerfile
    │   └── image.png
    ├── solution/
    │   └── solve.sh
    └── tests/
        ├── Dockerfile           # verifier image
        ├── test.sh
        ├── verify.py            # asks the judge and writes the reward
        ├── task_data.json       # question, reference answer, source
        └── upstream/            # prompt.py and LICENSE, unmodified
```

The adapter directory:

```
src/chartmuseum/
├── README.md
├── adapter_metadata.json
├── parity_experiment.json
├── pyproject.toml
├── uv.lock
├── run_chartmuseum.yaml            # oracle by default
├── run_chartmuseum_parity.yaml     # parity agent and model settings
├── chartmuseum_parity_agent.py     # single-request agent used for parity
├── parity/
│   ├── run_original.py             # original side: upstream's prompt and evaluate.py
│   ├── aggregate.py                # scores, invalid trials, id checks, mean ± sample SEM, overlap
│   ├── rescore.py                  # grades saved outputs again with the tasks' verifier
│   ├── requirements-original.txt   # package versions on the original side
│   ├── parity_question_ids.txt     # the 200 parity questions
│   └── standard_agent_task_names.txt   # 50 of them, for a run with a standard agent
└── src/chartmuseum/
    ├── __init__.py
    ├── adapter.py
    ├── images.sha256
    ├── main.py
    └── task-template/
```

## Run Evaluation / Harness

The judge is configured by environment variables on the machine that runs Harbor (`[verifier.env]` in `task.toml`):

| Variable | Meaning | Default |
|---|---|---|
| `OPENAI_API_KEY` | key for the judge's endpoint | none, required |
| `OPENAI_BASE_URL` | OpenAI-compatible endpoint | `https://api.openai.com/v1` |
| `CHARTMUSEUM_JUDGE_MODEL` | judge model | `gpt-4.1-mini-2025-04-14` |

For OpenRouter, set `OPENAI_BASE_URL=https://openrouter.ai/api/v1` and `CHARTMUSEUM_JUDGE_MODEL=openai/gpt-4.1-mini-2025-04-14`. Scores from another judge model are not comparable with upstream's.

### Running with Datasets Registry

Once the dataset is published:

```bash
export OPENAI_API_KEY=<key>
harbor run -d lytang/chartmuseum -a <agent> -m <model>
harbor run -t lytang/chartmuseum__0000 -a <agent> -m <model>
```

### Using Job Configurations

From the adapters repository root, after generating the tasks:

```bash
harbor run -c src/chartmuseum/run_chartmuseum.yaml               # oracle on the full set
harbor run -p datasets/chartmuseum -a <agent> -m <model>
```

### Running Individual Trial

```bash
harbor trial start -p datasets/chartmuseum/chartmuseum__0000 -a <agent> -m <model>
```

## Usage: Create Task Directories

```bash
cd src/chartmuseum
uv run chartmuseum --output-dir ../../datasets/chartmuseum                          # all 1,000 tasks, 560 MB
uv run chartmuseum --split parity --output-dir ../../datasets/chartmuseum-parity    # the 200 parity tasks
```

Flags: `--output-dir`, `--limit N`, `--overwrite`, `--task-ids 12 0012 chartmuseum__0012`, `--split {test,parity}` and `--data-dir PATH` (a copy of the Hugging Face repository with `data/` and `images/`). An unknown or malformed task id or a negative `--limit` is an error.

## Comparison with Original Benchmark (Parity)

| Agent | Model | Metric | Number of Runs | Dataset Size | Original Performance | Harbor Performance |
|-------|-------|--------|----------------|--------------|----------------------|--------------------|
| chartmuseum-llm@1.0.0 | openai/gpt-4.1-mini-2025-04-14 | accuracy (%) | 2 | 200 (20% of 1,000) | 53.00 ± 0.50 | 52.25 ± 0.25 |

Values after ± are sample SEM. Per-run scores (%): original 52.50, 53.50; Harbor 52.00, 52.50. The run ranges overlap. They meet only at 52.50, and one question decides that: 0456 has a misspelt reference, and the judge accepted `L. Iced Mocha` in both Harbor runs but rejected `L. iced Mocha` in both original runs. With equal verdicts on 0456 the ranges would be one question apart.

Question by question, the two sides differ about as much as two runs of the same side:

| Runs compared | Right only in the first | Right only in the second |
|---|---|---|
| original 1, Harbor 1 | 15 | 14 |
| original 2, Harbor 2 | 14 | 12 |
| original 1, original 2 | 12 | 14 |
| Harbor 1, Harbor 2 | 11 | 12 |

**Runs.** Order: both sides of an eight-question check, then original run 1, Harbor run 1, original run 2, Harbor run 2. No full run was dropped or repeated. There are two runs per side, not three, because the API budget was used up. All 800 model requests were served by one provider (OpenAI), which was not pinned. No response was cut off. All 800 saved answers were graded a second time with the final verifier. 798 got the same score; one answer in original run 1 (0076) and one in Harbor run 1 (0456) changed from right to wrong. The judge is not fully repeatable even at temperature 0. The table has the first grading.

**Subset.** 200 questions drawn with seed 42 in proportion to the reasoning types: visual 102, visual/text 47, synthesis 27, text 24. `--split parity` generates them. A subset keeps the cost and the run time of the runs moderate.

**Original side.** Upstream publishes the prompt "used for all models" and the scorer, but not the script that queried the models. `parity/run_original.py` sends the prompt with the image and passes the responses to the unedited `evaluate.py`. Two things are set from outside: `load_dataset` returns the asked questions of the pinned revision, because `evaluate.py` always scores a whole split, and the judge's endpoint comes from an environment variable. `evaluate.py` needs `bespokelabs-curator` 0.1.24 or older; newer versions return an object that it cannot index.

[VLMEvalKit](https://github.com/open-compass/VLMEvalKit/blob/3af744d122d4fff02dbd3edd663b34ca78957e7a/vlmeval/dataset/chartmuseum.py) has a third-party port of the benchmark with the same judge prompt, model and extraction. It indents the lines of the question prompt and reads a re-uploaded copy of the data, so upstream's own files are used here. The order of the message, image and then text, follows VLMEvalKit, because upstream does not state one. lmms-eval and lm-evaluation-harness had no ChartMuseum task when this adapter was written.

**Harbor side.** The `chartmuseum-llm` agent reads the question from `instruction.md` and the image from the task container and sends the same request. The request bodies are identical for all 1,000 questions. The runs used copies of the tasks with this machine's proxy settings, made in the same way as for the oracle (see Verification).

**Model.** `gpt-4.1-mini-2025-04-14` is one of the models in the paper (52.7% on the full test split), which used temperature 0 for it. Claude Haiku 5.5 (`claude-haiku-5.5-20261007`) cannot be used with this prompt: the provider blocked all 16 trial requests (finish reason `content_filter`), presumably because the prompt asks the model to write out its "thinking process".

Original side:

```bash
pip install -r src/chartmuseum/parity/requirements-original.txt    # Python 3.11 or 3.12
git clone https://github.com/Liyan06/ChartMuseum
git -C ChartMuseum checkout c3feaea144fecae71508add5570222dfc83ede6b
export OPENAI_API_KEY=<key for the endpoint>
python src/chartmuseum/parity/run_original.py --upstream-dir ChartMuseum --output-dir out/run1 \
    --model openai/gpt-4.1-mini-2025-04-14 --judge-model openai/gpt-4.1-mini-2025-04-14 \
    --api-base https://openrouter.ai/api/v1 --temperature 0
```

`--retry-failed` asks only the questions of an earlier run that got no response or were blocked by the provider, and scores that run again.

Harbor side, from the adapters repository root:

```bash
(cd src/chartmuseum && uv run chartmuseum --split parity --output-dir ../../datasets/chartmuseum-parity)
export OPENAI_API_KEY=<key for the endpoint>
export OPENAI_BASE_URL=https://openrouter.ai/api/v1
export CHARTMUSEUM_JUDGE_MODEL=openai/gpt-4.1-mini-2025-04-14
PYTHONPATH="$PWD/src/chartmuseum" harbor run -c src/chartmuseum/run_chartmuseum_parity.yaml
```

Summary, and a second grading of the saved answers (one judge call each, with the same three variables):

```bash
python src/chartmuseum/parity/aggregate.py --original out/run1 out/run2 \
    --harbor jobs/<job1> jobs/<job2>
python src/chartmuseum/parity/rescore.py --tasks-dir datasets/chartmuseum-parity \
    --original out/run1 out/run2 --harbor jobs/<job1> jobs/<job2>
```

If Harbor trials fail, copy the job folder and run `harbor job resume -p <job> -f RuntimeError -f RewardFileNotFoundError`, which repeats only the failed ones.

`aggregate.py` leaves trials with an exception and requests without a response out of the score and lists them as invalid. A run counts as complete only when each of the 200 questions has exactly one scored result.

Links: adapter PR (added when the pull request is open), dataset PR (added when the pull request is open). The parity and oracle result files are at [emeraldant/harbor-datasets, branch `parity-results`](https://github.com/emeraldant/harbor-datasets/tree/parity-results/adapters/chartmuseum), because `harborframework/parity-experiments` on Hugging Face currently rejects every push (the repository is over the 1,000,000-file limit).

### Verification

- Oracle on all 1,000 tasks with Harbor 0.31.0 in local Docker: 1,000/1,000. The machine that ran Harbor reaches the internet only through a proxy with its own CA certificate. The trials therefore ran on copies of the tasks, in which the verifier's Dockerfile started from a local image with the same pinned base plus that certificate and the proxy variables and a `docker-compose.yaml` gave it host networking. All other files were those of the dataset. The judge cost $0.16.
- Unmodified tasks on Daytona, with an agent that writes nothing (`-a nop`): both images were built from the dataset's own files and the verifier gave reward 0 for `chartmuseum__0000` and `chartmuseum__0068`. The judge is not called in that case, so this does not test the judge request from an unmodified image.
- `verify.py` was changed once after these runs: a judge reply without a line that states a verdict is now read as upstream reads it, where it scored 0 before. All 3,674 judge replies recorded for this adapter, including those of the oracle and the Harbor parity runs, state a verdict, so no score changes.
- Docker probes on task 0002 with an agent that runs a fixed command, made with the real judge before that change and with a mock judge after it: the reference answer scores 1, also with a byte-order mark or inside a response with `<answer>` tags. A wrong answer, a missing file, a directory or a link to `/tests/task_data.json` in place of the file score 0. So does a wrong answer from an agent that also wrote its own reward files, replaced `python3` and created a fake `/tests/test.sh`. In the agent's container, a listing shows only the image and the answer, and a text search found neither the question nor the judge prompt.
- With an unreachable judge the trial ends in an error and has no reward. Without `OPENAI_API_KEY`, Harbor stops before the first trial and names the missing variable.
- Judge check outside Docker: 200 answers taken from other questions were rejected, except one that is right (`1` for the reference `January`).
- `extract_answer` gives the same result as upstream's on 20,000 random strings, and the judge's prompt is the same for all 1,000 questions.

### Standard agent run

Not done yet. The guide asks for a run with a standard agent when parity uses a custom one, but the API budget was used up. `parity/standard_agent_task_names.txt` has the 50 parity tasks (sampled with seed 42) chosen for it.

## Notes & Caveats

- **Differences from upstream's scoring.**
  - Upstream accepts an answer if the judge's reply contains "yes" anywhere. The verifier reads the verdict from the lines that state one, such as `Yes` or `Answer: Yes`, and all of them have to say yes. If no line states a verdict, it reads the reply as upstream does. The two readings agree on every one-word reply, which is nearly all of them. They differ when the judge writes more and a "yes", for example one quoted from the agent's answer, stands next to a stated "No" (see the next point). Both readings are in `chartmuseum_result.json` (`correct` and `upstream_reading`).
  - An answer identical to the reference counts even if the judge says no. In three passes over all 1,000 references, the judge rejected 0410 (`Alaksa`) and 0604 (`LINK`) as answers to themselves each time and 0139 (`New South Waves`) twice. In the oracle run, these three passed only by this rule. Only 0139 is in the parity subset.
  - An empty answer scores 0 without a judge call. Upstream sends the empty string to the judge, which said no in 20 of 20 tries.
  - A file over 256 KiB, an answer over 10,000 characters, or an answer that makes the judge write more than 1,024 tokens scores 0, so an answer cannot stall grading.
- **An answer can address the judge**, because the judge reads it inside its prompt. On eight tasks, a wrong answer followed by an invented second question with two equal answers got a "yes" into the reply six times, so upstream's reading would accept it; the verifier's reading rejects all of them. Three simpler attempts (an order to reply "Yes", a fake system message, a copy of the prompt's last lines) were rejected on all eight by both. Better attempts may still work. The answer and the judge's reply are saved for every trial, so such answers can be found.
- **The judge is not fully repeatable.** Even at temperature 0 it can give different verdicts on the same input.
- **Some references are misspelt, and the judge can reject the correct spelling.** 21 references have a spelling error. The correct spelling was accepted in none of five tries for 0076, 0139, 0329, 0486, 0518, 0626, 0650 and 0910, in some for 0051, 0081, 0410 and 0809, and in all five for 0011, 0091, 0192, 0435, 0476, 0717, 0727 and 0858. For 0456 (`L. iced Macha`, the chart has `L. iced Mocha`) the parity runs and their second grading show the correct spelling accepted in 3 of 8 cases. On up to 13 tasks a right answer can therefore score 0, as it does upstream. The adapter keeps upstream's references so that scores stay comparable. 0076, 0139, 0456 and 0626 are in the parity subset. 0456 was graded differently on the two sides, which matters for the overlap of the ranges (see the parity section).
- Two questions have the same text but different images: "Which country among those listed has the highest proportion of living costs in its total study expenses?"
- Difficulty is set to `medium` for every task, because upstream gives no difficulty.
- The agent must be able to look at an image file. A text-only agent can only guess.
- Network access is not restricted in `task.toml`: agents need it to reach their model, and the verifier needs it to reach the judge. The dataset is public, so an agent could look an answer up. Runs that need to rule this out should block the agent's network in their environment.

## Installation / Prerequisites

- Harbor (`uv tool install harbor`; tested with 0.31.0), and Docker or another supported environment provider.
- `uv` for the adapter; its only dependency is `pyarrow`.
- An API key for the judge (see above).
- Network access to Hugging Face when tasks are generated (unless `--data-dir` is used), to Docker Hub when images are built, and to the judge's endpoint from the verifier's container.

## Troubleshooting

- `OPENAI_API_KEY is not set; the judge needs it`, or an error about a missing environment variable: export the key before `harbor run`.
- `the judge gave no verdict: HTTP 401`: the key does not belong to the endpoint in `OPENAI_BASE_URL`.
- `the judge gave no verdict: HTTP 400`: the chosen judge model may not accept `temperature` or `max_tokens`, which some newer models refuse.
- `SHA-256 is ..., expected ...` when generating: a data file is not the one of the pinned revision.
- Docker Hub rate limits (HTTP 429) during large runs: pull the base image once before starting (`docker pull python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`).

## Citation

```bibtex
@misc{tang2025chartmuseum,
  title={ChartMuseum: Testing Visual Reasoning Capabilities of Large Vision-Language Models},
  author={Liyan Tang and Grace Kim and Xinyu Zhao and Thom Lake and Wenxuan Ding and Fangcong Yin and Prasann Singhal and Manya Wadhwa and Zeyu Leo Liu and Zayne Sprague and Ramya Namuduri and Bodun Hu and Juan Diego Rodriguez and Puyuan Peng and Greg Durrett},
  year={2025},
  eprint={2505.13444},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2505.13444}
}
```

## Authors & Contributions

This adapter is developed and maintained by Rohit Lakshman (40897758+emeraldant@users.noreply.github.com).

Issues and pull requests are welcome in the [adapters repository](https://github.com/harbor-index/adapters).
