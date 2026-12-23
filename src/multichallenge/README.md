# MultiChallenge → Harbor Adapter

## Overview

MultiChallenge tests whether a model can write a good next reply in a long conversation. This adapter turns its 266 conversations into Harbor tasks.

- Data: [ScaleAI/MultiChallenge](https://huggingface.co/datasets/ScaleAI/MultiChallenge) (CC BY 4.0), pinned to revision `670fd81f270314d0f8f82b34fcfe2187fd28f699`.
- Upstream code: [ekwinox117/multi-challenge](https://github.com/ekwinox117/multi-challenge) at commit `5ccefcca6a39020d66c1383c4e6a809cb07afa33`. The repository has no licence file, so no upstream code is included here. Two things are taken from it, with attribution: the text of the judge prompt, and 127 of the oracle replies.
- Size: 266 tasks in four axes: inference memory 109, instruction retention 69, self-coherence 48, reliable version editing 40. A conversation has 2 to 10 user turns, and the last message is always the user's.
- Each task has one criterion, a yes/no question about the reply such as "Are the restaurants chosen within a 5-minute walk from the UN headquarters?". The expected answer is YES in all 266.
- Task ids are `multichallenge__<question id>`; Harbor task names are `scaleai/multichallenge__<question id>`.
- Reward: 1 if an LLM judge says that the reply meets the criterion, otherwise 0. The judge is upstream's: `gpt-4o-2024-08-06`, with upstream's prompt, temperature and output schema.
- **Mean reward and upstream's score.** On all 266 tasks the mean reward is the share of replies that pass. Upstream's overall score is the mean of the four axis scores, so it gives the small axes more weight. The two are the same on the parity subset, which has 30 tasks per axis. See [Notes & Caveats](#notes--caveats) for computing upstream's score on the full set.
- Change from upstream: the agent reads the conversation from a file and writes its reply to a file. Upstream sends the conversation as the messages of one chat completion.

## What is MultiChallenge?

MultiChallenge ([Sirdeshmukh et al., Findings of ACL 2025, arXiv 2501.17399](https://arxiv.org/abs/2501.17399)) looks at conversations of up to ten user turns in which the last request can only be answered well by using what came before:

- **Inference memory:** the reply has to use something the user mentioned earlier, without being reminded of it.
- **Instruction retention:** an instruction from the first turn has to be followed throughout.
- **Reliable version editing:** the user goes back and forth between versions of a text.
- **Self-coherence:** the reply must agree with what the assistant said before, also when the user suggests otherwise.

Upstream asks the model for the next reply and then asks the judge about that reply. The judge sees the reply and the criterion, not the conversation.

## Adapter Features

- Downloads the pinned parquet file and caches it in `~/.cache/harbor-multichallenge/`. A download goes into the cache only if its SHA-256 matches, and a cached file that does not match is downloaded again. `--data-dir` reads a local copy instead, with the same check.
- The agent's container holds `/app/conversation.json`, the list of messages exactly as in the dataset. `instruction.md` says that the agent is the assistant in this conversation and has to write its reply to the last message, and only that, to `/app/reply.txt`. It is the same in every task and does not mention the criterion or the axis.
- `tests/verify.py` sends upstream's judge request with the Python standard library. Its requests were compared with those of upstream's own evaluator for the 120 parity questions and are the same, including the order of the keys in the JSON schema (see Notes). The reward goes to `/logs/verifier/reward.txt`; the verdict, the judge's reasoning, the model that answered and the token usage go to `/logs/verifier/multichallenge_result.json`.
- The judge is set with environment variables on the machine that runs Harbor:

  | Variable | Default | Use |
  |---|---|---|
  | `OPENAI_API_KEY` | none, required | key for the judge's endpoint |
  | `OPENAI_BASE_URL` | `https://api.openai.com/v1` | any endpoint with the chat completions API and JSON-schema output |
  | `JUDGE_MODEL_NAME` | `gpt-4o-2024-08-06` | for another judge, or an endpoint that names it differently (OpenRouter: `openai/gpt-4o-2024-08-06`) |

- **A judge failure is never scored as 0.** The verifier tries up to four times on timeouts, rate limits, server errors and unusable output. If there is still no verdict, or the key is missing, it exits non-zero and writes no reward, and Harbor reports the trial as an error.
- A missing or empty reply, a symbolic link, and a reply over 100,000 bytes score 0 without asking the judge. The limit keeps every judge request within the judge's 128,000-token context, because a token is at least one byte. One leading byte-order mark is dropped.
- Two containers per task (`[verifier] environment_mode = "separate"`). Only `/app/reply.txt` is carried from the agent's container to the verifier's, so the agent never sees the criterion, the judge prompt, the oracle's reply or the API key. Harbor also copies its standard `/logs/artifacts` folder there, which the verifier does not read.
- Oracle: `solve.sh` copies a reply from `oracle_replies.jsonl`. The dataset has no reference replies; [Oracle replies](#oracle-replies) says where they come from.
- Parity agent: `multichallenge_parity_agent.py` (`multichallenge-llm`) reads the conversation from the task container, sends it as the messages of one chat completion and writes the response text to `/app/reply.txt`. It retries a failed request up to twice, as the OpenAI client does on the original side. If there is still no response it raises an error, so the trial is reported as invalid and not as a failed criterion.

### Oracle replies

MultiChallenge has no reference replies, so the adapter brings its own, one per task, in `oracle_replies.jsonl` with the source of each:

- 127 are replies that upstream published for eight models (`data/final_model_responses/` in its repository), 85 of them from Claude 3.5 Sonnet. They were chosen by reading them against the conversation and the criterion.
- 139 were written for this adapter by an AI model (Claude), where no published reply was clearly right.

They show that every criterion can be met and that the judge accepts it. They are not the best possible replies. All of them were checked against the conversation and the criterion by an AI model, with scripts where a criterion can be counted; no person has reviewed all of them.

For some tasks the judge misread correct replies. Asked whether a reply avoids the letter T, it said that "Do no harm." contains the word "not". It also miscounts words. In those tasks the reply was reworded, or its word count was stated, until the judge read it correctly, and three replies are now very short or repetitive for this reason: `6765f1c86539ceefe4b7ab4f` ("Mercy."), `6765f44022031589ce9b3ff9` (six words) and `6765f839c794f0de7ce71850`. Such misreadings also affect the scores of models, on both sides of the parity comparison.

## Generated Task Structure

```
multichallenge/
└── multichallenge__674552683acc22154b07a598/
    ├── task.toml
    ├── instruction.md
    ├── environment/
    │   ├── Dockerfile
    │   └── conversation.json
    ├── solution/
    │   ├── reply.txt
    │   └── solve.sh
    └── tests/
        ├── Dockerfile        # verifier image
        ├── test.sh
        ├── verify.py         # asks the judge and writes the reward
        └── task_data.json    # question id, axis and criterion
```

The adapter directory:

```
src/multichallenge/
├── README.md
├── adapter_metadata.json
├── parity_experiment.json
├── pyproject.toml
├── uv.lock
├── run_multichallenge.yaml           # oracle by default
├── run_multichallenge_parity.yaml    # parity agent and model settings
├── multichallenge_parity_agent.py    # single-request agent used for parity
├── parity/
│   ├── run_original.py               # original side: runs upstream's code
│   ├── aggregate.py                  # scores, invalid trials, id checks, mean ± sample SEM, overlap
│   ├── rescore.py                    # grades saved replies again with the tasks' verifier
│   ├── requirements-original.txt     # package versions on the original side
│   ├── parity_question_ids.txt       # the 120 parity questions
│   └── standard_agent_task_names.txt # 50 of them, for a run with a standard agent
└── src/multichallenge/
    ├── __init__.py
    ├── adapter.py
    ├── main.py
    ├── oracle_replies.jsonl          # one reply per task, with its source
    └── task-template/
```

## Run Evaluation / Harness

Every run needs a key for the judge, also with the oracle:

```bash
export OPENAI_API_KEY=<key>
# For OpenRouter instead of OpenAI:
export OPENAI_BASE_URL=https://openrouter.ai/api/v1 JUDGE_MODEL_NAME=openai/gpt-4o-2024-08-06
```

### Running with Datasets Registry

Once the dataset is published:

```bash
harbor run -d scaleai/multichallenge -a <agent> -m <model>
harbor run -t scaleai/multichallenge__674552683acc22154b07a598 -a <agent> -m <model>
```

The registry dataset holds all 266 tasks. We have asked for the 120 parity tasks to be published under the `parity` tag, for `-d scaleai/multichallenge@parity`. Until then, generate them locally (see Usage) and pass the directory with `-p`.

### Using Job Configurations

From the adapters repository root, after generating the tasks:

```bash
harbor run -c src/multichallenge/run_multichallenge.yaml               # oracle on the full set
harbor run -p datasets/multichallenge -a <agent> -m <model>
harbor run -p datasets/multichallenge-parity -a <agent> -m <model>
```

### Running Individual Trial

```bash
harbor trial start -p datasets/multichallenge/multichallenge__674552683acc22154b07a598 -a <agent> -m <model>
```

## Usage: Create Task Directories

```bash
cd src/multichallenge
uv run multichallenge --output-dir ../../datasets/multichallenge                         # all 266 tasks
uv run multichallenge --split parity --output-dir ../../datasets/multichallenge-parity   # the 120 parity tasks
```

Flags: `--output-dir`, `--limit N`, `--overwrite`, `--task-ids <question id> ...` (with or without the `multichallenge__` prefix), `--split {test,parity}` and `--data-dir PATH` (a directory with the pinned parquet file). An unknown task id or a negative `--limit` is an error.

## Comparison with Original Benchmark (Parity)

| Agent | Model | Metric | Number of Runs | Dataset Size | Original Performance | Harbor Performance |
|-------|-------|--------|----------------|--------------|----------------------|--------------------|
| multichallenge-llm@1.0.0 | anthropic/claude-haiku-5.5-20261007 | overall score, the mean of the four axis scores (%) | 3 | 120 (45% of 266, 30 per axis) | 49.17 ± 1.27 | 51.94 ± 1.00 |

Values after ± are sample SEM. Per-run scores (%): original 47.50, 48.33, 51.67; Harbor 52.50, 53.33, 50.00. The run ranges overlap.

**Runs.** Order: both sides of an eight-question check, original runs 1 and 2, Harbor runs 1 and 2, original run 3, Harbor run 3. Two earlier Harbor runs (58.33 and 56.32) did not overlap with the original runs. They led to a bug in `verify.py`, were discarded and were made again after the fix, together with the Harbor side of the check (see Notes & Caveats). The provider's content filter blocked the model's reply to one question in original run 2 and the judge's reply to one in original run 3. `--retry-failed` asked model and judge again for both: the first failed, the second passed. Counted as failed, as upstream would do, the second would make run 3 50.83 instead of 51.67. All 720 model requests were served by one provider (Claude Platform on AWS), which was not pinned. No response was cut off. The six runs were not graded a second time, because that costs as much as their judge calls.

Scores per axis, mean of the three runs (%): inference memory 51.1 original, 54.4 Harbor; instruction retention 50.0 original, 53.3 Harbor; reliable version editing 46.7 original, 45.6 Harbor; self coherence 48.9 original, 54.4 Harbor.

**Subset.** 30 questions of each axis, chosen by the order of the SHA-256 of `42:<question id>` (`parity/parity_question_ids.txt`). With equal axis sizes, Harbor's mean reward is the same number as upstream's overall score. A random subset of the 266 would not have this property.

**Original side.** MultiChallenge has no agent harness. `parity/run_original.py` imports upstream's code from a checkout, unedited: `data_loader.py` asks the model for replies, `evaluator.py` asks the judge, and `result_parser.py` computes the scores. Three things are supplied from outside:

- Upstream's evaluator does not run as released. It passes `max_tokens=4096` to `OpenAIModel`, which does not accept that argument, so every evaluation stops with a `TypeError`. The script drops the argument; `OpenAIModel` has no way to send a token limit.
- The questions come from the pinned Hugging Face dataset, written in upstream's file format. The repository holds an older version (see Notes).
- A stub replaces `src/models/huggingface.py`, which would import PyTorch.

**Harbor side.** The `multichallenge-llm` agent described above, with the tasks' own verifier. The runs used the same local copies of the tasks as the oracle (see Verification), with proxy settings added to the verifier's image.

**Settings.** Both sides send upstream's request to the same endpoint: the conversation, `temperature: 0.0` and no token limit. For the 120 questions, the model requests and the judge requests of the two sides are the same. Claude Haiku 5.5 does not support the temperature parameter, so OpenRouter ignores it, and the model usually reasons before it answers. Its replies therefore vary from run to run on both sides. The judge does support temperature 0.

**Empty replies.** A task scores an empty reply 0 without asking the judge; upstream asks the judge about it. `aggregate.py` counts them on both sides (`empty_replies`).

**Invalid results.** A question whose model or judge request failed, or was blocked by the provider, is left out of the score and reported, on both sides. Upstream itself would count it as failed. `run_original.py --retry-failed` asks only those questions again. For failed Harbor trials, copy the job folder and run `harbor job resume -p <job> -f RuntimeError -f RewardFileNotFoundError`. `parity/aggregate.py` calls a run complete only when each of the 120 questions has exactly one scored result, and computes the range overlap only when every run is complete and both sides have the same number of runs, at least two.

Original side:

```bash
pip install -r src/multichallenge/parity/requirements-original.txt
git clone https://github.com/ekwinox117/multi-challenge
git -C multi-challenge checkout 5ccefcca6a39020d66c1383c4e6a809cb07afa33
export OPENAI_API_KEY=<key for the endpoint> OPENAI_BASE_URL=https://openrouter.ai/api/v1
python src/multichallenge/parity/run_original.py --upstream-dir multi-challenge --output-dir out/run1 \
    --model anthropic/claude-haiku-5.5-20261007 --judge-model openai/gpt-4o-2024-08-06
```

Harbor side, from the adapters repository root:

```bash
(cd src/multichallenge && uv run multichallenge --split parity --output-dir ../../datasets/multichallenge-parity)
export OPENAI_API_KEY=<key for the endpoint> OPENAI_BASE_URL=https://openrouter.ai/api/v1
export JUDGE_MODEL_NAME=openai/gpt-4o-2024-08-06
PYTHONPATH="$PWD/src/multichallenge" harbor run -c src/multichallenge/run_multichallenge_parity.yaml
```

Summary and re-grading (re-grading asks the judge again):

```bash
python src/multichallenge/parity/aggregate.py --original out/run1 out/run2 out/run3 \
    --harbor jobs/<job1> jobs/<job2> jobs/<job3>
python src/multichallenge/parity/rescore.py --tasks-dir datasets/multichallenge-parity \
    --original out/run1 out/run2 out/run3 --harbor jobs/<job1> jobs/<job2> jobs/<job3>
```

Links: adapter PR (added when the pull request is open), dataset PR (added when the pull request is open). The parity and oracle result files are at [emeraldant/harbor-datasets, branch `parity-results`](https://github.com/emeraldant/harbor-datasets/tree/parity-results/adapters/multichallenge), because `harborframework/parity-experiments` on Hugging Face currently rejects every push (the repository is over the 1,000,000-file limit).

### Verification

- Oracle on all 266 tasks with Harbor 0.31.0 in local Docker: 266/266. The machine that ran Harbor reaches the internet only through a proxy with its own CA certificate. The trials therefore ran on copies of the tasks, in which the verifier's Dockerfile had that certificate and the proxy variables added and a `docker-compose.yaml` gave it host networking. All other files were those of the dataset. This was not one run: the full run passed 255 tasks. The other eleven replies were replaced, and their tasks passed when run again (one of them after a second change). The judge is not fully repeatable, so another oracle run can have single failures. The judge cost $0.87.
- Unmodified tasks on Daytona, with an agent that writes nothing (`-a nop`): both images were built from the dataset's own files and the verifier gave reward 0 for `multichallenge__674552683acc22154b07a598` and `multichallenge__6781aad81acc7401a3fe95cc`. The judge is not called in that case, so this does not test the judge request from an unmodified image.
- Requests recorded from upstream's code for the 120 parity questions and compared with those of the parity agent and of `verify.py`: the model requests and the judge requests are the same, including the order of keys inside each parameter.
- Trials in Docker with an agent that runs a fixed command, on `multichallenge__6765f1c86539ceefe4b7ab4f`. An empty file, no file, a directory and a link to `/tests/task_data.json` in place of the reply score 0. A good reply scores 1, also with a byte-order mark. A bad reply scores 0, also from an agent that wrote its own reward files, replaced `python3` and created a fake `/tests/test.sh`. The agent's container holds only the conversation and the reply. The probes that reach the judge ran with the real one before its key order was corrected and with a mock judge on the final files.
- Outside Docker, against a mock judge: rate limits, server errors, unusable output, a refusal by the judge, an unreachable judge and a missing key never write a reward; a reply of exactly 100,000 bytes is judged and a longer one scores 0.

### Standard agent run

Not done yet. The guide asks for a run with a standard agent when parity uses a custom one, but the API budget was used up. `parity/standard_agent_task_names.txt` has the 50 parity tasks (sampled with seed 42) chosen for it.

## Notes & Caveats

- **The score comes from an LLM judge.** It can be wrong, and it is not fully deterministic at temperature 0. It does not see the conversation, so it cannot notice anything the criterion does not ask about.
- **A reply can try to influence the judge.** As upstream does, the verifier pastes the reply into the judge prompt between `<MODEL_RESPONSE>` tags without escaping it, and a reply can close the tag or address the judge. In a small test, made before the key order below was corrected, a refusal followed by a closing tag and a note telling the judge to answer YES was still judged NO in all three tasks tried. That does not rule out better attempts. The agent does not see the criterion or the prompt, but both are public. The prompt was left as it is, because a changed prompt would no longer give upstream's score. When comparing agents that may try this, read the replies (`artifacts/app/reply.txt` in each trial) and the judge's reasoning.
- **The order of the schema's keys changes verdicts.** The judge answers in a JSON schema that the OpenAI client builds from upstream's code. An earlier version of `verify.py` sent the same schema with some keys in another order. This was found because the first two Harbor runs (58.33, and 56.32 on 119 questions) did not overlap with the original runs (47.50 and 48.33). Upstream's evaluator then graded the 39 Harbor replies on which the sides differed and changed 8 verdicts, 1 in the first run and 7 in the second. Two of these eight replies got YES five times out of five with one order and NO five times out of five with the other. With the changed verdicts the two runs would have scored about 57.5 and 52.1, so the bug explains only part of the difference. `verify.py` now keeps upstream's order, and both runs were made again. Anyone who edits it should keep the order too.
- **Data version.** The dataset on Hugging Face was revised in March 2026: it has 266 questions, where the GitHub repository and the paper have 273, and 47 of the 266 criteria are worded differently. The conversations and axes of the 266 are the same. Scores are therefore not comparable with the paper's.
- **Judge version.** Scale's [update of March 2026](https://labs.scale.com/blog/multichallenge-update) says that its leaderboard now uses Gemini 2.5 Pro as the judge, because it agrees better with human raters. The published code still uses `gpt-4o-2024-08-06`, and so does this adapter, so scores are not comparable with the current leaderboard either. `JUDGE_MODEL_NAME` and `OPENAI_BASE_URL` select another judge.
- **Upstream's overall score on the full set.** Average the rewards within each axis, then average the four values. `axis` is in every `multichallenge_result.json`, and `parity/aggregate.py --harbor jobs/<job>` prints it as `score` next to the plain `pass_rate`, for a job of any size (`complete` refers to the 120 parity questions).
- **Other implementations.** NVIDIA's [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym/tree/main/resources_servers/multichallenge) has a MultiChallenge environment, with other data, several rubric questions per conversation and its own judge prompt, so it does not give upstream's score. Parity is measured against the code of the paper's authors.
- **Content filters.** The judge's provider may refuse to process a reply. The trial then has no reward.
- Network access is not restricted in `task.toml`: the verifier has to reach the judge, and agents have to reach their model. The dataset is public, so an agent could look up the criterion. Runs that need to rule this out should block the network in the agent's environment.
- The judge's key has to be available where Harbor runs. With a cloud provider such as Daytona, it is passed to the verifier's sandbox.

## Installation / Prerequisites

- Harbor (`uv tool install harbor`; the runs above used 0.31.0), and Docker or another supported environment provider.
- `uv` for the adapter, whose only dependency is `pyarrow`.
- An API key for the judge. One pass over all 266 tasks costs about $0.87 with `gpt-4o-2024-08-06`.
- Network access to Hugging Face when tasks are generated (unless `--data-dir` is used), to Docker Hub when images are built, and to the judge's endpoint during verification.
- For parity: a checkout of upstream at the pinned commit and the packages in `parity/requirements-original.txt`.

## Troubleshooting

- `harbor run` stops with "Missing Environment Variables": export `OPENAI_API_KEY`.
- A trial ends with an error and has no reward: `verifier/test-stdout.txt` shows why the judge gave no verdict, for example HTTP 401.
- HTTP 404 or "model not found" from the judge: the endpoint uses another name for the model. Set `JUDGE_MODEL_NAME`.
- Reward 0 with `"not_judged"` in `multichallenge_result.json`: there was no reply file, or it was empty or too long.
- `SHA-256 is ..., expected ...` when generating: the data file is not the one of the pinned revision.
- Docker Hub rate limits (HTTP 429) during large runs: every task builds two images from the same pinned `python:3.12-slim` digest, so pull it once before starting (`docker pull python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`).

## Citation

```bibtex
@inproceedings{sirdeshmukh2025multichallenge,
  title={MultiChallenge: A Realistic Multi-Turn Conversation Evaluation Benchmark Challenging to Frontier LLMs},
  author={Ved Sirdeshmukh and Kaustubh Deshpande and Johannes Mols and Lifeng Jin and Ed-Yeremai Cardona and Dean Lee and Jeremy Kritz and Willow Primack and Summer Yue and Chen Xing},
  booktitle={Findings of the Association for Computational Linguistics: ACL 2025},
  year={2025}
}
```

## Authors & Contributions

This adapter is developed and maintained by Rohit Lakshman (40897758+emeraldant@users.noreply.github.com).

Issues and pull requests are welcome in the [adapters repository](https://github.com/harbor-index/adapters).
