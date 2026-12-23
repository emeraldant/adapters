#!/bin/bash
# Grades /app/answer.txt with upstream's LLM judge (see verify.py), which needs
# OPENAI_API_KEY; the endpoint and model come from OPENAI_BASE_URL and
# MODEL_NAME (task.toml, [verifier.env]).
# verify.py writes the reward (1 for a correct answer, otherwise 0) to
# /logs/verifier/reward.txt. If grading itself fails, for example because the
# judge cannot be reached, it exits non-zero and writes no reward, so that this is
# not mistaken for a wrong answer.
set -uo pipefail

mkdir -p /logs/verifier

python3 -I /tests/verify.py \
    --task-data /tests/task_data.json \
    --answer /app/answer.txt \
    --reward-file /logs/verifier/reward.txt \
    --details-file /logs/verifier/chartmuseum_result.json
