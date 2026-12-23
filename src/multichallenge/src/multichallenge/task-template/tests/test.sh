#!/bin/bash
# Grades /app/reply.txt with the MultiChallenge LLM judge.
# verify.py writes the reward (1 if the reply meets the criterion, otherwise 0)
# to /logs/verifier/reward.txt. If no verdict can be obtained (no API key, API
# error, malformed judge output), it exits non-zero and writes no reward, so that
# this is not mistaken for a failed criterion.
set -uo pipefail

mkdir -p /logs/verifier
rm -f /logs/verifier/reward.txt /logs/verifier/reward.json

python3 -I /tests/verify.py \
    --task-data /tests/task_data.json \
    --reply /app/reply.txt \
    --reward-file /logs/verifier/reward.txt \
    --details-file /logs/verifier/multichallenge_result.json
