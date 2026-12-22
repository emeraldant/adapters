#!/bin/bash
# Grades /app/answer.txt against the reference node set.
# verify.py writes the reward (the F1 score, from 0 to 1) to
# /logs/verifier/reward.txt. A non-zero exit means the verifier itself failed,
# which Harbor reports as a verifier error rather than a score of 0.
set -uo pipefail

mkdir -p /logs/verifier

python3 -I /tests/verify.py \
    --task-data /tests/task_data.json \
    --answer /app/answer.txt \
    --reward-file /logs/verifier/reward.txt \
    --details-file /logs/verifier/graphwalks_result.json
