#!/bin/bash
# Original-side parity run for the IFBench adapter.
#
# Runs the unmodified upstream IFBench scripts (generate_responses.py and
# run_eval.py at the pinned commit) on the 299 prompts the adapter converts
# (the 300 upstream prompts minus key 105, see EXCLUDED_KEYS in adapter.py).
#
# Usage:
#   OPENAI_API_KEY=<key for the endpoint> ./run_original.sh <output-dir> [run-name]
#
# Settings are taken from the environment, with the values used for the
# recorded parity experiment as defaults:
#   IFBENCH_MODEL        deepseek/deepseek-v4.1-flash-1017
#   IFBENCH_API_BASE     https://openrouter.ai/api/v1
#   IFBENCH_TEMPERATURE  0
#   IFBENCH_MAX_TOKENS   32768
#   IFBENCH_SEED         42
#   IFBENCH_WORKERS      12
#   IFBENCH_UPSTREAM_DIR existing checkout of allenai/IFBench at the pinned
#                        commit with its requirements installed (optional;
#                        when unset, upstream is cloned into <output-dir> and
#                        installed with the versions in the task template's
#                        tests/constraints.txt, which come from upstream uv.lock)
#
# The interpreter and package versions in use are written to
# <output-dir>/<run-name>/pip-freeze.txt.
set -euo pipefail

UPSTREAM_COMMIT="36e538d6c7fd293a810c662db36f2e359f87855d"
OUT="$(mkdir -p "${1:?usage: run_original.sh <output-dir> [run-name]}" && cd "$1" && pwd)"
RUN="${2:-run1}"
MODEL="${IFBENCH_MODEL:-deepseek/deepseek-v4.1-flash-1017}"
API_BASE="${IFBENCH_API_BASE:-https://openrouter.ai/api/v1}"
TEMPERATURE="${IFBENCH_TEMPERATURE:-0}"
MAX_TOKENS="${IFBENCH_MAX_TOKENS:-32768}"
SEED="${IFBENCH_SEED:-42}"
WORKERS="${IFBENCH_WORKERS:-12}"
: "${OPENAI_API_KEY:?set OPENAI_API_KEY to a key for $API_BASE}"

TEMPLATE_TESTS="$(cd "$(dirname "$0")/../src/ifbench/task-template/tests" && pwd)"

if [ -n "${IFBENCH_UPSTREAM_DIR:-}" ]; then
    UPSTREAM="$(cd "$IFBENCH_UPSTREAM_DIR" && pwd)"
    PYTHON="${IFBENCH_PYTHON:-python}"
else
    UPSTREAM="$OUT/IFBench"
    if [ ! -d "$UPSTREAM/.git" ]; then
        git clone https://github.com/allenai/IFBench "$UPSTREAM"
    fi
    git -C "$UPSTREAM" checkout --quiet "$UPSTREAM_COMMIT"
    if [ ! -x "$OUT/venv/bin/python" ]; then
        python3 -m venv "$OUT/venv"
        # Same pins as the Harbor verifier image (upstream uv.lock).
        "$OUT/venv/bin/pip" install --quiet -c "$TEMPLATE_TESTS/constraints.txt" -e "$UPSTREAM"
    fi
    PYTHON="$OUT/venv/bin/python"
    export NLTK_DATA="${NLTK_DATA:-$OUT/nltk_data}"
    # Same NLTK data files as the Harbor verifier image, checked by SHA-256.
    [ -d "$NLTK_DATA/tokenizers/punkt_tab" ] || \
        "$PYTHON" "$TEMPLATE_TESTS/fetch_nltk_data.py" "$NLTK_DATA"
fi

INPUT="$OUT/IFBench_test_299.jsonl"
grep -v '"key": "105",' "$UPSTREAM/data/IFBench_test.jsonl" > "$INPUT"
[ "$(wc -l < "$INPUT")" -eq 299 ] || { echo "expected 299 prompts in $INPUT" >&2; exit 1; }

mkdir -p "$OUT/$RUN"
cd "$UPSTREAM"
# Record the interpreter and package versions that produced this run.
{ "$PYTHON" --version; "$PYTHON" -m pip freeze; } > "$OUT/$RUN/pip-freeze.txt" 2>&1
"$PYTHON" generate_responses.py \
    --api-base "$API_BASE" --api-key "$OPENAI_API_KEY" --model "$MODEL" \
    --input-file "$INPUT" --output-file "$OUT/$RUN/responses.jsonl" \
    --temperature "$TEMPERATURE" --max-tokens "$MAX_TOKENS" --seed "$SEED" \
    --workers "$WORKERS" 2>&1 | tee "$OUT/$RUN/generate.log"
"$PYTHON" -m run_eval \
    --input_data="$INPUT" \
    --input_response_data="$OUT/$RUN/responses.jsonl" \
    --output_dir="$OUT/$RUN/eval" 2>&1 | tee "$OUT/$RUN/eval.log"
