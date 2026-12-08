#!/usr/bin/env bash
# Rerun the planner comparison against Amazon Bedrock (real model calls, costs money).
#
#   AWS_PROFILE=<profile> bench/run_bedrock.sh            # 40-task subset, $2.60 budget (resumes from recorded tasks)
#   AWS_PROFILE=<profile> SUBSET=0 BUDGET_USD=20 bench/run_bedrock.sh   # all 200 tasks
#
# Credentials and profile come from the standard AWS environment. The model is read
# from BEDROCK_MODEL_ID and the region from AWS_REGION. Profiles created with
# `aws login` need the botocore[crt] extra, which is in the dev dependency group.
set -euo pipefail
cd "$(dirname "$0")/.."

export AWS_REGION="${AWS_REGION:-us-west-2}"
export BEDROCK_MODEL_ID="${BEDROCK_MODEL_ID:-us.anthropic.claude-sonnet-4-6}"

uv run python bench/run_benchmark.py --only planners --llm bedrock \
  --subset "${SUBSET:-40}" --budget-usd "${BUDGET_USD:-2.6}" --threads "${THREADS:-4}" --max-minutes "${MAX_MINUTES:-0}" \
  --out bench/results/results_bedrock.json
uv run python bench/render_results.py
