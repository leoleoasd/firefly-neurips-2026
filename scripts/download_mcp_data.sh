#!/bin/bash
# Download the tool_call_agent dataset from Hugging Face (dataset repo leoleoasd/firefly-neurips-2026):
#
#   bash scripts/download_mcp_data.sh [dest]      # dest defaults to $MCP_DATA_DIR, else /data/mcp-data
#
# Layout under dest (what run_grpo_async.sh, run_test.sh and evaluate.py read):
#   mcp_servers_joined.json               MCP tool registry (SERVERS_PATH)
#   data_batches/0/train.jsonl            training tasks, {"index", "prompt", "label", "metadata"} (--prompt-data)
#   data_batches/0/test.jsonl             test tasks, same format
#   data_batches/0/test_tasks.json        test tasks in evaluate.py's format (--task-file test_tasks.json)
#   data_batches/0/dag_trajectories.json  recorded tool calls the tool simulator replays (TRAJECTORY_PATH)
set -euo pipefail

DEST="${1:-${MCP_DATA_DIR:-/data/mcp-data}}"
REPO="${MCP_HF_DATASET:-leoleoasd/firefly-neurips-2026}"

mkdir -p "${DEST}"
hf download "${REPO}" --repo-type dataset --local-dir "${DEST}" \
  --include "mcp_servers_joined.json" "data_batches/0/*"
echo "MCP data in ${DEST}; launch with MCP_DATA_DIR=${DEST}"
