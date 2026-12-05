#!/usr/bin/env bash
# Task B with every Gemini key working in parallel.
#   B1 (LLM judge, ~1,450 calls): one thread per key in keys [0, B1_KEYS).
#   B2 (entry-point ablation, 100 tasks, seed 42): B2_SHARDS processes (default 5; each loads
#       ~0.7 GB of models) on disjoint task shards, each with its own output CSV, cache and key slice;
#       within a process KeyPool round-robins over its keys. Shards are merged at the end.
# Keys come from .env (GEMINI_API_KEY_1..N); nothing here prints them. Both steps are resumable:
# rerun the script and finished rows are skipped.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
MODEL=gemini-3.5-flash-lite
NKEYS=$($PY -c "from workstream_c.harness.key_manager import find_api_keys as f; print(len(f()))")
B1_KEYS=${B1_KEYS:-5}
B2_SHARDS=${B2_SHARDS:-5}
B2_KEYS=$((NKEYS - B1_KEYS))
mkdir -p logs cache workstream_c/results/shards
echo "keys: $NKEYS  (B1: $B1_KEYS threads; B2: $B2_KEYS keys over $B2_SHARDS processes)"

$PY b06_llm_judge.py --model $MODEL --prompt all --key-slice 0:$B1_KEYS > logs/b1_judge.log 2>&1 &
pids=($!)

for ((k = 0; k < B2_SHARDS; k++)); do
  lo=$((B1_KEYS + k * B2_KEYS / B2_SHARDS)); hi=$((B1_KEYS + (k + 1) * B2_KEYS / B2_SHARDS))
  $PY workstream_c/run_live.py --agent-a-gets-entry-point --arm all --seeds 42 --limit 100 \
    --shard $k/$B2_SHARDS --key-slice $lo:$hi \
    --output workstream_c/results/shards/live_results_entrypoint_s42_shard$k.csv \
    --cache cache/llm_cache_ep_s42_shard$k.json > logs/b2_shard$k.log 2>&1 &
  pids+=($!)
done

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "all processes finished (any failed: $fail)"

$PY - <<'EOF'
import glob, pandas as pd
fs = sorted(glob.glob("workstream_c/results/shards/live_results_entrypoint_s42_shard*.csv"))
d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
d.to_csv("workstream_c/results/live_results_entrypoint_s42.csv", index=False)
print(f"merged {len(fs)} shards -> {len(d)} rows, {d.task_id.nunique()} tasks")
EOF
$PY b06_llm_judge.py --summarize
