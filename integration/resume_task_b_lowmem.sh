#!/usr/bin/env bash
# Low-memory resume of Task B: B1 (5 key threads) + B2 with 3 worker processes running the 5 existing shards.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
run_shard() {  # shard, key slice
  $PY workstream_c/run_live.py --agent-a-gets-entry-point --arm all --seeds 42 --limit 100 --shard $1/5 --key-slice $2 \
    --output workstream_c/results/shards/live_results_entrypoint_s42_shard$1.csv \
    --cache cache/llm_cache_ep_s42_shard$1.json >> logs/b2_shard$1.log 2>&1
}
$PY b06_llm_judge.py --model gemini-3.5-flash-lite --prompt all --key-slice 0:5 >> logs/b1_judge.log 2>&1 & p0=$!
(run_shard 0 5:9;  run_shard 3 5:9)  & p1=$!
(run_shard 1 9:12; run_shard 4 9:12) & p2=$!
(run_shard 2 12:15)                  & p3=$!
wait $p0 $p1 $p2 $p3
echo "all finished"
for f in workstream_c/results/shards/*.csv; do echo "$(basename $f): $(($(wc -l < $f)-1)) rows"; done
$PY - <<'PYEOF'
import glob, pandas as pd
fs = sorted(glob.glob("workstream_c/results/shards/live_results_entrypoint_s42_shard*.csv"))
d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
d.to_csv("workstream_c/results/live_results_entrypoint_s42.csv", index=False)
print(f"merged {len(fs)} shards -> {len(d)} rows, {d.task_id.nunique()} tasks")
PYEOF
$PY b06_llm_judge.py --summarize
