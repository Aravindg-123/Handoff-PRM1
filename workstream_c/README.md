# Workstream C: Live End-to-End Evaluation

This directory contains the live evaluation harness, experimental runners, and offline verification/analysis scripts for Workstream C.

## Requirements and Offline Setup
- **Hugging Face Model Cache**: `sentence-transformers/all-MiniLM-L6-v2` must be cached locally (`~/.cache/huggingface/hub`); runners execute with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- **Dependencies**: Python 3.10.7 (`py -3.10`) with packages listed in root `requirements.txt` plus spaCy `en_core_web_sm`.
- **API Keys**: Root `.env` with `GEMINI_API_KEY_1` .. `GEMINI_API_KEY_18` (~500 observed requests/day per key on `gemini-3.5-flash-lite`).

## Exact Reproduction Commands

### 1. Pre-Flight Key Connectivity Check
```powershell
py -3.10 workstream_c/check_key_quota.py
```

### 2. C2/C3 Main Live Evaluation (300 Tasks x 3 Seeds x 7 Arms x 2 Conditions = 12,600 Rows)
Per-seed execution with disjoint key slices and caches (resumable):
```powershell
py -3.10 workstream_c/run_live.py --seeds 42 --key-slice 0:5 --cache-path cache/llm_cache_s42.json --output workstream_c/results/live_results_main_s42.csv
py -3.10 workstream_c/run_live.py --seeds 43 --key-slice 5:10 --cache-path cache/llm_cache_s43.json --output workstream_c/results/live_results_main_s43.csv
py -3.10 workstream_c/run_live.py --seeds 44 --key-slice 10:15 --cache-path cache/llm_cache_s44.json --output workstream_c/results/live_results_main_s44.csv
```

### 3. C2/C3 Verification, Sensitivity & Figure Generation (Offline, 0 API Calls)
```powershell
py -3.10 verify_live_stats.py --csv workstream_c/results/live_results_main.csv
py -3.10 workstream_c/analysis_checks.py
py -3.10 workstream_c/audit_hardcoding.py
py -3.10 workstream_c/audit_aliased_sensitivity.py
py -3.10 workstream_c/audit_c4_exploratory.py
py -3.10 workstream_c/generate_figures.py
```

### 4. C4 Workstream A Organic Scoring & Exploratory Transfer (Offline, 0 API Calls)
Requires Workstream A's `organic_dataset_raw.csv` at `workstream_a_inputs/results/tables/organic_dataset_raw.csv`:
```powershell
py -3.10 workstream_c/evaluate_workstream_a_organic.py
```

### 5. C5 Hidden-Problem Evaluation (100 Tasks x 3 Seeds x 3 Conditions = 900 Rows)
Uses `workstream_c/manifests/manifest_hidden_problem_100.json` with per-seed caches `cache/llm_cache_c5_main_s{seed}.json` (separate from pilot cache `cache/llm_cache_c5_pilot_s42.json`):
```powershell
# Single-command run / resume across all 3 seeds:
py -3.10 workstream_c/run_hidden_problem.py --seeds 42 43 44 --output workstream_c/results/live_results_hidden_problem.csv

# Or parallel per-seed execution with non-overlapping key slices:
py -3.10 workstream_c/run_hidden_problem.py --seeds 42 --key-slice 0:6 --output workstream_c/results/live_results_hidden_problem_s42.csv
py -3.10 workstream_c/run_hidden_problem.py --seeds 43 --key-slice 6:12 --output workstream_c/results/live_results_hidden_problem_s43.csv
py -3.10 workstream_c/run_hidden_problem.py --seeds 44 --key-slice 12:18 --output workstream_c/results/live_results_hidden_problem_s44.csv

# Offline analysis of C5 results:
py -3.10 workstream_c/analyze_hidden_problem.py
```
