# C5 Hidden-Problem Full Evaluation Report

- **Dataset**: `workstream_c/results/live_results_hidden_problem.csv` (900 rows: 100 tasks $\times$ 3 seeds $\times$ 3 conditions)
- **Manifest**: `workstream_c/manifests/manifest_hidden_problem_100.json` (kept separate from the 10-task pilot in `c5_pilot_results.csv`)

## 1. Overall Condition Metrics (N = 300 per condition)

| Condition | Pass@1 (Passes / 300) | 95% Task CI | Mean Retries | Retry Dist {0, 1, 2} | Mean Prompt Tokens | Mean Completion Tokens | Mean Latency (ms) | Median Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| `no_gate` | **60.00%** (180/300) | [51.67%, 68.33%] | 0.000 | 0:300, 1:0, 2:0 | 711.3 | 587.0 | 4184.8 | 3784.0 |
| `blind_retry` | **59.00%** (177/300) | [50.67%, 67.33%] | 0.137 | 0:277, 1:5, 2:18 | 846.9 | 687.6 | 4865.9 | 3810.9 |
| `shap_hinted_retry` | **56.33%** (169/300) | [47.67%, 65.00%] | 0.140 | 0:277, 1:4, 2:19 | 823.0 | 656.0 | 4717.8 | 3803.1 |

## 2. Task-Level Paired Comparisons (N = 100 Tasks)

| Comparison | $\Delta$ Pass@1 (pp) | 95% Task Bootstrap CI | Paired Permutation $p$ | Trial Losses ($b$) | Trial Gains ($c$) | Net ($c - b$) |
|---|---|---|---|---|---|---|
| `blind_retry` vs `no_gate` | **-1.00 pp** | [-3.00 pp, +0.67 pp] | 0.4986 | 4 | 1 | -3 |
| `shap_hinted_retry` vs `no_gate` | **-3.67 pp** | [-7.00 pp, -1.00 pp] | 0.0317 | 11 | 0 | -11 |
| `shap_hinted_retry` vs `blind_retry` | **-2.67 pp** | [-5.33 pp, -0.67 pp] | 0.0313 | 8 | 0 | -8 |

## 3. Results by Source

| Source | Tasks (Trials / Cond) | `no_gate` Pass@1 | `blind_retry` Pass@1 ($\Delta$) | `shap_hinted_retry` Pass@1 ($\Delta$) |
|---|---|---|---|---|
| `humaneval` | 28 (84) | 80.95% | 77.38% (-3.57 pp) | 69.05% (-11.90 pp) |
| `mbpp` | 70 (210) | 52.86% | 52.86% (+0.00 pp) | 52.38% (-0.48 pp) |
| `hand_easy` | 1 (3) | 33.33% | 33.33% (+0.00 pp) | 33.33% (+0.00 pp) |
| `hand_hard` | 1 (3) | 0.00% | 0.00% (+0.00 pp) | 0.00% (+0.00 pp) |

## 4. Blocked-Handoff Outcomes & Discordance

- **Initially Blocked Instances**: 23 / 300 (7.67%)
- **Initially Passing Instances**: 277 / 300 (92.33%)

| Subset | Instances | `no_gate` Pass@1 | `blind_retry` Pass@1 | `shap_hinted_retry` Pass@1 | `blind_retry` vs `no_gate` ($b$ loss / $c$ gain) | `shap_hinted_retry` vs `no_gate` ($b$ loss / $c$ gain) |
|---|---|---|---|---|---|---|
| Initially BLOCK | 23 | 69.57% (16/23) | 56.52% (13/23) | 21.74% (5/23) | 4 / 1 (-3) | 11 / 0 (-11) |
| Initially PASS | 277 | 59.21% (164/277) | 59.21% (164/277) | 59.21% (164/277) | 0 / 0 (+0) | 0 / 0 (+0) |

- **Blocked Handoffs Reaching Score >= 0.550419 after Retries**: `blind_retry`: 8/23, `shap_hinted_retry`: 6/23

## 5. Triggering Feature & Hint Frequency on Blocked Handoffs

### Initial Triggering Feature (across 23 Blocked Handoffs)
| Feature | Count | Share |
|---|---|---|
| `function_name_preserved` | 19 | 82.6% |
| `sentence_count_ratio` | 3 | 13.0% |
| `length_ratio` | 1 | 4.3% |

### Features Triggering Retries in `shap_hinted_retry` (all retry calls)
| Feature | Retry Call Count |
|---|---|
| `function_name_preserved` | 37 |
| `sentence_count_ratio` | 4 |
| `length_ratio` | 1 |

## 6. Function-Name Mismatches Among Blocked Handoffs

| Condition | Blocked Handoffs | Function-Name Mismatch Count (`not found in generated code`) | Mismatch Rate |
|---|---|---|---|
| `no_gate` | 23 | 3 | 13.04% |
| `blind_retry` | 23 | 6 | 26.09% |
| `shap_hinted_retry` | 23 | 18 | 78.26% |
