# Workstream C: Live End-to-End Evaluation — Final Results Summary

**Author**: Vemisetty Harshil (Owner: Workstream C — Live End-to-End Evaluation)  
**Date**: November 7, 2026  
**Status**: COMPLETE (12,600 live trials across 300 held-out tasks $\times$ 3 seeds $\times$ 7 arms $\times$ 2 conditions)  
**Branch**: `workstream-c-live-eval`  
**Protocol Specification**: Frozen protocol per `experiment_workplan.md`  

---

## 1. Executive Summary & Gate Decision Assessment

Workstream C evaluates the downstream impact of the lightweight **Handoff Process Reward Model (PRM)** in a multi-agent coding pipeline where **Agent A** produces context handoffs and **Agent B** generates code based solely on those handoffs.

The evaluation adheres strictly to the frozen protocol:
- **Held-Out Test Set**: 300 tasks from `manifest_live_test.json` (verified **zero task overlap** with the 248 train/dev tasks in `features_v2.csv`).
- **Paired Experimental Design**: Every task is evaluated under both **clean** and **corrupted** handoff conditions across **3 random seeds** (42, 43, 44).
- **Sampling Protocol**: Agent A sampled at `temperature = 0.7` to induce realistic planning variation; Agent B (coder) and the LLM Judge evaluated greedily at `temperature = 0.0`.
- **Operating Threshold**: Frozen headline threshold $t = 0.550419$ (raw probability from `results/frozen_threshold.json`, calibrated on dev out-of-fold predictions to cap clean false blocks at $\le 5\%$; zero live re-tuning).
- **Model Family**: All agents and the judge utilize the same model family (`gemini-3.5-flash-lite`) to eliminate cross-model capability confounds.

### Gate 1 vs. Gate 2 Assessment (`experiment_workplan.md`)

- **Gate 1 (Organic-Error Detection)**: **NEGATIVE-RESULT BAND (`0.50–0.65`)**. `experiment_workplan.md` specifies Gate 1 using AUROC on organic errors ($\ge 0.75$ to retain detection-gate framing; $0.50\text{--}0.65$ to switch to negative-result framing). On clean live handoffs ($N = 900$: 526 pass, 374 fail), Stage-1 PRM achieves AUROC = **0.5489** (`0.549`, 95% task bootstrap CI `[0.4945, 0.5974]`) and AUPRC = **0.6600** (95% CI `[0.5912, 0.7278]`). *(Workstream B's offline dev AUROC of 0.918 [0.883, 0.948] (RF, 11 features, task bootstrap; `results/workstream_B_results.md` §6.1) measured synthetic corruption detection, not Gate 1 organic detection. An earlier draft quoted 0.884 ± 0.021, which has no source in any results file.)*
- **Gate 2 (Live End-to-End Evidence)**: `experiment_workplan.md` specifies no numeric Pass@1 threshold (`+5.0 pp` removed because it has no source in `experiment_workplan.md` or Workstream B outputs). Gate 2 checks whether the gate helps on organic or realistic-prevalence arms versus injected corruptions only:
  - *Combined paired live benchmark ($N = 1,800$)*: Stage-1 PRM yields **+3.83 pp** strict (62.17% vs 58.33%, $p = 0.0000$, 95% task CI `[+2.61, +5.11]`) and **+3.11 pp** aliased (68.67% vs 65.56%, $p = 0.0000$, 95% task CI `[+2.00, +4.28]`). Cascade yields **+4.00 pp** strict (62.33% vs 58.33%, $p = 0.0000$, 95% task CI `[+2.78, +5.33]`) and **+3.28 pp** aliased (`68.83%` vs `65.56%`).
  - *Corrupted handoffs ($N = 900$)*: Stage-1 PRM yields **+7.00 pp** strict (65.22% vs 58.22%) and **+6.22 pp** aliased (67.89% vs 61.67%, $p = 0.0000$).
  - *Clean organic handoffs ($N = 900$)*: Stage-1 PRM yields **+0.67 pp** strict (59.11% vs 58.44%) and **+0.00 pp** aliased (69.44% vs 69.44%, $p = 1.0000$), with a 6.56% (59/900) clean false-block rate.

### Gate 2 Observed Scorecard (vs. `experiment_workplan.md`)

| Evaluation Dimension | Protocol Reference | Target Arm | Observed Metric |
|---|---|---|---|
| **Gate 1 (Organic AUROC)** | `experiment_workplan.md` ($0.50\text{--}0.65$ negative-result band) | Stage-1 PRM on Clean Handoffs ($N=900$) | AUROC **0.5489** (`[0.4945, 0.5974]`), AUPRC **0.6600** (`[0.5912, 0.7278]`) |
| **Gate 2 (Combined Paired Live)** | `experiment_workplan.md` (no numeric pp threshold) | Stage-1 PRM ($t = 0.5504$) | **+3.83 pp** strict (`62.17%` vs `58.33%`, `[+2.61, +5.11]`, $p = 0.0000$) / **+3.11 pp** aliased (`68.67%` vs `65.56%`) |
| **Gate 2 (Cascade Combined)** | `experiment_workplan.md` (no numeric pp threshold) | Stage 1+2 Cascade | **+4.00 pp** strict (`62.33%` vs `58.33%`, `[+2.78, +5.33]`, $p = 0.0000$) / **+3.28 pp** aliased (`68.83%` vs `65.56%`) |
| **Cascade vs. LLM Judge** | Efficiency comparison | Stage 1+2 Cascade vs. LLM Judge | Cascade **+4.00 pp** (`1,033.5` tokens/trial) vs. LLM Judge **+1.83 pp** (`1,144.1` tokens/trial) |
| **Clean False-Block Rate** | `b03_threshold.py` ($\le 5.0\%$ on all clean dev OOF) | Stage-1 PRM on Clean Handoffs | **6.56%** (59 / 900 clean trials blocked; **8.75%**, 46 / 526 passing clean trials blocked) |
| **Heuristics & Fallback Baselines** | Baseline comparison | `deterministic`, `always_fallback` | `deterministic`: **70.22%** strict (**+11.89 pp**) / **70.28%** aliased; `always_fallback`: **71.17%** strict (**+12.83 pp**) / **71.17%** aliased |

---

## 2. Primary Results Table: All Experimental Arms (Strict Grading)

Results across all 12,600 live trials (300 tasks $\times$ 3 seeds $\times$ 7 arms $\times$ 2 conditions). Primary evaluation uses **strict grading** (requiring exact function name match with test suite). `always_fallback` serves as a reference baseline (bypassing handoffs to evaluate raw problem execution directly).

| Arm | Description | Clean Pass@1 (%) | Corrupted Pass@1 (%) | Overall Pass@1 (%) | 95% Task-Level Bootstrap CI | $\Delta$ vs. Ungated (pp) | Paired $b / c$* | Pooled McNemar $p$* | Mean Latency (ms) | Median Latency (ms) | Mean Tokens / Trial |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **ungated** | No verification (control) | 58.44% | 58.22% | **58.33%** | [53.72%, 62.94%] | Baseline | — | — | 1,889.1 ms | 1,605.1 ms | 642.7 |
| **stage1_only** | PRM classifier ($t = 0.5504$) | 59.11% | 65.22% | **62.17%** | [57.44%, 66.83%] | **+3.83 pp** | $b=8, c=77$ | **$p = 0.0000$** | 2,612.9 ms | 2,146.3 ms | 603.4 |
| **cascade** | Stage 1 + Stage 2 Judge | 59.22% | 65.44% | **62.33%** | [57.61%, 67.00%] | **+4.00 pp** | $b=10, c=82$ | **$p = 0.0000$** | 3,479.5 ms | 2,981.9 ms | 1,033.5 |
| **llm_judge** | Standalone Gemini Judge | 58.56% | 61.78% | **60.17%** | [55.50%, 64.83%] | **+1.83 pp** | $b=2, c=35$ | **$p = 0.0000$** | 2,906.3 ms | 2,527.3 ms | 1,144.1 |
| **agent_ask** | Clarifier agent on block | 58.22% | 60.11% | **59.17%** | [54.50%, 63.89%] | **+0.83 pp** | $b=50, c=65$ | $p = 0.1915$ | 3,507.9 ms | 2,867.6 ms | 1,610.7 |
| **deterministic** | Heuristic syntax/regex | 70.67% | 69.78% | **70.22%** | [65.33%, 75.06%] | **+11.89 pp** | $b=42, c=256$ | **$p = 0.0000$** | 1,734.3 ms | 1,482.3 ms | 334.6 |
| **always_fallback**| Reference baseline (raw problem) | 71.11% | 71.22% | **71.17%** | [66.22%, 76.11%] | **+12.83 pp** | $b=54, c=285$ | **$p = 0.0000$** | 1,750.6 ms | 1,467.4 ms | 218.5 |

*\*Definition of Discordant Counts ($b$ and $c$)*:
- $b$: count of trials where `ungated` passed ($1$) and `arm` failed ($0$) [arm loss / regression].
- $c$: count of trials where `ungated` failed ($0$) and `arm` passed ($1$) [arm win / catch].
- Net improvement $= c - b$. Exact two-sided binomial test $p$-value tested against null $H_0: p = 0.5$ on $b + c$.
- Tested on the pooled $N=1,800$ paired trials. Task-clustered paired permutation tests on task-average Pass@1 yield: `stage1_only` $p = 0.0000$, `cascade` $p = 0.0000$, `llm_judge` $p = 0.0000$, `agent_ask` $p = 0.2073$, `deterministic` $p = 0.0000$, `always_fallback` $p = 0.0000$.

### Random-Gate Control Comparison

To determine whether Stage-1 PRM gains arise from discriminative feature filtering rather than the mere rate of falling back to raw problems, an empirical random gate control was evaluated (1,000 simulations matching the exact strata block rates: 6.56% on clean, 31.78% on corrupted):
- **Real Stage-1 PRM Pass@1**: **62.17%**
- **Random Gate Expected Pass@1**: **60.99%** [95% CI: 60.28%, 61.67%]
- **Difference (Real - Random)**: **+1.18 pp** [95% task bootstrap CI: +0.39 pp, +2.00 pp], paired permutation test $p = 0.0045$.
- *Conclusion*: Stage-1 PRM provides a statistically significant +1.18 pp advantage over random fallback, confirming informative gating beyond fallback rate alone.

### False-Block Analysis & Dev Target Comparison

- **Definition (a) - Fraction of all clean handoffs blocked**: **59 / 900 (6.56%)**
- **Definition (b) - Fraction of passing clean handoffs blocked**: **46 / 526 (8.75%)**
- *Target Alignment*: In `b03_threshold.py`, the threshold calibration defined `good = y == 1` across all clean dev handoffs. Thus, the 5% dev target was the **fraction of all clean handoffs blocked**. Comparing like with like: **6.56% observed vs. 5.00% target**.

---

## 3. Sensitivity Analysis: Aliased Grading (All 7 Arms)

When Agent B implements a functionally correct solution under an alternative function name, strict grading marks the execution as failed (`Function '{entry_point}' not found in generated code`). To test robustness against naming discrepancies, an offline sensitivity analysis re-graded all 12,600 cached outputs by binding the generated function to the required `entry_point`.

### A. Primary vs. Aliased Pass@1 Comparison

| Arm | Strict Clean | Aliased Clean | Strict Corr | Aliased Corr | Strict Overall | Aliased Overall |
|---|---|---|---|---|---|---|
| **ungated** | 58.44% | **69.44%** | 58.22% | **61.67%** | 58.33% | **65.56%** |
| **stage1_only** | 59.11% | **69.44%** | 65.22% | **67.89%** | 62.17% | **68.67%** |
| **cascade** | 59.22% | **69.56%** | 65.44% | **68.11%** | 62.33% | **68.83%** |
| **llm_judge** | 58.56% | **69.56%** | 61.78% | **65.22%** | 60.17% | **67.39%** |
| **deterministic** | 70.67% | **70.78%** | 69.78% | **69.78%** | 70.22% | **70.28%** |
| **always_fallback**| 71.11% | **71.11%** | 71.22% | **71.22%** | 71.17% | **71.17%** |
| **agent_ask** | 58.22% | **69.33%** | 60.11% | **66.33%** | 59.17% | **67.83%** |

### B. Task-Level Paired Inference vs. Ungated (Aliased Sensitivity)

| Arm | Condition | Aliased Pass@1 | $\Delta$ vs. Ungated | 95% Task Bootstrap CI | Permutation $p$ |
|---|---|---|---|---|---|
| **stage1_only** | Clean Only | 69.44% | +0.00 pp | [-0.56 pp, +0.67 pp] | $p = 1.0000$ |
| **stage1_only** | Corrupted Only | 67.89% | **+6.22 pp** | [+4.22 pp, +8.33 pp] | **$p = 0.0000$** |
| **stage1_only** | Overall | 68.67% | **+3.11 pp** | [+2.00 pp, +4.28 pp] | **$p = 0.0000$** |
| **cascade** | Clean Only | 69.56% | +0.11 pp | [-0.56 pp, +0.78 pp] | $p = 1.0000$ |
| **cascade** | Corrupted Only | 68.11% | **+6.44 pp** | [+4.44 pp, +8.67 pp] | **$p = 0.0000$** |
| **cascade** | Overall | 68.83% | **+3.28 pp** | [+2.17 pp, +4.50 pp] | **$p = 0.0000$** |
| **deterministic** | Overall | 70.28% | **+4.72 pp** | [+2.06 pp, +7.22 pp] | **$p = 0.0003$** |
| **always_fallback**| Overall | 71.17% | **+5.61 pp** | [+2.72 pp, +8.39 pp] | **$p = 0.0001$** |

### C. Random-Gate Control under Aliasing

- **Aliased Stage-1 Pass@1**: **68.67%**
- **Aliased Random Gate Expected**: **67.50%**
- **Difference (Real - Random)**: **+1.17 pp** [95% task bootstrap CI: +0.47 pp, +1.90 pp], paired permutation test $p = 0.0017$.

### D. Per-Corruption Interception Rates & Recovery under Aliasing

| Corruption Type | $N$ | Stage-1 Block % | Cascade Block % | Ungated Alias Pass@1 | Stage-1 Alias Pass@1 | Net Gain (pp) |
|---|---|---|---|---|---|---|
| **over_summarization** | 87 | 98.9% | 98.9% | 41.38% | 68.97% | **+27.59 pp** |
| **tool_result_drop** | 86 | 87.2% | 96.5% | 54.65% | 75.58% | **+20.93 pp** |
| **truncation** | 78 | 66.7% | 69.2% | 65.38% | 71.79% | **+6.41 pp** |
| **entity_omission** | 90 | 22.2% | 25.6% | 61.11% | 65.56% | **+4.44 pp** |
| **negate_edge_case** | 90 | 16.7% | 17.8% | 73.33% | 75.56% | **+2.22 pp** |
| **fake_completion** | 107 | 3.7% | 3.7% | 50.47% | 52.34% | **+1.87 pp** |
| **signature_rename** | 95 | 27.4% | 27.4% | 71.58% | 72.63% | **+1.05 pp** |
| **inject_false_constraint**| 91 | 3.3% | 4.4% | 65.93% | 65.93% | +0.00 pp |
| **invert_objective** | 81 | 4.9% | 6.2% | 64.20% | 64.20% | +0.00 pp |
| **wrong_algorithm_name**| 95 | 6.3% | 6.3% | 69.47% | 69.47% | +0.00 pp |

*Sensitivity Takeaways*:
1. Under aliasing, ungated clean Pass@1 is 69.44% (625/900) vs 58.44% strict (+11.00 pp), matching `stage1_only` clean (69.44%, 625/900).
2. On corrupted handoffs, Stage-1 PRM retains +6.22 pp over ungated (67.89% vs 61.67%, $p < 0.0001$), concentrated in `over_summarization` (+27.59 pp), `tool_result_drop` (+20.93 pp), and `truncation` (+6.41 pp).
3. `always_fallback` (71.17%) and `deterministic` (70.28%) remain the highest Pass@1 arms under aliasing, above `cascade` (68.83%) and `stage1_only` (68.67%).
4. **Reconciliation of 625 vs. 626 Clean Aliased Count**: Filtering aliasing strictly to rows whose `error_message` contains `"not found in generated code"` under a 1.0s execution timeout (`audit_aliased_sensitivity.py`) yields 625/900 (69.44%) for `ungated` and `stage1_only` and 626/900 (69.56%) for `cascade`. An earlier untimeouted script evaluating all strict-failing rows (`run_round_analysis.py`) flipped timeout trial `mbpp_470` seed 44 (`Execution timed out after 5.0 seconds.`), producing 626/900 (69.56%) for `ungated` (and `mbpp_472` seed 43 in `stage1_only`/`cascade`, giving 627/900 = 69.67%).

---

## 4. Subgroup Analysis, C4 Exploratory CV & Quota Verification

### A. Performance by Task Benchmark Source (Strict Grading)

| Source | Tasks ($n$) | ungated | stage1_only | cascade | llm_judge | agent_ask | deterministic | always_fallback |
|---|---|---|---|---|---|---|---|---|
| **HumanEval** | 84 (504 trials) | 75.60% | **86.71%** (+11.11 pp) | **86.71%** (+11.11 pp) | 79.56% | 82.34% | 87.10% | 89.09% |
| **MBPP** | 209 (1,254 trials) | 51.20% | **52.15%** (+0.96 pp) | **52.39%** (+1.20 pp) | 52.15% | 49.76% | 63.16% | 63.80% |
| **Hand-Crafted Easy** | 4 (24 trials) | 83.33% | **83.33%** (+0.00 pp) | **83.33%** (+0.00 pp) | 83.33% | 75.00% | 100.00% | 100.00% |
| **Hand-Crafted Hard** | 3 (18 trials) | 38.89% | **44.44%** (+5.56 pp) | **44.44%** (+5.56 pp) | 44.44% | 44.44% | 44.44% | 44.44% |
| **Hand-Crafted (All)**| 7 (42 trials) | 64.29% | **66.67%** (+2.38 pp) | **66.67%** (+2.38 pp) | 66.67% | 61.90% | 76.19% | 76.19% |

### B. Seed Consistency (42, 43, 44)

| Seed | Trials ($n$) | ungated | stage1_only | cascade | llm_judge | agent_ask | deterministic | always_fallback |
|---|---|---|---|---|---|---|---|---|
| **Seed 42** | 600 | 57.67% | 62.00% (+4.33 pp) | 62.17% (+4.50 pp) | 59.83% | 59.50% | 70.67% | 71.67% |
| **Seed 43** | 600 | 59.00% | 62.67% (+3.67 pp) | 62.67% (+3.67 pp) | 60.50% | 58.00% | 70.17% | 71.00% |
| **Seed 44** | 600 | 58.33% | 61.83% (+3.50 pp) | 62.17% (+3.83 pp) | 60.17% | 60.00% | 69.83% | 70.83% |

Across seeds 42, 43, and 44, `stage1_only` minus `ungated` Pass@1 ranges from +3.50 pp to +4.33 pp.

### C. Exploratory C4 Logistic Regression (Fitted on the Live Test Set)

**Exploratory Warning**: The cross-validated models in `workstream_c/audit_c4_exploratory.py` are **exploratory** and were **fitted directly on the 300-task live test set clean handoffs** ($N = 900$ trials) using 5-fold `GroupKFold` grouped by `task_id` (240 training tasks / 60 validation tasks per fold).

| Model (5-Fold Task-Grouped CV) | Mean Fold AUROC ($\pm$ SD) | Pooled Out-of-Fold AUROC | 95% Task Bootstrap CI |
|---|---|---|---|
| **Source-Only Baseline** (source dummies) | `0.6361 +/- 0.0398` | **0.5994** | `[0.5439, 0.6551]` |
| **11 Features + Source** (L2 logistic regression) | `0.7096 +/- 0.0271` | **0.7094** | `[0.6600, 0.7573]` |

Fold AUROCs for Source-Only: `[0.6128, 0.6184, 0.7143, 0.6063, 0.6288]`. Fold AUROCs for 11 Features + Source: `[0.7488, 0.6888, 0.7228, 0.6712, 0.7163]` ($\Delta$ Pooled OOF AUROC = **+0.1100** over source-only).

### D. Manifest & API Quota Verification

- **Manifest Confirmation**: `workstream_c/manifests/manifest_live_test.json` contains all 300 live test tasks matching `live_results_main.csv` (`set(csv_tasks) == set(manifest_live_test)`). No file named `manifest_main_300.json` exists in the repository or git history.
- **API Daily Quota**: Observed free-tier capacity on `gemini-3.5-flash-lite` is **~500 RPD per key** (**~9,000 RPD total** across 18 keys; not 27,000 RPD).

---

## 5. Experimental Limitations & Design Caveats

1. **Design Limitation: Agent A Prompt Template Lacks Entry Point**:
   - In both the C2/C3 live harness and the root `agents.py` pipeline (`agent_a_plan(problem)`), Agent A receives only `Problem: {problem}` with no `entry_point` specified.
   - For HumanEval, 100% of tasks define the function signature in the problem docstring. For MBPP, only 14.83% of tasks name the target function in the problem statement.
   - Consequently, on MBPP, Agent A invents plausible function names in prose. Agent B incorporates these names, leading to unit-test name mismatches (`Function not found in generated code`). This represents an inherent design limitation of the multi-agent pipeline architecture inherited from the original pipeline, not an artifact of gating.
2. **Benchmark Composition (~70% MBPP, No LiveCodeBench)**:
   - The test set consists of 209 MBPP tasks (69.67%), 84 HumanEval tasks (28.00%), and 7 hand-crafted tasks (2.33%). Because MBPP tasks feature shorter, less constraint-dense prompts without entry point names, PRM gating benefits are concentrated on HumanEval (+11.11 pp) and diluted in aggregate (+3.83 pp).
3. **Model Family Uniformity**:
   - Agent A, Agent B, and the LLM Judge all utilized `gemini-3.5-flash-lite`. Cross-family multi-agent dynamics (e.g. Claude planner to GPT coder) remain unmeasured.
4. **Agent A Sampling Temperature Protocol**:
   - Agent A's sampling temperature was set to `0.7` across seeds 42, 43, and 44 to introduce realistic semantic plan variation across seeds.
5. **Laptop Interruption & Recovery on Seed 42**:
   - A laptop restart interrupted Seed 42 at row 4,050. The process was verified clean (0 truncated rows, cache JSON intact), and safely resumed using fresh keys, reaching exactly 4,200 rows with 0 duplicate keys.

---

## 6. Workstream A Organic Dataset Scoring (`workstream_a_organic_report.md`)

Evaluated `workstream_a_inputs/results/tables/organic_dataset_raw.csv` (122 handoffs, 41 tasks) with the Stage-1 pipeline (`Stage1Classifier`, 11 features) at `threshold_raw = 0.550419` and `0.330`:

- **Set A (23 Tasks Not in `features_v2.csv`, $N=69$ rows, Clean Held-Out)**:
  - `label_majority` (44 pos / 25 neg): AUROC = **0.8073** (`[0.6372, 0.9333]`), AUPRC = **0.8834** (`[0.7501, 0.9715]`); at `0.5504` CM = `43/20/5/1` (block rate **8.70%**); at `0.330` CM = `43/24/1/1` (block rate **2.90%**).
  - `label_discard_policy` (44/24, $N=68$): AUROC = **0.8040** (`[0.6210, 0.9329]`), AUPRC = **0.8847** (`[0.7510, 0.9726]`).
  - `label_robust_positive` (44/25, $N=69$): AUROC = **0.8073** (`[0.6372, 0.9333]`), AUPRC = **0.8834** (`[0.7501, 0.9715]`).
- **Set B (All 41 Tasks, $N=122$ rows; Includes 18 Tasks Stage-1 RF Was Trained On)**:
  - `label_majority` (95 pos / 27 neg): AUROC = **0.7583** (`[0.6078, 0.8790]`), AUPRC = **0.9196** (`[0.8439, 0.9725]`); at `0.5504` CM = `90/22/5/5` (block rate **8.20%**); at `0.330` CM = `92/26/1/3` (block rate **3.28%**).
- **Exploratory Transfer (Refitted on 278 Live Clean Tasks Excluding 22 Shared Tasks $\rightarrow$ Tested on All 41 Organic Tasks)**:
  - `source_only_baseline` (`label_majority`): AUROC = **0.5772** (`[0.4464, 0.7318]`), AUPRC = **0.8064**.
  - `11feat_only` (`label_majority`): AUROC = **0.8320** (`[0.6772, 0.9417]`), AUPRC = **0.9391**.
  - `11feat_plus_source` (`label_majority`): AUROC = **0.8004** (`[0.6557, 0.9146]`), AUPRC = **0.9369**.

---

## 7. C5 Hidden-Problem Full Evaluation (`c5_hidden_problem_report.md`)

Evaluated `workstream_c/manifests/manifest_hidden_problem_100.json` (100 tasks: 70 `mbpp`, 28 `humaneval`, 1 `hand_easy`, 1 `hand_hard` $\times$ seeds 42, 43, 44 $\times$ 3 conditions = **900 rows** in `workstream_c/results/live_results_hidden_problem.csv`; separate from the 10-task pilot):

| Condition | Pass@1 (Passes / 300) | 95% Task CI | Mean Retries | Mean Prompt / Compl Tokens | Mean Latency |
|---|---|---|---|---|---|
| **no_gate** | **60.00%** (180/300) | `[51.67%, 68.33%]` | 0.000 | 711.3 / 587.0 | 4,184.8 ms |
| **blind_retry** | **59.00%** (177/300) | `[50.67%, 67.33%]` | 0.137 | 846.9 / 687.6 | 4,865.9 ms |
| **shap_hinted_retry** | **56.33%** (169/300) | `[47.67%, 65.00%]` | 0.140 | 823.0 / 656.0 | 4,717.8 ms |

- **Task-Level Paired Deltas**: `blind_retry` vs `no_gate` = **-1.00 pp** (`[-3.00, +0.67]`, $p = 0.4986$, $b=4, c=1$); `shap_hinted_retry` vs `no_gate` = **-3.67 pp** (`[-7.00, -1.00]`, $p = 0.0317$, $b=11, c=0$); `shap_hinted_retry` vs `blind_retry` = **-2.67 pp** (`[-5.33, -0.67]`, $p = 0.0313$, $b=8, c=0$).
- **Blocked Handoffs (23 / 300 = 7.67%)**: `no_gate` = **69.57%** (16/23), `blind_retry` = **56.52%** (13/23), `shap_hinted_retry` = **21.74%** (5/23). Function-name mismatches among the 23 blocked handoffs: `no_gate` = **3** (13.04%), `blind_retry` = **6** (26.09%), `shap_hinted_retry` = **18** (78.26%). Initial triggering features: `function_name_preserved` (19), `sentence_count_ratio` (3), `length_ratio` (1).
