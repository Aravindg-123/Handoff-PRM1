# Workstream A Organic Dataset Scoring Report (Workstream C Stage-1 Pipeline)

- **Input**: `workstream_a_inputs/results/tables/organic_dataset_raw.csv` (122 handoffs, 41 tasks)
- **Thresholds Evaluated**: Frozen raw threshold `0.550419` (`results/frozen_threshold.json`) and `0.330`

## 1. Set A: Held-Out 23 Tasks (Not in `features_v2.csv`, Clean Result)

### By Label Policy

| Policy | N (Tasks) | Pos / Neg | AUROC [95% CI] | AUPRC [95% CI] | t=0.5504 CM (TP/FP/TN/FN) | t=0.5504 Block % | t=0.330 CM (TP/FP/TN/FN) | t=0.330 Block % |
|---|---|---|---|---|---|---|---|---|
| `label_majority` | 69 (23) | 44/25 | 0.8073 [0.6372, 0.9333] | 0.8834 [0.7501, 0.9715] | 43/20/5/1 | 8.70% | 43/24/1/1 | 2.90% |
| `label_discard_policy` | 68 (23) | 44/24 | 0.8040 [0.6210, 0.9329] | 0.8847 [0.7510, 0.9726] | 43/19/5/1 | 8.82% | 43/23/1/1 | 2.94% |
| `label_robust_positive` | 69 (23) | 44/25 | 0.8073 [0.6372, 0.9333] | 0.8834 [0.7501, 0.9715] | 43/20/5/1 | 8.70% | 43/24/1/1 | 2.90% |

### By Agent-A Tier (`label_majority`)

| Tier | N (Tasks) | Pos / Neg | AUROC [95% CI] | AUPRC [95% CI] | t=0.5504 CM (TP/FP/TN/FN) | t=0.5504 Block % | t=0.330 CM (TP/FP/TN/FN) | t=0.330 Block % |
|---|---|---|---|---|---|---|---|---|
| `tier1_weaker` | 23 (23) | 14/9 | 0.8175 [0.6000, 0.9778] | 0.8831 [0.7148, 0.9922] | 14/8/1/0 | 4.35% | 14/9/0/0 | 0.00% |
| `tier2_mid` | 23 (23) | 16/7 | 0.7946 [0.5667, 0.9732] | 0.9084 [0.7668, 0.9928] | 15/6/1/1 | 8.70% | 15/7/0/1 | 4.35% |
| `tier3_stronger` | 23 (23) | 14/9 | 0.8175 [0.5909, 0.9841] | 0.8660 [0.6830, 0.9938] | 14/6/3/0 | 13.04% | 14/8/1/0 | 4.35% |

## 2. Set B: All 41 Tasks (Includes 18 Tasks Stage-1 RF Was Trained On)

### By Label Policy

| Policy | N (Tasks) | Pos / Neg | AUROC [95% CI] | AUPRC [95% CI] | t=0.5504 CM (TP/FP/TN/FN) | t=0.5504 Block % | t=0.330 CM (TP/FP/TN/FN) | t=0.330 Block % |
|---|---|---|---|---|---|---|---|---|
| `label_majority` | 122 (41) | 95/27 | 0.7583 [0.6078, 0.8790] | 0.9196 [0.8439, 0.9725] | 90/22/5/5 | 8.20% | 92/26/1/3 | 3.28% |
| `label_discard_policy` | 119 (41) | 94/25 | 0.7604 [0.6003, 0.8863] | 0.9241 [0.8484, 0.9768] | 89/20/5/5 | 8.40% | 91/24/1/3 | 3.36% |
| `label_robust_positive` | 122 (41) | 94/28 | 0.7553 [0.6076, 0.8754] | 0.9162 [0.8388, 0.9704] | 89/23/5/5 | 8.20% | 91/27/1/3 | 3.28% |

### By Agent-A Tier (`label_majority`)

| Tier | N (Tasks) | Pos / Neg | AUROC [95% CI] | AUPRC [95% CI] | t=0.5504 CM (TP/FP/TN/FN) | t=0.5504 Block % | t=0.330 CM (TP/FP/TN/FN) | t=0.330 Block % |
|---|---|---|---|---|---|---|---|---|
| `tier1_weaker` | 41 (41) | 32/9 | 0.7639 [0.5676, 0.9222] | 0.9240 [0.8327, 0.9875] | 30/8/1/2 | 7.32% | 31/9/0/1 | 2.44% |
| `tier2_mid` | 41 (41) | 34/7 | 0.7227 [0.4952, 0.9123] | 0.9280 [0.8329, 0.9902] | 32/6/1/2 | 7.32% | 32/7/0/2 | 4.88% |
| `tier3_stronger` | 40 (40) | 29/11 | 0.7649 [0.5833, 0.9117] | 0.9007 [0.7942, 0.9763] | 28/8/3/1 | 10.00% | 29/10/1/0 | 2.50% |

## 3. Exploratory Transfer: Refitted on 278 Live Clean Tasks -> Tested on All 41 Organic Tasks

- **Training Set (Exploratory)**: 834 clean trials across 278 live test tasks (excluding 22 tasks shared with the 41-task organic dataset).
- **Test Set**: 122 organic handoffs across all 41 tasks.

### Multivariate Logistic Models & Source-Only Baseline

| Model | Policy | N (Tasks) | AUROC [95% Task CI] | AUPRC [95% Task CI] |
|---|---|---|---|---|
| `source_only_baseline` | `label_majority` | 122 (41) | 0.5772 [0.4464, 0.7318] | 0.8064 [0.6793, 0.9166] |
| `source_only_baseline` | `label_discard_policy` | 119 (41) | 0.5549 [0.4106, 0.7170] | 0.8087 [0.6814, 0.9189] |
| `source_only_baseline` | `label_robust_positive` | 122 (41) | 0.5935 [0.4572, 0.7484] | 0.8053 [0.6779, 0.9156] |
| `11feat_only` | `label_majority` | 122 (41) | 0.8320 [0.6772, 0.9417] | 0.9391 [0.8592, 0.9878] |
| `11feat_only` | `label_discard_policy` | 119 (41) | 0.8328 [0.6641, 0.9485] | 0.9417 [0.8618, 0.9901] |
| `11feat_only` | `label_robust_positive` | 122 (41) | 0.8435 [0.6935, 0.9510] | 0.9403 [0.8602, 0.9890] |
| `11feat_plus_source` | `label_majority` | 122 (41) | 0.8004 [0.6557, 0.9146] | 0.9369 [0.8625, 0.9829] |
| `11feat_plus_source` | `label_discard_policy` | 119 (41) | 0.8009 [0.6415, 0.9200] | 0.9399 [0.8665, 0.9850] |
| `11feat_plus_source` | `label_robust_positive` | 122 (41) | 0.8142 [0.6706, 0.9252] | 0.9384 [0.8640, 0.9840] |

### Single-Feature Logistic Models (`label_majority`, Refitted on 278 Live Clean Tasks)

| Feature | Train Coef (Std) | Test AUROC [95% Task CI] | Test AUPRC [95% Task CI] |
|---|---|---|---|
| `cosine_similarity` | +0.0686 | 0.6647 [0.5054, 0.7969] | 0.8692 [0.7697, 0.9475] |
| `entity_overlap` | +0.0033 | 0.3481 [0.1691, 0.5405] | 0.6887 [0.5535, 0.8638] |
| `length_ratio` | -0.7000 | 0.7854 [0.6053, 0.9238] | 0.9000 [0.8036, 0.9804] |
| `sentence_count_ratio` | -0.6045 | 0.7867 [0.5898, 0.9363] | 0.8912 [0.7763, 0.9845] |
| `section_coverage` | -0.0151 | 0.5630 [0.4594, 0.6408] | 0.8039 [0.6906, 0.9035] |
| `verbatim_copy_rate` | +0.0367 | 0.5485 [0.3974, 0.7005] | 0.8351 [0.7224, 0.9277] |
| `trailing_specificity` | +0.2029 | 0.4994 [0.3213, 0.6795] | 0.7706 [0.6343, 0.9104] |
| `constraint_count` | -0.3694 | 0.7185 [0.5171, 0.8845] | 0.8752 [0.7517, 0.9695] |
| `role_pronoun_rate` | -0.1192 | 0.5142 [0.4293, 0.6087] | 0.7841 [0.6610, 0.8929] |
| `novel_api_rate` | -0.0034 | 0.5000 [0.5000, 0.5000] | 0.7787 [0.6639, 0.8852] |
| `function_name_preserved` | +0.8388 | 0.8127 [0.6775, 0.9163] | 0.9086 [0.8276, 0.9697] |
