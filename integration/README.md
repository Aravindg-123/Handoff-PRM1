# Integration branch (Dec 2026)

This branch is `workstream-c-live-eval` (Workstreams B and C) plus Workstream A, the fixes and the new analyses below. One branch now reproduces everything.

## What changed

| Change | Files |
|---|---|
| Workstream A merged from `two-stage-prm` (organic collector, labels, reports, data) | `workstream_a/` |
| C4 scoring now reads organic data from the repo, not the git-ignored `workstream_a_inputs/` | `workstream_c/evaluate_workstream_a_organic.py` |
| Unsourced "0.884 ± 0.021" in RESULTS_SUMMARY replaced by B's 0.918 [0.883, 0.948] | `workstream_c/RESULTS_SUMMARY.md` |
| Train/serve feature skew found and fixed (see below) | `integration/recompute_dev_features.py`, `features_v3.csv` |
| Offline, organic and live (replay) results with consistent features | `integration/rerun_with_consistent_features.py`, `integration/results/` |
| Robust-positive dataset (A3) and B7 likelihood-ratio tests | `integration/build_robust_positive.py`, `integration/analyze_robust_positive.py`, `dataset_v2_robust_positive_483src.csv` |
| `--agent-a-gets-entry-point` flag for the entry-point ablation (not run: needs the Gemini API) | `workstream_c/run_live.py` |
| Checked references and related-work draft | `integration/references_checked.bib`, `integration/related_work_draft.md` |

## Findings

1. **Train/serve skew.** `features_v2.csv` (the training data of the live gate) was built by `step7_full_feature_extraction.py`. The live harness and both organic evaluations use `feature_extraction.py`. Six of the 11 features are defined differently in the two extractors: entity_overlap, section_coverage, novel_api_rate, constraint_count, trailing_specificity and sentence_count_ratio. For example, the dev mean of entity_overlap is 0.08 under step7 and 0.48 under the live extractor. `features_v3.csv` recomputes the dev set with the live extractor.
2. **The skew changes little.** With consistent features:
   - Offline AUROC: 0.917 → 0.924.
   - Live Stage-1 gain (replay): +4.1 → +5.1 pp [+3.6, +6.6].
   - Gate 1 AUROC on live clean handoffs: 0.559 → 0.567.
   - Organic held-out AUROC: 0.81 → 0.78.
   The conclusions stand.
3. **Avaneesh's 0.545 is invalid.** It came from the old `prm_final.joblib` (XGBoost, 14 features) applied to features from a different extractor, with the NLI columns imputed. Every score falls below 0.33, so the gate blocked all 122 handoffs. This happens even when clean-row training means are imputed.
4. **Organic (0.78–0.81) vs live (0.55–0.57).** The source mix explains most of the gap. The organic set is 79% HumanEval; the live set is 70% MBPP.
   - AUROC on live clean handoffs: HumanEval 0.64, MBPP 0.46.
   - AUROC on organic handoffs: HumanEval 0.78, MBPP 0.60.
   - On live clean handoffs, excluding failures caused by a function-name mismatch drops AUROC to 0.505. The gate detects natural failures only through the function-name signal.
5. **Agent-A tiers.** The settings changed during collection. Tier 1 ran at T=0.90 (20 rows) and T=0.95 (21 rows). Tier 3 ran with gemini-3.5-flash at T=0.7 (6 rows) and flash-lite at T=0.2 (34 rows). Both the attached notes and the committed report are partly wrong.
6. **Manifests.** Use Workstream C's. The Week-0 partition in `workstream_a/manifests_week0_superseded/` overlaps the 248 dev tasks: 42 of its "live test" tasks and 18 of its organic tasks are dev tasks.
7. **Robust-positive labels.** These keep corrupted handoffs that still pass: 2,334 rows, 235 failures. AUROC (10 features, no cosine) is 0.807 [0.769, 0.842], against 0.925 under discard. Among corrupted rows alone, the features predict which corruptions break the task with AUROC 0.796 [0.757, 0.832]. So the gate carries some sufficiency signal, not only corruption status.
8. **B7.** With corruption-type fixed effects, length ratio alone adds nothing (task-clustered p = 0.50). Given the other 9 features it becomes significant (p = 0.018), a collinearity effect with sentence_count_ratio and constraint_count. The paper should say that length ratio carries no signal beyond corruption type.
9. **B1 and B2.** On the 483 synthetic dev rows, the gemini-3.5-flash-lite judge scores AUROC 0.894 (generic prompt), 0.815 (targeted) and 0.934 [0.910, 0.955] (with the raw problem), against the PRM's 0.918 [0.883, 0.948]; the CIs overlap (`results/b06_llm_judge_summary.csv`). Telling Agent A the function name (100 tasks, seed 42) removes every wrong-name failure on clean handoffs and raises clean ungated Pass@1 from 77% to 85% (+8 pp [+1, +15], McNemar p = 0.057); the gate's Gate 1 AUROC falls to 0.53 (`integration/results/entrypoint_ablation_s42.csv`). These 100 tasks are 84% HumanEval, so the effect on MBPP is probably larger.
10. **Natural failures: neither the PRM nor the judge detects content errors.** Of the 374 clean live failures, 233 (62%) also fail when Agent B gets the raw problem, 105 (28%) are a wrong function name and only 36 (10%) are content errors in the handoff (`gate1_failure_causes.csv`). On those 36, the PRM scores AUROC 0.499 [0.383, 0.610] and the best offline judge (b06 `with_problem` prompt, unchanged) 0.528 [0.487, 0.581] (`judge_natural_detection.csv`). The judge's 0.934 on synthetic corruptions does not transfer to natural failures. The judge cutoff was fixed on dev only: the highest cutoff with at most 5% clean false blocks, which is 100, because the judge gives 98% of clean dev handoffs a perfect score; it blocks 1.6% of clean and 87% of corrupted dev rows. In the cascade replay on clean live handoffs (blocked → raw problem), Pass@1 is 58.4% ungated, 59.2% with Stage 1, 58.9% with the judge alone and 59.6% with Stage 1 then the judge (+1.1 pp [0.0, +2.2]); always-fallback reaches 71.1%. On corrupted live handoffs Stage 1 then judge recovers +10.6 pp [+7.6, +13.6] against +13.0 for always-fallback (`judge_natural_replay.csv`). The judge's median latency was 0.9 s per call here (3.4 s in B1, under heavier rate limiting), against 252 ms end-to-end for the PRM, and it does not pay for itself.
11. **Natural labels on dev tasks (Task 3): a partial, null result.** Agent A was told the function name and wrote 4 handoffs per dev task (T=0.7 seeds 42, 43; T=1.0 seeds 44, 45). Agent B coded each one and the raw problem once (T=0, seed 42). Collection was stopped by decision at 136 of 248 dev tasks: all 44 hand_hard and 33 hand_easy tasks, 41 of 80 HumanEval and 18 of 91 MBPP. The first 97 tasks ran in task-list order and the rest with the sources interleaved. Four tasks were dropped because the raw problem fails (task_061, task_064, mbpp_014, mbpp_057). The other 132 tasks gave 528 handoffs, of which **2 are bad**: the handoff fails and the raw problem passes. Both are MBPP content errors, mbpp_002 (T=0.7, seed 43: `NameError: name 'set2' is not defined`) and mbpp_067 (T=0.7, seed 42: an assertion failure). Neither is a wrong name. Exact (Clopper-Pearson) 95% CIs, per handoff (`natural_failure_rates.csv`; the dropped and bad items are in `natural_dropped_and_bad.csv`):

    | Source | Tasks kept | Handoffs | Bad | Rate [95% CI] |
    |---|---|---|---|---|
    | MBPP | 16 | 64 | 2 | 3.1% [0.4, 10.8] |
    | HumanEval | 41 | 164 | 0 | 0% [0, 2.2] |
    | hand_hard | 43 | 172 | 0 | 0% [0, 2.1] |
    | hand_easy | 32 | 128 | 0 | 0% [0, 2.8] |
    | All | 132 | 528 | 2 | 0.38% [0.05, 1.36] |

    The 4 handoffs of a task share a prompt, so the per-task rates are the conservative ones: 2 of 132 tasks have a bad handoff, 1.5% [0.2, 5.4]. MBPP's rate is close to the live content-error rate on MBPP (23/535, 4.3%; finding 10). Naming the function removes the wrong-name failures, and what is left is a small content-error rate that neither the PRM nor the judge detects. With 2 bad labels against the brief's threshold of 60, a natural-label gate cannot be trained or evaluated. Extrapolating the observed rates to the remaining 112 tasks predicts about 8–20 bad labels in total, so finishing would not change this. The gates were run anyway and every estimate is flagged weak (`natural_gate_offline.csv`, `natural_gate_heldout.csv`). OOF AUROC on the natural rows is 0.49 for natural-only and 0.46 for synthetic plus natural, with CIs spanning 0.11–0.84. On content errors in the 900 live clean handoffs, all three forests are at chance: 0.53 synthetic only, 0.54 natural only and 0.54 combined, against 0.50 for the deployed gate. The natural-only forest scores 0.66 on "any failure", but the source label alone scores 0.65, so it has mostly learned which source a task comes from.

## Not done

- Task 3: 112 dev tasks (73 MBPP, 39 HumanEval) were not collected, by decision. At the observed rates they would not yield enough bad labels to train a natural-label gate.
- Zenodo DOI. The repo owner must do this: connect GitHub to Zenodo and make a release.
- Second domain and LiveCodeBench tasks.

## Reproduce

```bash
python integration/recompute_dev_features.py          # features_v3.csv (add --recompute-cosine if MiniLM is cached)
python integration/rerun_with_consistent_features.py  # integration/results/*_v2_vs_v3.csv, summary.json
python integration/build_robust_positive.py           # dataset_v2_robust_positive_483src.csv
python integration/analyze_robust_positive.py         # integration/results/robust_positive_*.csv
# API runs (need GEMINI_API_KEY):
python b06_llm_judge.py --model gemini-3.5-flash-lite --prompt generic      # then targeted, with_problem, then --summarize
python workstream_c/run_live.py --agent-a-gets-entry-point --arm all --seeds 42 --limit 100 \
       --output workstream_c/results/live_results_entrypoint_s42.csv --cache cache/llm_cache_ep_s42.json
python integration/analyze_entrypoint_ablation.py     # B2 statistics (no API)
python integration/gate1_targets_and_name_check.py    # failure causes, Gate 1 by target, exact name check (no API)
python integration/collect_natural_dataset.py         # Task 3 collection, one thread per key; resumable
python integration/collect_natural_dataset.py --features   # natural_dataset.csv (no API)
python integration/natural_failure_rates.py         # Task 3 failure rates by source, exact CIs (no API)
python integration/train_natural_gate.py              # Task 3 gates (no API)
python integration/judge_natural.py --score live_clean     # Task 4; also --score live_corrupted, --score natural
python integration/judge_natural.py --analyze              # Task 4 detection and cascade replay (no API)
```
