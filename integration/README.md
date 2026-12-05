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

## Not done

- Offline LLM-judge baseline and the entry-point live ablation. Both need `generativelanguage.googleapis.com`, which the environment that produced this branch could not reach. Commands are below.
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
```
