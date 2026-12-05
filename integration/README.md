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
11. **Natural labels on dev tasks (Task 3, collection in progress).** With Agent A told the function name, the first 97 dev tasks (95 kept; 2 dropped because the raw problem fails) produced 380 handoffs and 0 handoff-caused failures (95% upper bound 0.8%; `natural_gate_dataset_summary.csv`). Those 97 contain no MBPP tasks, so collection continues on the other 151 (91 MBPP) with the sources interleaved, and the natural-only and combined gates (`integration/train_natural_gate.py`) are trained once it ends.

## Not done

- Task 3: finish collecting the remaining dev tasks, then train and evaluate the natural-label gates.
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
python integration/train_natural_gate.py              # Task 3 gates (no API)
python integration/judge_natural.py --score live_clean     # Task 4; also --score live_corrupted, --score natural
python integration/judge_natural.py --analyze              # Task 4 detection and cascade replay (no API)
```
