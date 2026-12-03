"""Evaluate Workstream A organic dataset (Avaneesh N, commit 29b0ad7) using Workstream C Stage-1 PRM
and exploratory transfer models fitted on disjoint Workstream C clean handoffs.

Outputs:
- workstream_c/results/workstream_a_organic_scores.csv (row-level scored organic handoffs)
- workstream_c/results/workstream_a_organic_metrics.json (structured evaluation metrics)
- workstream_c/results/workstream_a_organic_report.md (numeric report)
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("TEMP", "C:/tmp"), "matplotlib")

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tasks.all_tasks import ALL_TASKS

FEATURE_COLS_11 = [
    "cosine_similarity",
    "entity_overlap",
    "length_ratio",
    "sentence_count_ratio",
    "section_coverage",
    "verbatim_copy_rate",
    "trailing_specificity",
    "constraint_count",
    "role_pronoun_rate",
    "novel_api_rate",
    "function_name_preserved",
]

ORGANIC_RAW_CSV = REPO_ROOT / "workstream_a_inputs" / "results" / "tables" / "organic_dataset_raw.csv"
FEATURES_V2_CSV = REPO_ROOT / "features_v2.csv"
FROZEN_THRESH_JSON = REPO_ROOT / "results" / "frozen_threshold.json"
LIVE_MAIN_CSV = REPO_ROOT / "workstream_c" / "results" / "live_results_main.csv"

OUT_SCORES_CSV = REPO_ROOT / "workstream_c" / "results" / "workstream_a_organic_scores.csv"
OUT_METRICS_JSON = REPO_ROOT / "workstream_c" / "results" / "workstream_a_organic_metrics.json"
OUT_REPORT_MD = REPO_ROOT / "workstream_c" / "results" / "workstream_a_organic_report.md"

THRESH_ALT = 0.330
N_BOOT = 10000
BOOT_SEED = 42


def fast_auc_ap(y: np.ndarray, s: np.ndarray) -> Tuple[float, float]:
    """Exact rank/step-PR match to sklearn roc_auc_score and average_precision_score."""
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    distinct_idx = np.where(np.diff(s_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = 1 + threshold_idxs - tps
    n_pos = int(tps[-1])
    n_neg = int(fps[-1])
    recall = tps / n_pos
    precision = tps / (tps + fps)
    recall_prev = np.r_[0.0, recall[:-1]]
    ap = float(np.sum((recall - recall_prev) * precision))
    # Exact trapezoidal AUROC from tie-collapsed ROC points
    tps_full = np.r_[0, tps]
    fps_full = np.r_[0, fps]
    auc = float(np.sum(np.diff(fps_full) * (tps_full[1:] + tps_full[:-1]) * 0.5) / (n_pos * n_neg))
    return auc, ap


def task_bootstrap_metrics(
    df_sub: pd.DataFrame,
    y_col: str,
    score_col: str,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Dict[str, object]:
    """Computes AUROC and AUPRC with 95% task-level bootstrap CIs."""
    y_all = df_sub[y_col].astype(int).values
    s_all = df_sub[score_col].astype(float).values
    n_rows = len(df_sub)
    n_tasks = int(df_sub["task_id"].nunique())
    n_pos = int(np.sum(y_all == 1))
    n_neg = int(np.sum(y_all == 0))

    if n_pos == 0 or n_neg == 0:
        return {
            "n_rows": n_rows,
            "n_tasks": n_tasks,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auroc": None,
            "auroc_ci": [None, None],
            "auprc": None,
            "auprc_ci": [None, None],
        }

    pt_auroc = float(roc_auc_score(y_all, s_all))
    pt_auprc = float(average_precision_score(y_all, s_all))

    tasks = df_sub["task_id"].unique()
    task_groups = df_sub.groupby("task_id").indices
    idx_list = [task_groups[t] for t in tasks]

    rng = np.random.RandomState(seed)
    boot_auroc = []
    boot_auprc = []
    sample_mat = rng.choice(len(tasks), size=(n_boot, len(tasks)), replace=True)
    concat = np.concatenate
    for row in sample_mat:
        rows_idx = concat([idx_list[i] for i in row])
        by = y_all[rows_idx]
        s1 = int(by.sum())
        if s1 == 0 or s1 == len(by):
            continue
        b_auc, b_ap = fast_auc_ap(by, s_all[rows_idx])
        boot_auroc.append(b_auc)
        boot_auprc.append(b_ap)

    auroc_ci = [float(np.percentile(boot_auroc, 2.5)), float(np.percentile(boot_auroc, 97.5))] if boot_auroc else [None, None]
    auprc_ci = [float(np.percentile(boot_auprc, 2.5)), float(np.percentile(boot_auprc, 97.5))] if boot_auprc else [None, None]

    return {
        "n_rows": n_rows,
        "n_tasks": n_tasks,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": round(pt_auroc, 4),
        "auroc_ci": [round(auroc_ci[0], 4), round(auroc_ci[1], 4)] if auroc_ci[0] is not None else [None, None],
        "auprc": round(pt_auprc, 4),
        "auprc_ci": [round(auprc_ci[0], 4), round(auprc_ci[1], 4)] if auprc_ci[0] is not None else [None, None],
    }


def threshold_confusion(df_sub: pd.DataFrame, y_col: str, score_col: str, threshold: float) -> Dict[str, object]:
    """Computes TP, FP, TN, FN, precision, recall, block_rate, false_block_rate at score >= threshold."""
    y = df_sub[y_col].astype(int).values
    s = df_sub[score_col].astype(float).values
    pred = (s >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    n = len(y)
    blocked = tn + fn
    pos_total = tp + fn
    neg_total = tn + fp
    return {
        "threshold": round(float(threshold), 6),
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "blocked": blocked,
        "block_rate": round(blocked / n, 4) if n else 0.0,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "recall": round(tp / pos_total, 4) if pos_total else 0.0,
        "specificity": round(tn / neg_total, 4) if neg_total else 0.0,
        "false_block_all": round(blocked / n, 4) if n else 0.0,
        "false_block_pos": round(fn / pos_total, 4) if pos_total else 0.0,
    }


def apply_policy(df_in: pd.DataFrame, policy: str) -> pd.DataFrame:
    """Filters and converts the target column for the specified label policy."""
    sub = df_in.copy()
    if policy == "label_discard_policy":
        sub = sub[sub[policy].astype(str) != "discard"].copy()
    sub["_y"] = sub[policy].astype(int)
    return sub


def eval_stage1_subset(df_sub: pd.DataFrame, frozen_thresh: float) -> Dict[str, object]:
    """Evaluates Stage-1 PRM scores across policies and tiers on a given subset."""
    res: Dict[str, object] = {"policies": {}, "tiers_majority": {}}

    for policy in ["label_majority", "label_discard_policy", "label_robust_positive"]:
        p_df = apply_policy(df_sub, policy)
        m = task_bootstrap_metrics(p_df, "_y", "stage1_score")
        m["at_frozen"] = threshold_confusion(p_df, "_y", "stage1_score", frozen_thresh)
        m["at_0330"] = threshold_confusion(p_df, "_y", "stage1_score", THRESH_ALT)
        res["policies"][policy] = m

    for tier in ["tier1_weaker", "tier2_mid", "tier3_stronger"]:
        t_df = apply_policy(df_sub[df_sub["tier_name"] == tier], "label_majority")
        m = task_bootstrap_metrics(t_df, "_y", "stage1_score")
        m["at_frozen"] = threshold_confusion(t_df, "_y", "stage1_score", frozen_thresh)
        m["at_0330"] = threshold_confusion(t_df, "_y", "stage1_score", THRESH_ALT)
        res["tiers_majority"][tier] = m

    return res


def main():
    frozen = json.loads(FROZEN_THRESH_JSON.read_text(encoding="utf-8"))
    frozen_thresh = float(frozen["threshold_raw"])

    df_org = pd.read_csv(ORGANIC_RAW_CSV)
    fv2_tasks = set(pd.read_csv(FEATURES_V2_CSV)["task_id"].unique())
    task_map = {t["id"]: t for t in ALL_TASKS}

    if OUT_SCORES_CSV.exists() and len(pd.read_csv(OUT_SCORES_CSV)) == len(df_org):
        print("Reusing scored CSV:", OUT_SCORES_CSV, flush=True)
        df_scored = pd.read_csv(OUT_SCORES_CSV)
    else:
        from workstream_c.harness.feature_pipeline import Stage1Classifier
        classifier = Stage1Classifier()
        scored_rows = []
        for _, r in df_org.iterrows():
            tid = r["task_id"]
            t = task_map[tid]
            handoff = str(r["handoff_text"])
            prob = t["problem"]
            ep = str(r["entry_point"])

            s_res = classifier.score(handoff, prob, entry_point=ep, threshold=frozen_thresh)
            row_out = {
                "task_id": tid,
                "source": r["source"],
                "entry_point": ep,
                "tier_name": r["tier_name"],
                "agent_a_model": r["agent_a_model"],
                "agent_a_temp": r["agent_a_temp"],
                "in_features_v2": bool(tid in fv2_tasks),
                "label_majority": int(r["label_majority"]),
                "label_discard_policy": str(r["label_discard_policy"]),
                "label_robust_positive": int(r["label_robust_positive"]),
                "stage1_score": round(float(s_res["score"]), 6),
                "decision_frozen": "BLOCK" if s_res["score"] < frozen_thresh else "PASS",
                "decision_0330": "BLOCK" if s_res["score"] < THRESH_ALT else "PASS",
            }
            for col in FEATURE_COLS_11:
                row_out[col] = float(s_res["features"][col])
            scored_rows.append(row_out)

        df_scored = pd.DataFrame(scored_rows)
        df_scored.to_csv(OUT_SCORES_CSV, index=False)

    df_clean23 = df_scored[~df_scored["in_features_v2"]].copy()
    df_all41 = df_scored.copy()

    print("Computing Set A metrics...", flush=True)
    set_a_res = eval_stage1_subset(df_clean23, frozen_thresh)
    print("Computing Set B metrics...", flush=True)
    set_b_res = eval_stage1_subset(df_all41, frozen_thresh)
    print("Computing exploratory transfer models...", flush=True)

    # -------------------------------------------------------------------------
    # Exploratory Transfer Models:
    # Refit on Workstream C clean handoffs excluding 22 tasks shared with organic set
    # Test on all 41 organic tasks (122 rows)
    # -------------------------------------------------------------------------
    df_main = pd.read_csv(LIVE_MAIN_CSV)
    clean_ungated = df_main[(df_main["handoff_type"] == "clean") & (df_main["arm"] == "ungated")].set_index(["task_id", "seed"])
    clean_s1 = df_main[(df_main["handoff_type"] == "clean") & (df_main["arm"] == "stage1_only")].copy()
    clean_s1["ungated_outcome"] = clean_s1.apply(lambda r: clean_ungated.loc[(r["task_id"], r["seed"]), "outcome"], axis=1)

    feat_dicts = [json.loads(f) if isinstance(f, str) else f for f in clean_s1["features"]]
    df_feats_live = pd.DataFrame(feat_dicts, index=clean_s1.index)
    for col in FEATURE_COLS_11:
        clean_s1[col] = df_feats_live[col]

    org_task_set = set(df_scored["task_id"].unique())
    live_task_set = set(clean_s1["task_id"].unique())
    shared_tasks = sorted(org_task_set & live_task_set)

    train_df = clean_s1[~clean_s1["task_id"].isin(org_task_set)].copy().reset_index(drop=True)
    y_train = train_df["ungated_outcome"].astype(int).values

    # Align source dummies across train (278 tasks) and test (41 tasks)
    all_sources = sorted(set(train_df["source"].unique()) | set(df_all41["source"].unique()))
    src_cols = [f"src_{s}" for s in all_sources[1:]]

    def make_source_dummies(df_x: pd.DataFrame) -> pd.DataFrame:
        d = pd.get_dummies(df_x["source"], prefix="src")
        return d.reindex(columns=src_cols, fill_value=0).astype(float)

    X_train_src = make_source_dummies(train_df)
    X_test_src = make_source_dummies(df_all41)

    scaler = StandardScaler()
    X_train_num = pd.DataFrame(scaler.fit_transform(train_df[FEATURE_COLS_11]), columns=FEATURE_COLS_11)
    X_test_num = pd.DataFrame(scaler.transform(df_all41[FEATURE_COLS_11]), columns=FEATURE_COLS_11)

    # 1. Source-only baseline
    clf_src = LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42)
    clf_src.fit(X_train_src, y_train)
    df_all41["pred_source_only"] = clf_src.predict_proba(X_test_src)[:, 1]

    # 2. 11-feature + source logistic regression
    X_train_full = pd.concat([X_train_num, X_train_src.reset_index(drop=True)], axis=1)
    X_test_full = pd.concat([X_test_num, X_test_src.reset_index(drop=True)], axis=1)
    clf_full = LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42)
    clf_full.fit(X_train_full, y_train)
    df_all41["pred_11feat_plus_source"] = clf_full.predict_proba(X_test_full)[:, 1]

    # 3. 11-feature (no source) logistic regression
    clf_11 = LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42)
    clf_11.fit(X_train_num, y_train)
    df_all41["pred_11feat_only"] = clf_11.predict_proba(X_test_num)[:, 1]

    # 4. Single-feature logistic models refitted on the 278 tasks
    single_feat_res = {}
    for col in FEATURE_COLS_11:
        clf_1f = LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=42)
        clf_1f.fit(X_train_num[[col]], y_train)
        pred_col = f"pred_sf_{col}"
        df_all41[pred_col] = clf_1f.predict_proba(X_test_num[[col]])[:, 1]
        sub_maj = apply_policy(df_all41, "label_majority")
        m_sf = task_bootstrap_metrics(sub_maj, "_y", pred_col)
        m_sf["coef"] = round(float(clf_1f.coef_[0][0]), 4)
        single_feat_res[col] = m_sf

    transfer_models_res = {}
    for m_name, p_col in [
        ("source_only_baseline", "pred_source_only"),
        ("11feat_only", "pred_11feat_only"),
        ("11feat_plus_source", "pred_11feat_plus_source"),
    ]:
        transfer_models_res[m_name] = {}
        for policy in ["label_majority", "label_discard_policy", "label_robust_positive"]:
            p_df = apply_policy(df_all41, policy)
            transfer_models_res[m_name][policy] = task_bootstrap_metrics(p_df, "_y", p_col)

    out_payload = {
        "frozen_threshold_raw": frozen_thresh,
        "alt_threshold": THRESH_ALT,
        "organic_total_rows": len(df_scored),
        "organic_total_tasks": int(df_scored["task_id"].nunique()),
        "set_a_23_tasks_unseen_in_features_v2": {
            "n_rows": len(df_clean23),
            "n_tasks": int(df_clean23["task_id"].nunique()),
            "results": set_a_res,
        },
        "set_b_all_41_tasks_includes_18_train_tasks": {
            "n_rows": len(df_all41),
            "n_tasks": int(df_all41["task_id"].nunique()),
            "n_overlap_features_v2": len(org_task_set & fv2_tasks),
            "results": set_b_res,
        },
        "exploratory_transfer_fitted_on_278_live_clean_tested_on_41_organic": {
            "train_rows": len(train_df),
            "train_tasks": int(train_df["task_id"].nunique()),
            "excluded_shared_tasks_count": len(shared_tasks),
            "test_rows": len(df_all41),
            "test_tasks": int(df_all41["task_id"].nunique()),
            "multivariate_models": transfer_models_res,
            "single_feature_models_label_majority": single_feat_res,
        },
    }

    OUT_METRICS_JSON.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    # Write concise markdown report
    lines: List[str] = [
        "# Workstream A Organic Dataset Scoring Report (Workstream C Stage-1 Pipeline)",
        "",
        f"- **Input**: `workstream_a_inputs/results/tables/organic_dataset_raw.csv` ({len(df_scored)} handoffs, {df_scored['task_id'].nunique()} tasks)",
        f"- **Thresholds Evaluated**: Frozen raw threshold `{frozen_thresh:.6f}` (`results/frozen_threshold.json`) and `{THRESH_ALT:.3f}`",
        "",
        "## 1. Set A: Held-Out 23 Tasks (Not in `features_v2.csv`, Clean Result)",
        "",
        "### By Label Policy",
        "",
        "| Policy | N (Tasks) | Pos / Neg | AUROC [95% CI] | AUPRC [95% CI] | t=0.5504 CM (TP/FP/TN/FN) | t=0.5504 Block % | t=0.330 CM (TP/FP/TN/FN) | t=0.330 Block % |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for pol, d in set_a_res["policies"].items():
        cf, c3 = d["at_frozen"], d["at_0330"]
        lines.append(
            f"| `{pol}` | {d['n_rows']} ({d['n_tasks']}) | {d['n_pos']}/{d['n_neg']} | "
            f"{d['auroc']:.4f} [{d['auroc_ci'][0]:.4f}, {d['auroc_ci'][1]:.4f}] | "
            f"{d['auprc']:.4f} [{d['auprc_ci'][0]:.4f}, {d['auprc_ci'][1]:.4f}] | "
            f"{cf['tp']}/{cf['fp']}/{cf['tn']}/{cf['fn']} | {cf['block_rate']*100:.2f}% | "
            f"{c3['tp']}/{c3['fp']}/{c3['tn']}/{c3['fn']} | {c3['block_rate']*100:.2f}% |"
        )

    lines.extend([
        "",
        "### By Agent-A Tier (`label_majority`)",
        "",
        "| Tier | N (Tasks) | Pos / Neg | AUROC [95% CI] | AUPRC [95% CI] | t=0.5504 CM (TP/FP/TN/FN) | t=0.5504 Block % | t=0.330 CM (TP/FP/TN/FN) | t=0.330 Block % |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for tier, d in set_a_res["tiers_majority"].items():
        cf, c3 = d["at_frozen"], d["at_0330"]
        lines.append(
            f"| `{tier}` | {d['n_rows']} ({d['n_tasks']}) | {d['n_pos']}/{d['n_neg']} | "
            f"{d['auroc']:.4f} [{d['auroc_ci'][0]:.4f}, {d['auroc_ci'][1]:.4f}] | "
            f"{d['auprc']:.4f} [{d['auprc_ci'][0]:.4f}, {d['auprc_ci'][1]:.4f}] | "
            f"{cf['tp']}/{cf['fp']}/{cf['tn']}/{cf['fn']} | {cf['block_rate']*100:.2f}% | "
            f"{c3['tp']}/{c3['fp']}/{c3['tn']}/{c3['fn']} | {c3['block_rate']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 2. Set B: All 41 Tasks (Includes 18 Tasks Stage-1 RF Was Trained On)",
        "",
        "### By Label Policy",
        "",
        "| Policy | N (Tasks) | Pos / Neg | AUROC [95% CI] | AUPRC [95% CI] | t=0.5504 CM (TP/FP/TN/FN) | t=0.5504 Block % | t=0.330 CM (TP/FP/TN/FN) | t=0.330 Block % |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for pol, d in set_b_res["policies"].items():
        cf, c3 = d["at_frozen"], d["at_0330"]
        lines.append(
            f"| `{pol}` | {d['n_rows']} ({d['n_tasks']}) | {d['n_pos']}/{d['n_neg']} | "
            f"{d['auroc']:.4f} [{d['auroc_ci'][0]:.4f}, {d['auroc_ci'][1]:.4f}] | "
            f"{d['auprc']:.4f} [{d['auprc_ci'][0]:.4f}, {d['auprc_ci'][1]:.4f}] | "
            f"{cf['tp']}/{cf['fp']}/{cf['tn']}/{cf['fn']} | {cf['block_rate']*100:.2f}% | "
            f"{c3['tp']}/{c3['fp']}/{c3['tn']}/{c3['fn']} | {c3['block_rate']*100:.2f}% |"
        )

    lines.extend([
        "",
        "### By Agent-A Tier (`label_majority`)",
        "",
        "| Tier | N (Tasks) | Pos / Neg | AUROC [95% CI] | AUPRC [95% CI] | t=0.5504 CM (TP/FP/TN/FN) | t=0.5504 Block % | t=0.330 CM (TP/FP/TN/FN) | t=0.330 Block % |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for tier, d in set_b_res["tiers_majority"].items():
        cf, c3 = d["at_frozen"], d["at_0330"]
        lines.append(
            f"| `{tier}` | {d['n_rows']} ({d['n_tasks']}) | {d['n_pos']}/{d['n_neg']} | "
            f"{d['auroc']:.4f} [{d['auroc_ci'][0]:.4f}, {d['auroc_ci'][1]:.4f}] | "
            f"{d['auprc']:.4f} [{d['auprc_ci'][0]:.4f}, {d['auprc_ci'][1]:.4f}] | "
            f"{cf['tp']}/{cf['fp']}/{cf['tn']}/{cf['fn']} | {cf['block_rate']*100:.2f}% | "
            f"{c3['tp']}/{c3['fp']}/{c3['tn']}/{c3['fn']} | {c3['block_rate']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 3. Exploratory Transfer: Refitted on 278 Live Clean Tasks -> Tested on All 41 Organic Tasks",
        "",
        f"- **Training Set (Exploratory)**: {len(train_df)} clean trials across {train_df['task_id'].nunique()} live test tasks (excluding {len(shared_tasks)} tasks shared with the 41-task organic dataset).",
        f"- **Test Set**: {len(df_all41)} organic handoffs across all 41 tasks.",
        "",
        "### Multivariate Logistic Models & Source-Only Baseline",
        "",
        "| Model | Policy | N (Tasks) | AUROC [95% Task CI] | AUPRC [95% Task CI] |",
        "|---|---|---|---|---|",
    ])
    for m_name in ["source_only_baseline", "11feat_only", "11feat_plus_source"]:
        for pol in ["label_majority", "label_discard_policy", "label_robust_positive"]:
            d = transfer_models_res[m_name][pol]
            lines.append(
                f"| `{m_name}` | `{pol}` | {d['n_rows']} ({d['n_tasks']}) | "
                f"{d['auroc']:.4f} [{d['auroc_ci'][0]:.4f}, {d['auroc_ci'][1]:.4f}] | "
                f"{d['auprc']:.4f} [{d['auprc_ci'][0]:.4f}, {d['auprc_ci'][1]:.4f}] |"
            )

    lines.extend([
        "",
        "### Single-Feature Logistic Models (`label_majority`, Refitted on 278 Live Clean Tasks)",
        "",
        "| Feature | Train Coef (Std) | Test AUROC [95% Task CI] | Test AUPRC [95% Task CI] |",
        "|---|---|---|---|",
    ])
    for feat in FEATURE_COLS_11:
        d = single_feat_res[feat]
        lines.append(
            f"| `{feat}` | {d['coef']:+.4f} | "
            f"{d['auroc']:.4f} [{d['auroc_ci'][0]:.4f}, {d['auroc_ci'][1]:.4f}] | "
            f"{d['auprc']:.4f} [{d['auprc_ci'][0]:.4f}, {d['auprc_ci'][1]:.4f}] |"
        )

    OUT_REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {OUT_SCORES_CSV}")
    print(f"Saved: {OUT_METRICS_JSON}")
    print(f"Saved: {OUT_REPORT_MD}")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
