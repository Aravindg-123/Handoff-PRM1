"""Analysis script for C5 Hidden-Problem Evaluation (100 tasks x 3 seeds x 3 conditions = 900 rows).

Keeps the earlier 10-task C5 pilot (workstream_c/results/c5_pilot_results.csv) strictly separate.
Computes:
1. Summary Pass@1, retries distribution, tokens, and latency per condition.
2. Task-level paired bootstrap CIs (10,000 resamples, seed 42) and paired permutation tests (100,000 draws).
3. Breakdown by source (humaneval, mbpp, hand_easy, hand_hard).
4. Blocked-handoff vs passing-handoff outcomes and discordance (regressions vs recoveries).
5. Triggering feature / hint frequency across retries.
6. Function-name mismatches among blocked handoffs across all 3 conditions.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
C5_CSV = REPO_ROOT / "workstream_c" / "results" / "live_results_hidden_problem.csv"
MANIFEST_PATH = REPO_ROOT / "workstream_c" / "manifests" / "manifest_hidden_problem_100.json"
OUT_REPORT_MD = REPO_ROOT / "workstream_c" / "results" / "c5_hidden_problem_report.md"


def paired_task_inference(p_df: pd.DataFrame, arm_a: str, arm_b: str, n_boot: int = 10000, n_perm: int = 100000, seed: int = 42):
    """Computes paired task-level Pass@1 difference (arm_a - arm_b), bootstrap 95% CI, and paired permutation p."""
    a = p_df[arm_a].values * 100.0
    b = p_df[arm_b].values * 100.0
    diff = a - b
    mean_diff = float(np.mean(diff))
    n_tasks = len(diff)

    rng_b = np.random.RandomState(seed)
    boot_idx = rng_b.choice(n_tasks, size=(n_boot, n_tasks), replace=True)
    boot_means = diff[boot_idx].mean(axis=1)
    ci_l, ci_h = np.percentile(boot_means, [2.5, 97.5])

    rng_p = np.random.RandomState(seed)
    signs = rng_p.choice([-1, 1], size=(n_perm, n_tasks))
    perm_stats = np.abs(np.mean(signs * diff, axis=1))
    p_val = float(np.mean(perm_stats >= np.abs(mean_diff)))
    return mean_diff, float(ci_l), float(ci_h), p_val


def main():
    df = pd.read_csv(C5_CSV)
    manifest_tasks = set(json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["tasks"])

    assert len(df) == 900, f"Expected 900 rows, got {len(df)}"
    assert set(df["task_id"].unique()) == manifest_tasks, "Task set mismatch with manifest_hidden_problem_100.json"
    assert df.duplicated(subset=["task_id", "seed", "condition"]).sum() == 0, "Duplicate (task_id, seed, condition) rows found"
    assert set(df["seed"].unique()) == {42, 43, 44}
    assert set(df["condition"].unique()) == {"no_gate", "blind_retry", "shap_hinted_retry"}

    conditions = ["no_gate", "blind_retry", "shap_hinted_retry"]
    piv = df.pivot(index=["task_id", "seed"], columns="condition", values="outcome")
    piv_task = df.groupby(["task_id", "condition"])["outcome"].mean().unstack("condition")

    lines: List[str] = [
        "# C5 Hidden-Problem Full Evaluation Report",
        "",
        f"- **Dataset**: `workstream_c/results/live_results_hidden_problem.csv` ({len(df)} rows: {df['task_id'].nunique()} tasks $\\times$ 3 seeds $\\times$ 3 conditions)",
        "- **Manifest**: `workstream_c/manifests/manifest_hidden_problem_100.json` (kept separate from the 10-task pilot in `c5_pilot_results.csv`)",
        "",
        "## 1. Overall Condition Metrics (N = 300 per condition)",
        "",
        "| Condition | Pass@1 (Passes / 300) | 95% Task CI | Mean Retries | Retry Dist {0, 1, 2} | Mean Prompt Tokens | Mean Completion Tokens | Mean Latency (ms) | Median Latency (ms) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    rng = np.random.RandomState(42)
    n_t = len(piv_task)
    boot_idx = rng.choice(n_t, size=(10000, n_t), replace=True)

    for cond in conditions:
        sub = df[df["condition"] == cond]
        passes = int(sub["outcome"].sum())
        p1 = float(sub["outcome"].mean() * 100)
        t_vals = piv_task[cond].values * 100.0
        b_means = t_vals[boot_idx].mean(axis=1)
        ci_l, ci_h = np.percentile(b_means, [2.5, 97.5])
        r_counts = sub["retries_used"].value_counts().to_dict()
        r_dist = f"0:{r_counts.get(0,0)}, 1:{r_counts.get(1,0)}, 2:{r_counts.get(2,0)}"
        lines.append(
            f"| `{cond}` | **{p1:.2f}%** ({passes}/300) | [{ci_l:.2f}%, {ci_h:.2f}%] | "
            f"{sub['retries_used'].mean():.3f} | {r_dist} | "
            f"{sub['tokens_prompt'].mean():.1f} | {sub['tokens_completion'].mean():.1f} | "
            f"{sub['latency_ms'].mean():.1f} | {sub['latency_ms'].median():.1f} |"
        )

    lines.extend([
        "",
        "## 2. Task-Level Paired Comparisons (N = 100 Tasks)",
        "",
        "| Comparison | $\\Delta$ Pass@1 (pp) | 95% Task Bootstrap CI | Paired Permutation $p$ | Trial Losses ($b$) | Trial Gains ($c$) | Net ($c - b$) |",
        "|---|---|---|---|---|---|---|",
    ])
    for a, b_arm in [("blind_retry", "no_gate"), ("shap_hinted_retry", "no_gate"), ("shap_hinted_retry", "blind_retry")]:
        d, cl, ch, pv = paired_task_inference(piv_task, a, b_arm)
        va = piv[a].values
        vb = piv[b_arm].values
        b_cnt = int(np.sum((vb == 1) & (va == 0)))
        c_cnt = int(np.sum((vb == 0) & (va == 1)))
        lines.append(
            f"| `{a}` vs `{b_arm}` | **{d:+.2f} pp** | [{cl:+.2f} pp, {ch:+.2f} pp] | {pv:.4f} | {b_cnt} | {c_cnt} | {c_cnt - b_cnt:+d} |"
        )

    lines.extend([
        "",
        "## 3. Results by Source",
        "",
        "| Source | Tasks (Trials / Cond) | `no_gate` Pass@1 | `blind_retry` Pass@1 ($\\Delta$) | `shap_hinted_retry` Pass@1 ($\\Delta$) |",
        "|---|---|---|---|---|",
    ])
    for src in ["humaneval", "mbpp", "hand_easy", "hand_hard"]:
        s_df = df[df["source"] == src]
        if len(s_df) == 0:
            continue
        n_tasks_src = s_df["task_id"].nunique()
        n_tr_src = len(s_df[s_df["condition"] == "no_gate"])
        ng = s_df[s_df["condition"] == "no_gate"]["outcome"].mean() * 100
        br = s_df[s_df["condition"] == "blind_retry"]["outcome"].mean() * 100
        sr = s_df[s_df["condition"] == "shap_hinted_retry"]["outcome"].mean() * 100
        lines.append(
            f"| `{src}` | {n_tasks_src} ({n_tr_src}) | {ng:.2f}% | {br:.2f}% ({br - ng:+.2f} pp) | {sr:.2f}% ({sr - ng:+.2f} pp) |"
        )

    # 4. Blocked vs Passed initial handoffs
    ng_df = df[df["condition"] == "no_gate"].set_index(["task_id", "seed"])
    br_df = df[df["condition"] == "blind_retry"].set_index(["task_id", "seed"])
    sr_df = df[df["condition"] == "shap_hinted_retry"].set_index(["task_id", "seed"])

    blocked_idx = ng_df[ng_df["initial_decision"] == "BLOCK"].index
    passed_idx = ng_df[ng_df["initial_decision"] == "PASS"].index

    lines.extend([
        "",
        "## 4. Blocked-Handoff Outcomes & Discordance",
        "",
        f"- **Initially Blocked Instances**: {len(blocked_idx)} / {len(ng_df)} ({len(blocked_idx)/len(ng_df)*100:.2f}%)",
        f"- **Initially Passing Instances**: {len(passed_idx)} / {len(ng_df)} ({len(passed_idx)/len(ng_df)*100:.2f}%)",
        "",
        "| Subset | Instances | `no_gate` Pass@1 | `blind_retry` Pass@1 | `shap_hinted_retry` Pass@1 | `blind_retry` vs `no_gate` ($b$ loss / $c$ gain) | `shap_hinted_retry` vs `no_gate` ($b$ loss / $c$ gain) |",
        "|---|---|---|---|---|---|---|",
    ])
    for label_sub, idx_sub in [("Initially BLOCK", blocked_idx), ("Initially PASS", passed_idx)]:
        u = ng_df.loc[idx_sub, "outcome"].values
        br = br_df.loc[idx_sub, "outcome"].values
        sr = sr_df.loc[idx_sub, "outcome"].values
        bb, bc = int(np.sum((u == 1) & (br == 0))), int(np.sum((u == 0) & (br == 1)))
        sb, sc = int(np.sum((u == 1) & (sr == 0))), int(np.sum((u == 0) & (sr == 1)))
        lines.append(
            f"| {label_sub} | {len(idx_sub)} | {u.mean()*100:.2f}% ({int(u.sum())}/{len(u)}) | "
            f"{br.mean()*100:.2f}% ({int(br.sum())}/{len(br)}) | {sr.mean()*100:.2f}% ({int(sr.sum())}/{len(sr)}) | "
            f"{bb} / {bc} ({bc - bb:+d}) | {sb} / {sc} ({sc - sb:+d}) |"
        )

    # Gate escape rate (reaching score >= threshold after retries)
    br_blk = br_df.loc[blocked_idx]
    sr_blk = sr_df.loc[blocked_idx]
    lines.extend([
        "",
        f"- **Blocked Handoffs Reaching Score >= 0.550419 after Retries**: `blind_retry`: {int((br_blk['final_stage1_score'] >= 0.550419).sum())}/{len(blocked_idx)}, `shap_hinted_retry`: {int((sr_blk['final_stage1_score'] >= 0.550419).sum())}/{len(blocked_idx)}",
    ])

    # 5. Hint frequency (initial blocked + retry history)
    init_feat_counts = Counter(ng_df.loc[blocked_idx, "triggering_feature"].tolist())
    retry_feat_counts = Counter()
    for rh_str in sr_blk["retry_history"]:
        for step in json.loads(rh_str):
            retry_feat_counts[step["triggering_feature"]] += 1

    lines.extend([
        "",
        "## 5. Triggering Feature & Hint Frequency on Blocked Handoffs",
        "",
        "### Initial Triggering Feature (across 23 Blocked Handoffs)",
        "| Feature | Count | Share |",
        "|---|---|---|",
    ])
    for feat, cnt in init_feat_counts.most_common():
        lines.append(f"| `{feat}` | {cnt} | {cnt/len(blocked_idx)*100:.1f}% |")

    lines.extend([
        "",
        "### Features Triggering Retries in `shap_hinted_retry` (all retry calls)",
        "| Feature | Retry Call Count |",
        "|---|---|",
    ])
    for feat, cnt in retry_feat_counts.most_common():
        lines.append(f"| `{feat}` | {cnt} |")

    # 6. Function-name mismatches among blocked handoffs
    lines.extend([
        "",
        "## 6. Function-Name Mismatches Among Blocked Handoffs",
        "",
        "| Condition | Blocked Handoffs | Function-Name Mismatch Count (`not found in generated code`) | Mismatch Rate |",
        "|---|---|---|---|",
    ])
    for cond, c_df in [("no_gate", ng_df), ("blind_retry", br_df), ("shap_hinted_retry", sr_df)]:
        sub_b = c_df.loc[blocked_idx]
        mm = int(sub_b["error_message"].fillna("").str.contains("not found in generated code").sum())
        lines.append(f"| `{cond}` | {len(blocked_idx)} | {mm} | {mm/len(blocked_idx)*100:.2f}% |")

    report_txt = "\n".join(lines) + "\n"
    OUT_REPORT_MD.write_text(report_txt, encoding="utf-8")
    print(report_txt)


if __name__ == "__main__":
    main()
