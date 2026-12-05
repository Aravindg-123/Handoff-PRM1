"""B2: entry-point ablation (Agent A is told the required function name).

Compares workstream_c/results/live_results_entrypoint_s42.csv (100 tasks, seed 42, 7 arms, clean + corrupted)
with the same tasks and seed in workstream_c/results/live_results_main_s42.csv.
Statistics follow verify_live_stats.py: task-level paired bootstrap (10,000 resamples, seed 42) and exact McNemar.
Gate 1 = AUROC of the Stage-1 score for predicting the ungated outcome on clean handoffs (as in
integration/rerun_with_consistent_features.py).
Writes integration/results/entrypoint_ablation_s42.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.stats_utils import auc, task_bootstrap  # noqa: E402

RES = ROOT / "workstream_c" / "results"
OUT = ROOT / "integration" / "results"
OUT.mkdir(parents=True, exist_ok=True)
NF = "not found in generated code"
KEY = ["task_id", "seed", "cond"]


def load(path, tasks=None):
    d = pd.read_csv(path)
    d = d[d.seed == 42]
    if tasks is not None:
        d = d[d.task_id.isin(tasks)]
    d = d.drop_duplicates(["task_id", "seed", "handoff_type", "arm"], keep="first")
    d["cond"] = np.where(d.handoff_type == "clean", "clean", "corrupted")
    d["nf"] = d.error_message.fillna("").str.contains(NF)
    return d


def mcnemar(a, b):
    """Exact two-sided McNemar on paired 0/1 vectors. Returns (b, c, p)."""
    b_ = int(((a == 1) & (b == 0)).sum()); c_ = int(((a == 0) & (b == 1)).sum())
    p = 1.0 if b_ + c_ == 0 else stats.binomtest(b_, b_ + c_, 0.5).pvalue
    return b_, c_, p


def boot_delta(tasks, x, y, n=10_000, seed=42):
    """Task-level paired bootstrap CI for mean(x) - mean(y)."""
    ut = np.unique(tasks); ix = {t: np.where(tasks == t)[0] for t in ut}
    rng = np.random.RandomState(seed); d = x - y; v = []
    for _ in range(n):
        p = np.concatenate([ix[t] for t in rng.choice(ut, len(ut))]); v.append(d[p].mean())
    lo, hi = np.percentile(v, [2.5, 97.5])
    return d.mean(), lo, hi


def paired(a_df, b_df, cond=None):
    """Align two arm frames on (task, seed, cond); returns tasks, a, b."""
    m = a_df.set_index(KEY)[["outcome"]].join(b_df.set_index(KEY)[["outcome"]], lsuffix="_a", rsuffix="_b", how="inner")
    m = m.reset_index()
    if cond:
        m = m[m.cond == cond]
    return m.task_id.values, m.outcome_a.values.astype(float), m.outcome_b.values.astype(float)


def main():
    ep = load(RES / "live_results_entrypoint_s42.csv")
    tasks = sorted(ep.task_id.unique())
    base = load(RES / "live_results_main_s42.csv", tasks)
    assert set(base.task_id) == set(tasks), "baseline is missing some ablation tasks"
    rows, md = [], []

    def add(metric, cond, base_v, ep_v, **kw):
        rows.append(dict(metric=metric, cond=cond, baseline=base_v, entrypoint=ep_v, **kw))

    # 1. Pass@1 per arm and condition, with paired EP-vs-baseline deltas
    for arm in sorted(ep.arm.unique()):
        for cond in ["clean", "corrupted", "all"]:
            t, e, b = paired(ep[ep.arm == arm], base[base.arm == arm], None if cond == "all" else cond)
            dpt, lo, hi = boot_delta(t, e, b)
            bb, cc, p = mcnemar(e, b)
            add(f"pass1_{arm}", cond, b.mean(), e.mean(), n=len(t), delta_pp=100 * dpt, lo_pp=100 * lo, hi_pp=100 * hi,
                mcnemar_ep_only=bb, mcnemar_base_only=cc, mcnemar_p=p)

    # 2. Gated arms vs ungated within each run
    for run, d in [("baseline", base), ("entrypoint", ep)]:
        for arm in ["stage1_only", "always_fallback", "cascade", "deterministic"]:
            if arm not in d.arm.unique():
                continue
            for cond in ["clean", "corrupted", "all"]:
                t, g, u = paired(d[d.arm == arm], d[d.arm == "ungated"], None if cond == "all" else cond)
                dpt, lo, hi = boot_delta(t, g, u)
                bb, cc, p = mcnemar(g, u)
                rows.append(dict(metric=f"{arm}_minus_ungated_{run}", cond=cond, n=len(t), delta_pp=100 * dpt,
                                 lo_pp=100 * lo, hi_pp=100 * hi, mcnemar_gated_only=bb, mcnemar_ungated_only=cc, mcnemar_p=p))

    # 3. Share of failures that are function-name mismatches ("not found in generated code")
    for cond in ["clean", "corrupted"]:
        vals = []
        for d in (base, ep):
            f = d[(d.arm == "ungated") & (d.cond == cond) & (d.outcome == 0)]
            vals.append((f.nf.mean() if len(f) else np.nan, int(f.nf.sum()), len(f)))
        add("ungated_fail_share_not_found", cond, vals[0][0], vals[1][0],
            base_count=f"{vals[0][1]}/{vals[0][2]}", ep_count=f"{vals[1][1]}/{vals[1][2]}")
    for d, name in [(base, "baseline"), (ep, "entrypoint")]:
        f = d[(d.outcome == 0)]
        rows.append(dict(metric=f"all_arms_fail_share_not_found_{name}", cond="all",
                         value=f.nf.mean(), count=f"{int(f.nf.sum())}/{len(f)}"))

    # 4. Gate 1: Stage-1 score vs ungated outcome on clean handoffs
    for d, name in [(base, "baseline"), (ep, "entrypoint")]:
        c = d[(d.arm == "ungated") & (d.cond == "clean")].reset_index(drop=True)
        dd = c.assign(label=c.outcome.astype(int))
        lo, hi, nv, pt = task_bootstrap(dd, c.stage1_score.values, auc, n_boot=10_000)
        rows.append(dict(metric=f"gate1_clean_auroc_{name}", cond="clean", value=pt, lo=lo, hi=hi,
                         n=len(c), n_pass=int(c.outcome.sum())))
        # Excluding name-mismatch failures
        c2 = c[~((c.outcome == 0) & c.nf)].reset_index(drop=True)
        dd2 = c2.assign(label=c2.outcome.astype(int))
        lo, hi, _, pt = task_bootstrap(dd2, c2.stage1_score.values, auc, n_boot=10_000)
        rows.append(dict(metric=f"gate1_clean_auroc_excl_not_found_{name}", cond="clean", value=pt, lo=lo, hi=hi,
                         n=len(c2), n_pass=int(c2.outcome.sum())))
        # Block rates of the Stage-1 arm
        s = d[d.arm == "stage1_only"]
        for cond in ["clean", "corrupted"]:
            rows.append(dict(metric=f"stage1_block_rate_{name}", cond=cond,
                             value=float((s[s.cond == cond].decision == "BLOCK").mean())))

    r = pd.DataFrame(rows)
    r.to_csv(OUT / "entrypoint_ablation_s42.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(f"tasks={len(tasks)}  ep rows={len(ep)}  baseline rows={len(base)}")
    print(r.round(4).to_string())


if __name__ == "__main__":
    main()
