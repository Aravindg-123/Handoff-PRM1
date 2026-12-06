"""Task 3 write-up (no API calls): natural handoff-caused failure rates by source, with exact 95% CIs.

Reads integration/natural_raw.jsonl (collection stopped at 136 of 248 dev tasks by decision).
A handoff is bad when Agent B fails with it and passes on the raw problem; tasks whose raw problem fails are dropped.
Rates are given per handoff (Clopper-Pearson exact 95% CI) and per task (share of kept tasks with at least one bad
handoff, also Clopper-Pearson). The 4 handoffs of one task share Agent A's prompt and Agent B's seed, so they are not
independent: the per-task interval is the conservative one.
Outputs: integration/results/natural_failure_rates.csv, natural_dropped_and_bad.csv.
"""
import json
from pathlib import Path

import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "integration" / "natural_raw.jsonl"
RES = ROOT / "integration" / "results"
DEV_TOTAL = {"mbpp": 91, "humaneval": 80, "hand_hard": 44, "hand_easy": 33}


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def main():
    recs = list({r["task_id"]: r for r in (json.loads(l) for l in RAW.read_text(encoding="utf-8").splitlines()
                                            if l.strip())}.values())
    rows, detail = [], []
    for src in list(DEV_TOTAL) + ["all"]:
        rs = [r for r in recs if src == "all" or r["source"] == src]
        kept = [r for r in rs if r["raw_outcome"] == 1]
        nh = sum(len(r["handoffs"]) for r in kept)
        kb = sum(1 - h["b_outcome"] for r in kept for h in r["handoffs"])
        kt = sum(any(h["b_outcome"] == 0 for h in r["handoffs"]) for r in kept)
        hlo, hhi = cp(kb, nh)
        tlo, thi = cp(kt, len(kept))
        rows.append(dict(source=src, dev_tasks=sum(DEV_TOTAL.values()) if src == "all" else DEV_TOTAL[src],
                         tasks_collected=len(rs), tasks_dropped_raw_fails=len(rs) - len(kept), tasks_kept=len(kept),
                         handoffs=nh, bad_handoffs=kb, bad_rate=kb / nh if nh else None, bad_rate_lo=hlo, bad_rate_hi=hhi,
                         tasks_with_bad=kt, task_bad_rate=kt / len(kept) if kept else None,
                         task_bad_rate_lo=tlo, task_bad_rate_hi=thi))
    for r in recs:
        if r["raw_outcome"] == 0:
            detail.append(dict(task_id=r["task_id"], source=r["source"], kind="dropped (raw problem fails)",
                               handoffs_failed=sum(1 - h["b_outcome"] for h in r["handoffs"]),
                               error=(r.get("raw_error") or "")[:200]))
        elif any(h["b_outcome"] == 0 for h in r["handoffs"]):
            for h in r["handoffs"]:
                if h["b_outcome"] == 0:
                    detail.append(dict(task_id=r["task_id"], source=r["source"], kind="bad handoff",
                                       temperature=h["temperature"], seed=h["seed"], handoffs_failed=1,
                                       error=(h.get("b_error") or "")[:200]))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "natural_failure_rates.csv", index=False)
    pd.DataFrame(detail).to_csv(RES / "natural_dropped_and_bad.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(4).to_string(index=False))
    print(pd.DataFrame(detail).to_string(index=False))


if __name__ == "__main__":
    main()
