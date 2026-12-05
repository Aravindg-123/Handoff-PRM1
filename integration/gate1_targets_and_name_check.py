"""Steps 1 and 2 of the Gate-1 follow-up, using only the recorded live run (no new API calls).

Step 1 - the right target. Each clean live failure is split by cause using the always_fallback
arm (Agent B given the raw problem, same task and seed, temperature 0):
  handoff-caused  = fails with the handoff, passes with the raw problem
  not the handoff = fails with the handoff AND with the raw problem
Gate 1 AUROC is reported for "any failure" (pre-registered) and for "handoff-caused failure".

Step 2 - exact entry-point check. `function_name_preserved` is a substring test, so `f_impl`
counts as preserving `f`. Here the check is exact: the required function name must appear as a
whole identifier (not part of a longer name) in the handoff. Gates are replayed: a blocked
trial gets the always_fallback outcome, a passed trial the ungated outcome. Replaying the recorded
Stage-1 decisions reproduces the recorded Stage-1 arm on 99.94% of trials
(integration/rerun_with_consistent_features.py).
Outputs: integration/results/gate1_failure_causes.csv, gate1_two_targets.csv, name_check_replay.csv
"""
import re, sys
try:
    import nltk.pathsec as _ps; _ps.ALLOW_PROXIED_FETCH = True
except Exception:
    pass
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from common.stats_utils import auc, task_bootstrap
from tasks.all_tasks import ALL_TASKS
from workstream_c.run_live import CORRUPTION_CHOICES

OUT = ROOT / "integration/results"; OUT.mkdir(parents=True, exist_ok=True)
ep = {t["id"]: t["entry_point"] for t in ALL_TASKS}
L = pd.read_csv(ROOT / "workstream_c/results/live_results_main.csv")
L["cond"] = np.where(L.handoff_type == "clean", "clean", "corrupted")
K = ["task_id", "seed", "cond"]
arm = lambda a, col: L[L.arm == a].set_index(K)[col]
P = pd.DataFrame({"ung": arm("ungated", "outcome"), "afb": arm("always_fallback", "outcome"),
                  "s1_dec": arm("stage1_only", "decision"), "s1_score": arm("stage1_only", "stage1_score"),
                  "det_dec": arm("deterministic", "decision"), "type": arm("ungated", "handoff_type"),
                  "source": arm("ungated", "source"), "err": arm("ungated", "error_message")}).reset_index()

# ---------- handoff texts: clean as recorded, corrupted regenerated deterministically ----------
clean = pd.read_csv(ROOT / "workstream_c/results/clean_agent_a_handoffs.csv").set_index(["task_id", "seed"]).handoff_text
fn = dict(CORRUPTION_CHOICES)
def text(r):
    h = clean[(r.task_id, r.seed)]
    return h if r.cond == "clean" else fn[r.type](h, ep[r.task_id])
P["handoff"] = P.apply(text, axis=1)
P["exact_name"] = [bool(re.search(r"(?<![A-Za-z0-9_])" + re.escape(ep[t]) + r"(?![A-Za-z0-9_])", h or ""))
                   for t, h in zip(P.task_id, P.handoff)]
# sanity: regenerated corrupted texts reproduce the recorded length_ratio feature
import json, feature_extraction as fe
from workstream_c.harness.task_loader import load_live_test_tasks
prob = {t["task_id"] if "task_id" in t else t["id"]: t["problem"] for t in ALL_TASKS}
rec = L[L.arm == "ungated"].set_index(K).features.apply(lambda s: json.loads(s)["length_ratio"])
P["lr_rec"] = rec.reindex(pd.MultiIndex.from_frame(P[K])).values
P["lr_new"] = [fe.compute_length_ratio(h, prob[t]) for t, h in zip(P.task_id, P.handoff)]
match = float((np.abs(P.lr_rec - P.lr_new) < 1e-6).mean())
print(f"regenerated handoffs reproduce recorded length_ratio on {match:.2%} of trials")

# ---------- Step 1 ----------
c = P[P.cond == "clean"].copy()
c["name_err"] = c.err.fillna("").str.contains("not found in generated code")
cause = pd.Series(np.select([(c.ung == 0) & (c.afb == 1) & c.name_err, (c.ung == 0) & (c.afb == 1), (c.ung == 0)],
                            ["handoff-caused: wrong function name", "handoff-caused: other (content)", "not the handoff (fails with raw problem too)"],
                            "passed"), index=c.index)
tab = cause.value_counts().rename("trials").to_frame()
tab["share_of_failures"] = tab.trials / (c.ung == 0).sum(); tab.loc["passed", "share_of_failures"] = np.nan
tab.to_csv(OUT / "gate1_failure_causes.csv"); print(tab)
rows = []
for scope, m in [("all clean", np.ones(len(c), bool))] + [(f"source={s}", (c.source == s).values) for s in sorted(c.source.unique())]:
    d = c[m]
    for tgt, y in [("any failure (pre-registered Gate 1)", d.ung.values),
                   ("handoff-caused failure", 1 - ((d.ung == 0) & (d.afb == 1)).astype(int).values),
                   ("handoff-caused, excluding wrong-name", None)]:
        dd = d.assign(label=y) if y is not None else d[~((d.ung == 0) & (d.afb == 1) & d.name_err)].assign(
            label=lambda x: 1 - ((x.ung == 0) & (x.afb == 1)).astype(int))
        if dd.label.nunique() < 2: continue
        lo, hi, _, pt = task_bootstrap(dd.reset_index(drop=True), dd.s1_score.values, auc, n_boot=3000)
        rows.append(dict(scope=scope, target=tgt, n=len(dd), positives_bad=int((dd.label == 0).sum()), auroc=pt, lo=lo, hi=hi))
t2 = pd.DataFrame(rows); t2.to_csv(OUT / "gate1_two_targets.csv", index=False); print(t2.round(3).to_string())

# ---------- Step 2 ----------
blk = {"ungated": np.zeros(len(P), bool), "always_fallback": np.ones(len(P), bool),
       "stage1 (recorded)": (P.s1_dec == "BLOCK").values, "deterministic (recorded, substring name + length)": (P.det_dec == "BLOCK").values,
       "exact name check only": ~P.exact_name.values}
blk["exact name check + stage1"] = blk["exact name check only"] | blk["stage1 (recorded)"]
tasks = P.task_id.values; ut = np.unique(tasks); tix = {t: np.where(tasks == t)[0] for t in ut}
rng = np.random.RandomState(42)
boot_idx = [np.concatenate([tix[t] for t in rng.choice(ut, len(ut))]) for _ in range(3000)]
handoff_caused = ((P.ung == 0) & (P.afb == 1)).values
rows = []
for name, b in blk.items():
    out = np.where(b, P.afb, P.ung)
    for cond in ["clean", "corrupted", "all"]:
        m = (P.cond == cond).values if cond != "all" else np.ones(len(P), bool)
        r = dict(gate=name, cond=cond, pass1=out[m].mean(), delta_vs_ungated_pp=100 * (out[m] - P.ung.values[m]).mean(),
                 block_rate=b[m].mean(), catches_handoff_caused=b[m & handoff_caused].mean() if (m & handoff_caused).any() else np.nan)
        if cond == "all":
            dlt = out - P.ung.values; v = [dlt[i].mean() for i in boot_idx]
            r.update(lo_pp=100 * np.percentile(v, 2.5), hi_pp=100 * np.percentile(v, 97.5))
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv(OUT / "name_check_replay.csv", index=False)
print(R.round(3).to_string())
# combined vs stage1 alone (paired)
a = np.where(blk["exact name check + stage1"], P.afb, P.ung); s = np.where(blk["stage1 (recorded)"], P.afb, P.ung)
v = [(a - s)[i].mean() for i in boot_idx]
print("combined minus stage1: %.1f pp [%.1f, %.1f]" % (100 * (a - s).mean(), 100 * np.percentile(v, 2.5), 100 * np.percentile(v, 97.5)))
