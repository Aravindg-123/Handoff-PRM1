"""Task 3, training and evaluation (no API calls).

Three random forests (common/data.make_rf) on the 11 features, label 1 = good / 0 = bad:
  (a) synthetic only   features_v3.csv (consistent features, 483 rows)
  (b) natural only     integration/natural_dataset.csv
  (c) synthetic + natural
Offline: task-grouped 5-fold OOF AUROC on the natural rows for (b) and (c) (for (c) the folds group a task's
synthetic and natural rows together), with a task-bootstrap CI.
Held-out test (no new calls): the 900 clean live handoffs, scored from the stored features of the stage1_only arm in
workstream_c/results/live_results_main.csv, against the targets of gate1_targets_and_name_check.py:
  any failure; handoff-caused; handoff-caused excluding wrong-name (content errors).
Also the 100 clean handoffs of live_results_entrypoint_s42.csv (Agent A told the name), handoff-caused target.
The deployed gate's recorded stage1_score is reported alongside as a reference.
Outputs: integration/results/natural_gate_offline.csv, natural_gate_heldout.csv.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.cv_utils import oof_scores  # noqa: E402
from common.data import FEAT_11, make_rf  # noqa: E402
from common.stats_utils import auc, task_bootstrap  # noqa: E402

RES = ROOT / "integration" / "results"
NB = 5000
NF = "not found in generated code"


def load_train():
    syn = pd.read_csv(ROOT / "features_v3.csv").assign(origin="synthetic")
    nat = pd.read_csv(ROOT / "integration" / "natural_dataset.csv").assign(origin="natural")
    live_ids = set((ROOT / "workstream_c/manifests/manifest_live_test.txt").read_text().split())
    assert not (set(syn.task_id) | set(nat.task_id)) & live_ids, "training data contains live-test tasks"
    return syn, nat


def ci(df, s):
    lo, hi, _, pt = task_bootstrap(df.reset_index(drop=True), np.asarray(s), auc, n_boot=NB)
    return pt, lo, hi


def live_targets(path, seed=None):
    """Clean live trials with stored features, ungated / always-fallback outcomes and the three targets."""
    L = pd.read_csv(path)
    if seed is not None:
        L = L[L.seed == seed]
    L = L[L.handoff_type == "clean"]
    k = ["task_id", "seed"]
    s1 = L[L.arm == "stage1_only"].set_index(k)
    d = pd.DataFrame({"ung": L[L.arm == "ungated"].set_index(k).outcome,
                      "afb": L[L.arm == "always_fallback"].set_index(k).outcome,
                      "err": L[L.arm == "ungated"].set_index(k).error_message,
                      "source": s1.source, "s1_score": s1.stage1_score, "features": s1.features}).reset_index()
    X = pd.DataFrame([json.loads(f) for f in d.features])[FEAT_11]
    d = pd.concat([d.drop(columns="features"), X], axis=1)
    d["handoff_caused"] = (d.ung == 0) & (d.afb == 1)
    d["name_err"] = d.err.fillna("").str.contains(NF)
    return d


def targets(d):
    yield "any failure", d.assign(label=d.ung.astype(int))
    yield "handoff-caused", d.assign(label=1 - d.handoff_caused.astype(int))
    e = d[~(d.handoff_caused & d.name_err)]
    yield "handoff-caused excl. wrong-name (content errors)", e.assign(label=1 - e.handoff_caused.astype(int))


def main():
    syn, nat = load_train()
    n_bad = int((nat.label == 0).sum())
    print(f"synthetic rows {len(syn)} | natural rows {len(nat)} on {nat.task_id.nunique()} tasks, "
          f"{n_bad} bad ({nat[nat.label == 0].task_id.nunique()} tasks with a bad handoff)")
    weak = n_bad < 60

    # ---------------- offline OOF on natural rows ----------------
    off = []
    both = pd.concat([syn, nat], ignore_index=True)
    m_a = make_rf().fit(syn[FEAT_11], syn.label)
    s_a = m_a.predict_proba(nat[FEAT_11])[:, 1]  # (a) never saw natural rows: plain out-of-sample
    cands = [("(a) synthetic only [not OOF: trained on synthetic only]", lambda: s_a),
             ("(b) natural only [5-fold task OOF]",
              lambda: np.mean([oof_scores(nat, FEAT_11, make_rf, seed=s) for s in range(5)], axis=0)),
             ("(c) synthetic + natural [5-fold task OOF]",
              lambda: np.mean([oof_scores(both, FEAT_11, make_rf, seed=s) for s in range(5)], axis=0)[len(syn):])]
    for name, get in cands:
        base = dict(model=name, eval_rows="natural", n=len(nat), n_bad=n_bad, weak_estimate_lt60_bad=weak)
        if nat.label.nunique() < 2:  # AUROC is undefined when the natural rows hold one class
            off.append(dict(base, note=f"natural rows hold one class ({n_bad} bad); AUROC undefined")); continue
        try:
            pt, lo, hi = ci(nat, get())
            off.append(dict(base, auroc=pt, lo=lo, hi=hi))
        except Exception as e:  # e.g. a training fold with no bad rows when bad labels are very few
            off.append(dict(base, note=f"not computable: {type(e).__name__}: {str(e)[:100]}"))
    off = pd.DataFrame(off); off.to_csv(RES / "natural_gate_offline.csv", index=False)
    print(off.round(3).to_string())

    # ---------------- held-out live test ----------------
    models = {"(a) synthetic only": m_a}
    if nat.label.nunique() == 2:  # a forest trained on one class cannot rank
        models["(b) natural only"] = make_rf().fit(nat[FEAT_11], nat.label)
    else:
        print("(b) natural only: not trained, the natural rows hold one class")
    models["(c) synthetic + natural"] = make_rf().fit(both[FEAT_11], both.label)
    rows = []
    for setname, d in [("live main, 900 clean", live_targets(ROOT / "workstream_c/results/live_results_main.csv")),
                       ("entry-point s42, 100 clean", live_targets(ROOT / "workstream_c/results/live_results_entrypoint_s42.csv", 42))]:
        scores = {name: m.predict_proba(d[FEAT_11])[:, 1] for name, m in models.items()}
        scores["deployed gate (recorded stage1_score)"] = d.s1_score.values
        for tgt, dd in targets(d):
            if dd.label.nunique() < 2:
                rows.append(dict(set=setname, target=tgt, model="-", n=len(dd), positives_bad=int((dd.label == 0).sum()),
                                 note="only one class; AUROC undefined"))
                continue
            for name, s in scores.items():
                pt, lo, hi = ci(dd, pd.Series(s, index=d.index).loc[dd.index].values)
                rows.append(dict(set=setname, target=tgt, model=name, n=len(dd), positives_bad=int((dd.label == 0).sum()),
                                 auroc=pt, lo=lo, hi=hi))
    ho = pd.DataFrame(rows); ho.to_csv(RES / "natural_gate_heldout.csv", index=False)
    pd.set_option("display.width", 220)
    print(ho.round(3).to_string())


if __name__ == "__main__":
    main()
