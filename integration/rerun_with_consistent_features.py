"""Re-run the offline, organic and live (counterfactual) analyses with features that come
from ONE extractor (feature_extraction.py) at train and test time.

Live counterfactual: in the live design a blocked handoff falls back to the raw problem,
which is exactly what the always_fallback arm executed for the same (task, seed, condition)
with Agent B at temperature 0. So for any gate: Pass@1 = ungated outcome if passed,
always_fallback outcome if blocked. The script first checks that this replay reproduces the
recorded stage1_only arm from its recorded decisions.
Writes integration/results/*.csv and integration/results/summary.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.data import make_rf, FEAT_11
from common.cv_utils import oof_scores
from common.stats_utils import auc, task_bootstrap, threshold_fbr_cap, block_metrics
import feature_extraction as fe

OUT = ROOT / "integration" / "results"; OUT.mkdir(parents=True, exist_ok=True)
S = {}
v2 = pd.read_csv(ROOT / "features_v2.csv"); v3 = pd.read_csv(ROOT / "features_v3.csv")
T_V2 = json.loads((ROOT / "results/frozen_threshold.json").read_text())["threshold_raw"]

# ---------- 1. offline, task-grouped OOF ----------
off = []
oof = {}
for name, d in [("v2_step7", v2), ("v3_live_extractor", v3)]:
    s = oof_scores(d, FEAT_11, make_rf, seed=0); oof[name] = s
    lo, hi, _, pt = task_bootstrap(d, s, auc, n_boot=5000)
    t = threshold_fbr_cap(d.label.values, s, 0.05); bm = block_metrics(d.label.values, s, t)
    off.append(dict(features=name, auroc=pt, lo=lo, hi=hi, threshold=t, detection=bm["tpr"], false_block=bm["fbr"]))
    for ct in sorted(d.corruption_type.unique()):
        if ct == "none": continue
        m = d.corruption_type.isin(["none", ct]).values
        off.append(dict(features=name, type=ct, n=int((d.corruption_type == ct).sum()), auroc=auc(d.label[m], s[m])))
off = pd.DataFrame(off); off.to_csv(OUT / "offline_v2_vs_v3.csv", index=False)
T_V3 = float(off[(off.features == "v3_live_extractor") & off.type.isna()].threshold.iloc[0])
S["offline"] = off[off.type.isna()].drop(columns=["type", "n"]).to_dict("records")

m2 = make_rf().fit(v2[FEAT_11], v2.label)   # = deployed live model (same data, seed)
m3 = make_rf().fit(v3[FEAT_11], v3.label)
dev_tasks = set(v2.task_id)

# ---------- 2. organic (Workstream A) ----------
org = pd.read_csv(ROOT / "workstream_a/results/organic_dataset_raw.csv")
from tasks.all_tasks import ALL_TASKS
prob = {t["id"]: t["problem"] for t in ALL_TASKS}
feats = []
for _, r in org.iterrows():
    h, p, e = r.handoff_text, prob[r.task_id], r.entry_point
    feats.append({
        "cosine_similarity": np.nan, "entity_overlap": fe.compute_entity_overlap(h, p),
        "length_ratio": fe.compute_length_ratio(h, p), "sentence_count_ratio": fe.compute_sentence_count_ratio(h, p),
        "section_coverage": fe.compute_section_coverage(h, p, e), "verbatim_copy_rate": fe.compute_verbatim_copy_rate(h, p),
        "trailing_specificity": fe.compute_trailing_specificity(h, p), "constraint_count": fe.compute_constraint_count(h, p),
        "role_pronoun_rate": fe.compute_role_pronoun_rate(h, p), "novel_api_rate": fe.compute_novel_api_rate(h, p),
        "function_name_preserved": fe.compute_function_name_preserved(h, p, e)})
of = pd.DataFrame(feats)
hs = pd.read_csv(ROOT / "workstream_c/results/workstream_a_organic_scores.csv")
of["cosine_similarity"] = hs["cosine_similarity"].values        # same MiniLM value as stored by C4
chk = (of[FEAT_11] - hs[FEAT_11]).abs().max()
S["organic_feature_check_max_abs_diff_vs_C4"] = chk.round(6).to_dict()
org = pd.concat([org, of], axis=1)
org["s_v2"] = m2.predict_proba(org[FEAT_11])[:, 1]; org["s_v3"] = m3.predict_proba(org[FEAT_11])[:, 1]
orows = []
for setname, mask in [("A_heldout_23_tasks", ~org.task_id.isin(dev_tasks)), ("B_all_41_tasks", np.ones(len(org), bool))]:
    d = org[mask.values if hasattr(mask, "values") else mask].copy()
    for pol in ["label_majority", "label_robust_positive"]:
        dd = d.assign(label=d[pol].astype(int))
        for sc, t in [("s_v2", T_V2), ("s_v3", T_V3)]:
            lo, hi, _, pt = task_bootstrap(dd, dd[sc].values, auc, n_boot=5000)
            bm = block_metrics(dd.label.values, dd[sc].values, t)
            orows.append(dict(set=setname, policy=pol, model=sc, n=len(dd), neg=int((dd.label == 0).sum()), auroc=pt, lo=lo, hi=hi,
                              block_rate=float((dd[sc] < t).mean()), detection=bm["tpr"], false_block=bm["fbr"]))
orows = pd.DataFrame(orows); orows.to_csv(OUT / "organic_v2_vs_v3.csv", index=False)
S["organic"] = orows.to_dict("records")

# ---------- 3. live counterfactual replay ----------
L = pd.read_csv(ROOT / "workstream_c/results/live_results_main.csv")
L["cond"] = np.where(L.handoff_type == "clean", "clean", "corrupted")
key = ["task_id", "seed", "cond"]
st = L[L.arm == "stage1_only"].set_index(key)
ung = L[L.arm == "ungated"].set_index(key).outcome
afb = L[L.arm == "always_fallback"].set_index(key).outcome
X = pd.DataFrame([json.loads(x) for x in st.features], index=st.index)[FEAT_11]
P = pd.DataFrame({"ung": ung, "afb": afb, "rec_dec": st.decision, "rec_out": st.outcome,
                  "rec_score": st.stage1_score, "type": st.handoff_type, "source": st.source}).loc[st.index]
P["s_v2"] = m2.predict_proba(X)[:, 1]; P["s_v3"] = m3.predict_proba(X)[:, 1]
S["live_model_v2_reproduces_recorded_scores_max_abs_diff"] = float((P.s_v2 - P.rec_score).abs().max())
replay = np.where(P.rec_dec == "BLOCK", P.afb, P.ung)
S["live_replay_matches_recorded_stage1_outcome_rate"] = float((replay == P.rec_out).mean())
S["live_replay_stage1_pass1"] = float(replay.mean()); S["live_recorded_stage1_pass1"] = float(P.rec_out.mean())

def sim(score, t): return np.where(score < t, P.afb, P.ung)
rows = []
cfg = {"ungated": P.ung.values, "always_fallback": P.afb.values,
       "stage1_v2_as_deployed": sim(P.s_v2, T_V2), "stage1_v3_consistent": sim(P.s_v3, T_V3)}
rng = np.random.RandomState(42)
tasks = P.reset_index().task_id.values; ut = np.unique(tasks); tix = {t: np.where(tasks == t)[0] for t in ut}
def boot_delta(a, b):
    d = a - b; v = []
    for _ in range(5000):
        idx = np.concatenate([tix[t] for t in rng.choice(ut, len(ut))]); v.append(d[idx].mean())
    return np.percentile(v, [2.5, 97.5])
for name, out in cfg.items():
    for cond in ["clean", "corrupted", "all"]:
        m = (P.reset_index().cond == cond).values if cond != "all" else np.ones(len(P), bool)
        r = dict(config=name, cond=cond, pass1=out[m].mean(), delta_vs_ungated_pp=100 * (out[m].mean() - P.ung.values[m].mean()))
        if name.startswith("stage1") and cond == "all":
            lo, hi = boot_delta(out, P.ung.values); r.update(lo_pp=100 * lo, hi_pp=100 * hi)
        rows.append(r)
for name, sc, t in [("v2_as_deployed", P.s_v2, T_V2), ("v3_consistent", P.s_v3, T_V3)]:
    c = (P.reset_index().cond == "clean").values
    y = P.ung.values[c]; s = sc.values[c]
    dd = P.reset_index()[c].assign(label=y)
    lo, hi, _, pt = task_bootstrap(dd, s, auc, n_boot=5000)
    rows.append(dict(config=f"gate1_clean_auroc_{name}", cond="clean", auroc=pt, lo=lo, hi=hi,
                     clean_false_block=float((sc.values[c] < t).mean()),
                     corrupted_block=float((sc.values[~c] < t).mean())))
live = pd.DataFrame(rows); live.to_csv(OUT / "live_counterfactual_v2_vs_v3.csv", index=False)
S["live"] = live.to_dict("records")
# per corruption type block rate and gain, v3
pt_rows = []
for ty, g in P[P.type != "clean"].groupby("type"):
    for name, sc, t in [("v2", g.s_v2, T_V2), ("v3", g.s_v3, T_V3)]:
        o = np.where(sc < t, g.afb, g.ung)
        pt_rows.append(dict(type=ty, model=name, n=len(g), block_rate=float((sc < t).mean()), ungated=g.ung.mean(), gated=o.mean(), gain_pp=100 * (o.mean() - g.ung.mean())))
pd.DataFrame(pt_rows).to_csv(OUT / "live_per_type_v2_vs_v3.csv", index=False)
S["thresholds"] = {"v2_frozen_raw": T_V2, "v3_rule_fbr5": T_V3}
json.dump(S, open(OUT / "summary.json", "w"), indent=1, default=float)
print(json.dumps(S, indent=1, default=float)[:6000])
