"""Discard vs robust-positive labels on the rebuilt dataset, and the B7 likelihood-ratio tests
that needed both labels within each corruption type. Writes integration/results/robust_positive_*.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from common.data import make_rf
from common.cv_utils import oof_scores
from common.stats_utils import auc, task_bootstrap
OUT = ROOT / "integration/results"
F10 = ["entity_overlap", "length_ratio", "sentence_count_ratio", "section_coverage", "verbatim_copy_rate",
       "trailing_specificity", "constraint_count", "role_pronoun_rate", "novel_api_rate", "function_name_preserved"]
d = pd.read_csv(ROOT / "dataset_v2_robust_positive_483src.csv").rename(columns={"label_robust_positive": "label"})
rows = []
for pol, df in [("discard", d[d.in_discard_dataset].reset_index(drop=True)), ("robust_positive", d)]:
    s = oof_scores(df, F10, make_rf, seed=0)
    lo, hi, _, pt = task_bootstrap(df, s, auc, n_boot=3000)
    rows.append(dict(policy=pol, scope="all rows", n=len(df), neg=int((df.label == 0).sum()), auroc=pt, lo=lo, hi=hi))
    if pol == "robust_positive":
        c = (df.corruption_type != "none").values          # among corrupted only: does score predict which corruptions break the task?
        lo, hi, _, pt = task_bootstrap(df[c].reset_index(drop=True), s[c], auc, n_boot=3000)
        rows.append(dict(policy=pol, scope="corrupted rows only (pass vs fail)", n=int(c.sum()), neg=int((df.label[c] == 0).sum()), auroc=pt, lo=lo, hi=hi))
        for ct, g in df[c].groupby("corruption_type"):
            rows.append(dict(policy=pol, scope=f"within {ct}", n=len(g), neg=int((g.label == 0).sum()), auroc=auc(g.label, s[g.index])))
pd.DataFrame(rows).to_csv(OUT / "robust_positive_auroc.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string())

# B7: likelihood-ratio tests with corruption-type fixed effects (robust-positive labels, corrupted rows)
c = d[d.corruption_type != "none"].copy()
z = lambda x: (x - x.mean()) / x.std()
for f in F10: c[f] = z(c[f])
base = smf.logit("label ~ C(corruption_type)", c).fit(disp=0)
tests = []
for name, form in [("+ length_ratio", "label ~ C(corruption_type) + length_ratio"),
                   ("+ all 10 features", "label ~ C(corruption_type) + " + " + ".join(F10)),
                   ("+ 9 features (no length_ratio)", "label ~ C(corruption_type) + " + " + ".join([f for f in F10 if f != "length_ratio"]))]:
    m = smf.logit(form, c).fit(disp=0, maxiter=200)
    lr = 2 * (m.llf - base.llf); df_ = m.df_model - base.df_model
    tests.append(dict(model=name, vs="type fixed effects only", LR=lr, df=df_, p=chi2.sf(lr, df_),
                      length_ratio_coef=m.params.get("length_ratio", np.nan), length_ratio_p=m.pvalues.get("length_ratio", np.nan)))
full = smf.logit("label ~ C(corruption_type) + " + " + ".join(F10), c).fit(disp=0, maxiter=200)
nolen = smf.logit("label ~ C(corruption_type) + " + " + ".join([f for f in F10 if f != "length_ratio"]), c).fit(disp=0, maxiter=200)
lr = 2 * (full.llf - nolen.llf)
tests.append(dict(model="length_ratio given type + other 9", vs="type + 9 features", LR=lr, df=1, p=chi2.sf(lr, 1),
                  length_ratio_coef=full.params["length_ratio"], length_ratio_p=full.pvalues["length_ratio"]))
pd.DataFrame(tests).to_csv(OUT / "robust_positive_b7_lrt.csv", index=False)
print(pd.DataFrame(tests).round(4).to_string())
print(full.summary2().tables[1].loc[F10, ["Coef.", "P>|z|"]].round(4))

# Task-clustered Wald p-values (rows within a task are not independent)
g = c.task_id.astype("category").cat.codes
cl = []
for name, form in [("type + length_ratio", "label ~ C(corruption_type) + length_ratio"),
                   ("type + all 10", "label ~ C(corruption_type) + " + " + ".join(F10))]:
    m = smf.logit(form, c).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": g})
    for f in [x for x in F10 if x in m.params]:
        cl.append(dict(model=name, feature=f, coef=m.params[f], cluster_p=m.pvalues[f]))
pd.DataFrame(cl).to_csv(OUT / "robust_positive_b7_clustered.csv", index=False)
