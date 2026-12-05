"""Recompute the 483-row dev features with the SAME extractor the live harness uses
(feature_extraction.py via workstream_c/harness/feature_pipeline.py).

Why: features_v2.csv was produced by step7_full_feature_extraction.py, whose definitions of
entity_overlap, section_coverage, novel_api_rate, constraint_count, trailing_specificity and
sentence_count_ratio differ from feature_extraction.py. The live Stage-1 RF was trained on the
step7 values but scored live/organic handoffs with feature_extraction.py values (train/serve skew).

cosine_similarity has the same definition in both (MiniLM, normalized dot product); the stored
value is reused because the MiniLM weights cannot be downloaded in every environment.
Pass --recompute-cosine to recompute it too.
Output: features_v3.csv (same rows/order as features_v2.csv).
"""
import argparse, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import feature_extraction as fe
from tasks.all_tasks import ALL_TASKS

ap = argparse.ArgumentParser()
ap.add_argument("--recompute-cosine", action="store_true")
args = ap.parse_args()

ep = {t["id"] if "id" in t else t["task_id"]: t.get("entry_point", "") for t in ALL_TASKS}
src = pd.read_csv(ROOT / "final_dataset_full_features.csv")
v2 = pd.read_csv(ROOT / "features_v2.csv")
assert (src.task_id.values == v2.task_id.values).all()

rows = []
for i, r in src.iterrows():
    h, p, e = str(r.handoff), str(r.problem), ep.get(r.task_id, "")
    rows.append({
        "cosine_similarity": fe.compute_cosine_similarity(h, p) if args.recompute_cosine else v2.cosine_similarity[i],
        "entity_overlap": fe.compute_entity_overlap(h, p),
        "length_ratio": fe.compute_length_ratio(h, p),
        "sentence_count_ratio": fe.compute_sentence_count_ratio(h, p),
        "section_coverage": fe.compute_section_coverage(h, p, e),
        "verbatim_copy_rate": fe.compute_verbatim_copy_rate(h, p),
        "trailing_specificity": fe.compute_trailing_specificity(h, p),
        "constraint_count": fe.compute_constraint_count(h, p),
        "role_pronoun_rate": fe.compute_role_pronoun_rate(h, p),
        "novel_api_rate": fe.compute_novel_api_rate(h, p),
        "function_name_preserved": fe.compute_function_name_preserved(h, p, e),
    })
out = pd.concat([v2[["task_id", "source", "corruption_type", "label"]], pd.DataFrame(rows)], axis=1)
out.to_csv(ROOT / "features_v3.csv", index=False)
print("wrote features_v3.csv", out.shape)
cmp = pd.DataFrame({"v2_mean": v2.iloc[:, 4:].mean(), "v3_mean": out.iloc[:, 4:].mean()})
cmp["max_abs_diff"] = (v2.iloc[:, 4:] - out.iloc[:, 4:]).abs().max()
print(cmp.round(3))
