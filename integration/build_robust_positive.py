"""A3 + B7 follow-up: robust-positive version of the rebuilt dataset.

Discard policy (features_v2/v3): clean=1, corrupted-and-failed=0, corrupted-but-passed dropped.
Robust-positive policy: label = downstream outcome. clean=1, corrupted-and-failed=0,
corrupted-but-passed=1 (kept). Raw outcomes come from step5_corruption_results.csv
(label 1 = Agent B still passed; all 2,086 rows were executed, label_source=measured).

Features: live extractor (feature_extraction.py) for 10 of the 11 features. cosine_similarity is
left out because MiniLM could not be loaded offline for the 2,086 new rows; on the dev set dropping
it changes AUROC by -0.002 [-0.008, +0.004] (B4 ablation). Output: dataset_v2_robust_positive_483src.csv
"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import feature_extraction as fe
F10 = ["entity_overlap", "length_ratio", "sentence_count_ratio", "section_coverage", "verbatim_copy_rate",
       "trailing_specificity", "constraint_count", "role_pronoun_rate", "novel_api_rate", "function_name_preserved"]
from tasks.all_tasks import ALL_TASKS
ep = {t["id"]: t.get("entry_point", "") for t in ALL_TASKS}
clean = pd.read_csv(ROOT / "final_dataset.csv"); clean = clean[clean.corruption_type == "none"]
corr = pd.read_csv(ROOT / "step5_corruption_results.csv")
rows = pd.concat([clean.assign(entry_point=clean.task_id.map(ep), outcome=1),
                  corr.assign(outcome=corr.label)], ignore_index=True)
def feats(r):
    h, p, e = str(r.handoff), str(r.problem), r.entry_point
    return pd.Series({
        "entity_overlap": fe.compute_entity_overlap(h, p), "length_ratio": fe.compute_length_ratio(h, p),
        "sentence_count_ratio": fe.compute_sentence_count_ratio(h, p), "section_coverage": fe.compute_section_coverage(h, p, e),
        "verbatim_copy_rate": fe.compute_verbatim_copy_rate(h, p), "trailing_specificity": fe.compute_trailing_specificity(h, p),
        "constraint_count": fe.compute_constraint_count(h, p), "role_pronoun_rate": fe.compute_role_pronoun_rate(h, p),
        "novel_api_rate": fe.compute_novel_api_rate(h, p), "function_name_preserved": fe.compute_function_name_preserved(h, p, e)})
X = rows.apply(feats, axis=1)
out = pd.concat([rows[["task_id", "source", "corruption_type", "outcome"]], X], axis=1)
out["label_robust_positive"] = out.outcome.astype(int)
out["in_discard_dataset"] = (out.corruption_type == "none") | (out.outcome == 0)
out.to_csv(ROOT / "dataset_v2_robust_positive_483src.csv", index=False)
print(out.shape, out.label_robust_positive.value_counts().to_dict(), out.in_discard_dataset.sum())
