"""Hidden-Problem Setting (C5): Evaluates iterative handoff refinement when Agent B cannot see the raw problem.

Compares three conditions:
1. no_gate: Agent A produces handoff once; Agent B executes directly.
2. blind_retry: If Stage-1 gate blocks (score < tau), Agent A retries up to 2 times with a generic prompt.
3. shap_hinted_retry: If Stage-1 gate blocks, Agent A retries up to 2 times receiving the worst SHAP feature hint.

Tracks:
- Pass@1
- Number of retries used (0, 1, or 2)
- Total tokens consumed
- Total end-to-end latency
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("TEMP", "C:/tmp"), "matplotlib")

from workstream_c.harness.agents_interface import (
    AGENT_A_SYSTEM_PROMPT,
    AGENT_B_SYSTEM_PROMPT,
    LLMAgentClient,
)
from workstream_c.harness.config import (
    CACHE_DIR,
    DEFAULT_MODEL_A,
    DEFAULT_MODEL_B,
    DEFAULT_TEMP_A,
    DEFAULT_TEMP_B,
    HEADLINE_THRESHOLD_RAW,
    LIVE_SEEDS,
    MANIFEST_DIR,
    RESULTS_DIR,
)
from workstream_c.harness.execution_sandbox import grade_code
from workstream_c.harness.feature_pipeline import SHAP_FEATURE_HINTS, Stage1Classifier
from workstream_c.harness.key_manager import KeyPool, get_key_slice
from workstream_c.harness.task_loader import load_live_test_tasks

HIDDEN_PROBLEM_MANIFEST = MANIFEST_DIR / "manifest_hidden_problem_100.json"

logger = logging.getLogger("HiddenProblem")

BLIND_RETRY_TEMPLATE = """You are Agent A in a coding pipeline. Your previous handoff message was BLOCKED by an automated quality gate because it lacked sufficient clarity or completeness.

Original Problem:
{problem}

Previous Handoff:
{previous_handoff}

Please rewrite the handoff message completely, ensuring that all function signatures, constraints, algorithmic steps, and edge cases are clearly and thoroughly specified. Do not include implementation code.
"""

SHAP_HINTED_RETRY_TEMPLATE = """You are Agent A in a coding pipeline. Your previous handoff message was BLOCKED by an automated quality gate.

Original Problem:
{problem}

Previous Handoff:
{previous_handoff}

Gate Diagnostic Feedback:
{hint}

Please revise your handoff message to address this feedback, ensuring that all requirements, signatures, and edge cases are fully detailed. Do not include implementation code.
"""

FIELDNAMES = [
    "task_id",
    "source",
    "condition",          # "no_gate" | "blind_retry" | "shap_hinted_retry"
    "seed",
    "retries_used",       # 0, 1, 2
    "final_stage1_score",
    "outcome",            # 1 (passed unit tests) | 0 (failed)
    "tokens_prompt",
    "tokens_completion",
    "latency_ms",
    "error_message",
    "initial_stage1_score",
    "initial_decision",
    "triggering_feature",
    "hint_text",
    "retry_history",
]


def load_hidden_problem_tasks(limit: Optional[int] = None) -> List[Dict]:
    """Loads the stratified 100-task manifest for C5 (manifest_hidden_problem_100.json)."""
    with open(HIDDEN_PROBLEM_MANIFEST, "r", encoding="utf-8") as f:
        data = json.load(f)
    manifest_ids = data["tasks"]
    if limit is not None:
        manifest_ids = manifest_ids[:limit]
    live_map = {t["id"]: t for t in load_live_test_tasks()}
    return [live_map[tid] for tid in manifest_ids]


def _seed_initial_main_cache(
    client: LLMAgentClient,
    tasks: List[Dict],
    seed: int,
    model_a: str,
    model_b: str,
) -> int:
    """Loads ONLY initial clean Agent A + Agent B entries for `tasks` from main cache s{seed} (never pilot cache)."""
    main_cache_path = CACHE_DIR / f"llm_cache_s{seed}.json"
    if not main_cache_path.exists():
        return 0
    with open(main_cache_path, "r", encoding="utf-8") as f:
        main_cache = json.load(f)

    added = 0
    for task in tasks:
        prob = task["problem"]
        ep = task["entry_point"]
        pa = f"{AGENT_A_SYSTEM_PROMPT}\n\nProblem:\n{prob}"
        ha = client._cache_key(model_a, pa, DEFAULT_TEMP_A, seed)
        if ha in main_cache and ha not in client.cache:
            client.cache[ha] = main_cache[ha]
            added += 1
        if ha in client.cache:
            ht = client.cache[ha].get("text", "")
            pb = AGENT_B_SYSTEM_PROMPT.format(handoff=ht, entry_point=ep)
            hb = client._cache_key(model_b, pb, DEFAULT_TEMP_B, seed)
            if hb in main_cache and hb not in client.cache:
                client.cache[hb] = main_cache[hb]
                added += 1
    return added


def run_hidden_problem_experiment(
    tasks: List[Dict],
    seeds: List[int],
    output_path: Path,
    dry_run: bool = False,
    threshold: float = HEADLINE_THRESHOLD_RAW,
    max_retries: int = 2,
    model_a: str = DEFAULT_MODEL_A,
    model_b: str = DEFAULT_MODEL_B,
    key_slice: Optional[str] = None,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed_keys = set()
    
    if output_path.exists() and os.path.getsize(output_path) > 0:
        with open(output_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                completed_keys.add((r["task_id"], r["condition"], int(r["seed"])))
        logger.info(f"Resuming: found {len(completed_keys)} trials in {output_path}")
    else:
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()

    keys = get_key_slice(key_slice) if key_slice else None
    key_pool = KeyPool(keys=keys)
    classifier = Stage1Classifier()
    conditions = ["no_gate", "blind_retry", "shap_hinted_retry"]

    clients_by_seed: Dict[int, LLMAgentClient] = {}
    for seed in seeds:
        cache_name = f"llm_cache_c5_dryrun_s{seed}.json" if dry_run else f"llm_cache_c5_main_s{seed}.json"
        c5_cache_path = CACHE_DIR / cache_name
        c = LLMAgentClient(key_pool=key_pool, cache_path=c5_cache_path, dry_run=dry_run)
        if not dry_run:
            added = _seed_initial_main_cache(c, tasks, seed, model_a, model_b)
            if added:
                logger.info(f"Seed {seed}: pre-seeded {added} initial clean A/B entries from llm_cache_s{seed}.json")
        clients_by_seed[seed] = c

    logger.info(f"Running Hidden-Problem Evaluation on {len(tasks)} tasks x {len(seeds)} seeds x {len(conditions)} conditions.")

    for t_idx, task in enumerate(tasks, 1):
        task_id = task["id"]
        source = task.get("source", "unknown")
        entry_point = task["entry_point"]
        problem = task["problem"]
        test_code = task["test_code"]

        for seed in seeds:
            client = clients_by_seed[seed]
            for cond in conditions:
                if (task_id, cond, seed) in completed_keys:
                    continue

                total_p_tokens = 0
                total_c_tokens = 0
                total_latency_ms = 0.0
                retries_used = 0
                retry_history = []

                # Initial plan from Agent A (temperature=0.7, matching C2/C3 no_gate handoff)
                a_res = client.plan_agent_a(
                    problem=problem,
                    model=model_a,
                    temperature=DEFAULT_TEMP_A,
                    seed=seed,
                )
                total_p_tokens += a_res.get("prompt_tokens", 0)
                total_c_tokens += a_res.get("completion_tokens", 0)
                total_latency_ms += a_res.get("latency_ms", 0.0)

                current_handoff = a_res.get("text", "")
                score_res = classifier.score(current_handoff, problem, entry_point=entry_point, threshold=threshold)
                initial_score = score_res["score"]
                initial_decision = "BLOCK" if initial_score < threshold else "PASS"
                initial_feature = score_res.get("worst_feature") or ""
                initial_hint = score_res.get("hint") or ""
                final_score = initial_score

                if cond != "no_gate":
                    while retries_used < max_retries and final_score < threshold:
                        retries_used += 1
                        score_before = final_score
                        trig_feat = score_res.get("worst_feature") or "unknown"
                        hint_txt = score_res.get("hint") or "Provide more explicit constraints and edge cases."
                        if cond == "blind_retry":
                            prompt = BLIND_RETRY_TEMPLATE.format(problem=problem, previous_handoff=current_handoff)
                        else:  # shap_hinted_retry
                            prompt = SHAP_HINTED_RETRY_TEMPLATE.format(problem=problem, previous_handoff=current_handoff, hint=hint_txt)

                        retry_res = client.generate(
                            prompt,
                            model=model_a,
                            temperature=DEFAULT_TEMP_A,
                            seed=seed + retries_used * 100,
                        )
                        total_p_tokens += retry_res.get("prompt_tokens", 0)
                        total_c_tokens += retry_res.get("completion_tokens", 0)
                        total_latency_ms += retry_res.get("latency_ms", 0.0)

                        current_handoff = retry_res.get("text", current_handoff)
                        score_res = classifier.score(current_handoff, problem, entry_point=entry_point, threshold=threshold)
                        final_score = score_res["score"]
                        retry_history.append({
                            "retry": retries_used,
                            "score_before": round(score_before, 4),
                            "score_after": round(final_score, 4),
                            "decision": "PASS" if final_score >= threshold else "BLOCK",
                            "triggering_feature": trig_feat,
                            "hint": hint_txt if cond == "shap_hinted_retry" else "",
                        })

                # Agent B implements code strictly from the final handoff (cannot see raw problem)
                b_res = client.code_agent_b(
                    handoff_or_problem=current_handoff,
                    entry_point=entry_point,
                    model=model_b,
                    temperature=DEFAULT_TEMP_B,
                    seed=seed,
                    is_raw_problem=False,
                )
                total_p_tokens += b_res.get("prompt_tokens", 0)
                total_c_tokens += b_res.get("completion_tokens", 0)
                total_latency_ms += b_res.get("latency_ms", 0.0)

                passed, err_msg, grade_ms = grade_code(
                    code=b_res.get("text", ""),
                    entry_point=entry_point,
                    test_code=test_code,
                    timeout_seconds=5.0,
                )
                total_latency_ms += grade_ms

                row = {
                    "task_id": task_id,
                    "source": source,
                    "condition": cond,
                    "seed": seed,
                    "retries_used": retries_used,
                    "final_stage1_score": round(final_score, 4),
                    "outcome": 1 if passed else 0,
                    "tokens_prompt": total_p_tokens,
                    "tokens_completion": total_c_tokens,
                    "latency_ms": round(total_latency_ms, 2),
                    "error_message": err_msg,
                    "initial_stage1_score": round(initial_score, 4),
                    "initial_decision": initial_decision,
                    "triggering_feature": initial_feature,
                    "hint_text": initial_hint if cond == "shap_hinted_retry" else "",
                    "retry_history": json.dumps(retry_history),
                }

                with open(output_path, "a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                    writer.writerow(row)
                    f.flush()

                completed_keys.add((task_id, cond, seed))
                logger.info(f"[{t_idx}/{len(tasks)}] {task_id} [{cond}] s{seed} -> Retries: {retries_used}, Score: {final_score:.3f}, Pass: {passed}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Workstream C: Hidden-Problem Experiment (C5)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of tasks")
    parser.add_argument("--seeds", type=int, nargs="+", default=LIVE_SEEDS, help="Seeds to evaluate")
    parser.add_argument("--key-slice", type=str, default=None, help="API key slice 'start:end' (e.g. '0:6')")
    parser.add_argument("--dry-run", action="store_true", help="Run without API calls")
    parser.add_argument("--output", type=str, default=str(RESULTS_DIR / "live_results_hidden_problem.csv"))
    args = parser.parse_args()

    tasks = load_hidden_problem_tasks(limit=args.limit)
    run_hidden_problem_experiment(
        tasks=tasks,
        seeds=args.seeds,
        output_path=Path(args.output),
        dry_run=args.dry_run,
        key_slice=args.key_slice,
    )


if __name__ == "__main__":
    main()

