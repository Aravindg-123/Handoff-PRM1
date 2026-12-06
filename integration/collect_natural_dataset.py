"""Task 3, data collection: natural (non-synthetic) handoff labels on the 248 dev tasks.

For each dev task (task ids in features_v2.csv; never a live-test task):
  * Agent A (gemini-3.5-flash-lite) is told the function name, with the same prompt addition as
    run_live.py --agent-a-gets-entry-point, and writes 4 handoffs: T=0.7 seeds 42, 43; T=1.0 seeds 44, 45.
  * Agent B (T=0, seed 42) codes from each handoff; graded with execution_sandbox.grade_code.
  * Agent B (T=0, seed 42) also codes once from the raw problem.
Labels (1 = good, 0 = bad, as in features_v3.csv):
  good = the handoff passes; bad = the handoff fails and the raw problem passes.
  Tasks whose raw problem fails are dropped (the handoff cannot be blamed).

Stage 1 (API calls): one worker thread per key from .env, each with its own LLMAgentClient (same prompts and
  429 back-off as the live runner) and its own cache file under cache/. Results are appended to
  integration/natural_raw.jsonl, one line per task; rerunning skips finished tasks.
Stage 2 (--features, no API calls): computes the 11 features with workstream_c/harness/feature_pipeline.py
  (the extractor the live gate uses) and writes integration/natural_dataset.csv.
"""
import argparse, json, logging, queue, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402

from tasks.all_tasks import ALL_TASKS  # noqa: E402
from workstream_c.harness.key_manager import KeyPool, QuotaExhaustedError, get_key_slice  # noqa: E402

RAW = ROOT / "integration" / "natural_raw.jsonl"
OUT = ROOT / "integration" / "natural_dataset.csv"
MODEL = "gemini-3.5-flash-lite"
A_SAMPLES = [(0.7, 42), (0.7, 43), (1.0, 44), (1.0, 45)]
B_TEMP, B_SEED = 0.0, 42
logging.basicConfig(level=logging.WARNING, format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s", datefmt="%H:%M:%S")


def dev_tasks():
    dev_ids = set(pd.read_csv(ROOT / "features_v2.csv").task_id)
    live_ids = set((ROOT / "workstream_c/manifests/manifest_live_test.txt").read_text().split())
    assert not dev_ids & live_ids, f"PROTOCOL VIOLATION: {len(dev_ids & live_ids)} dev tasks are live-test tasks"
    tasks = [t for t in ALL_TASKS if t["id"] in dev_ids]
    assert len(tasks) == len(dev_ids) == 248, (len(tasks), len(dev_ids))
    assert not {t["id"] for t in tasks} & live_ids
    return tasks


def a_problem(task):
    # Identical to run_live.py --agent-a-gets-entry-point
    return (f"{task['problem']}\n\nThe solution must define a function named "
            f"`{task['entry_point']}` (keep this exact name in your handoff).")


def run_task(client, task):
    from workstream_c.harness.execution_sandbox import grade_code
    ep, tests = task["entry_point"], task["test_code"]
    raw = client.code_agent_b(task["problem"], ep, model=MODEL, temperature=B_TEMP, seed=B_SEED, is_raw_problem=True)
    raw_ok, raw_err, _ = grade_code(raw.get("text", ""), ep, tests)
    rows = []
    for temp, seed in A_SAMPLES:
        a = client.plan_agent_a(a_problem(task), model=MODEL, temperature=temp, seed=seed)
        h = a.get("text", "")
        b = client.code_agent_b(h, ep, model=MODEL, temperature=B_TEMP, seed=B_SEED)
        ok, err, _ = grade_code(b.get("text", ""), ep, tests)
        rows.append(dict(temperature=temp, seed=seed, handoff_text=h, b_outcome=int(ok), b_error=err,
                         a_latency_ms=a.get("latency_ms"), b_latency_ms=b.get("latency_ms")))
    return dict(task_id=task["id"], source=task["source"], raw_outcome=int(raw_ok), raw_error=raw_err, handoffs=rows)


def collect(key_slice):
    from workstream_c.harness.agents_interface import LLMAgentClient
    tasks = dev_tasks()
    done = set()
    if RAW.exists():
        done = {json.loads(l)["task_id"] for l in RAW.read_text(encoding="utf-8").splitlines() if l.strip()}
    # Interleave sources (mbpp, humaneval, hand_hard, hand_easy in rotation) so a run cut short by quota
    # still covers every source, instead of finishing one source before starting the next.
    by_src = {}
    for t in tasks:
        if t["id"] not in done:
            by_src.setdefault(t["source"], []).append(t)
    order = [s for s in ["mbpp", "humaneval", "hand_hard", "hand_easy"] if s in by_src] + \
            sorted(s for s in by_src if s not in ["mbpp", "humaneval", "hand_hard", "hand_easy"])
    jobs = queue.Queue()
    while any(by_src.values()):
        for s in order:
            if by_src[s]:
                jobs.put(by_src[s].pop(0))
    keys = get_key_slice(key_slice)
    total = jobs.qsize()
    print(f"{len(done)} tasks done, {total} to run on {len(keys)} keys (~{9 * total} calls)", flush=True)
    lock = threading.Lock(); n = [0]

    def worker(i, key):
        time.sleep(4 * i)  # stagger start-up so the keys do not all fire at once
        client = LLMAgentClient(key_pool=KeyPool(keys=[key]), cache_path=ROOT / "cache" / f"natural_k{i + 1}.json")
        for f in sorted((ROOT / "cache").glob("natural_k*.json")):  # reuse calls cached by any earlier worker
            try:
                client.cache.update(json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                pass
        while True:
            try:
                t = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                rec = run_task(client, t)
            except QuotaExhaustedError:
                print(f"key #{i + 1} out of quota; worker stops", flush=True); jobs.put(t); return
            except Exception as e:
                print(f"key #{i + 1}: {t['id']} failed ({type(e).__name__}: {str(e)[:120]}); rerun to retry", flush=True)
                continue
            with lock:
                with open(RAW, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                n[0] += 1
                if n[0] % 10 == 0 or n[0] == total:
                    print(f"  {n[0]}/{total} tasks", flush=True)

    th = [threading.Thread(target=worker, args=(i, k), daemon=True) for i, k in enumerate(keys)]
    for x in th: x.start()
    for x in th: x.join()
    print(f"finished: {n[0]} new tasks; {jobs.qsize()} left (rerun to resume)", flush=True)


def build_features():
    from workstream_c.harness.feature_pipeline import extract_11_features, FEATURE_COLS_11
    tmap = {t["id"]: t for t in dev_tasks()}
    recs = [json.loads(l) for l in RAW.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = list({r["task_id"]: r for r in recs}.values())
    dropped = [r["task_id"] for r in recs if r["raw_outcome"] == 0]
    rows = []
    for r in recs:
        if r["raw_outcome"] == 0:
            continue
        t = tmap[r["task_id"]]
        for h in r["handoffs"]:
            f = extract_11_features(h["handoff_text"], t["problem"], entry_point=t["entry_point"])
            rows.append(dict(task_id=r["task_id"], source=r["source"], temperature=h["temperature"], seed=h["seed"],
                             handoff_text=h["handoff_text"], b_outcome=h["b_outcome"], raw_outcome=r["raw_outcome"],
                             label=h["b_outcome"], b_error=h["b_error"], **{c: f[c] for c in FEATURE_COLS_11}))
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
    summ = dict(tasks_collected=len(recs), tasks_dropped_raw_fails=len(dropped), tasks_kept=d.task_id.nunique(),
                handoffs=len(d), good=int((d.label == 1).sum()), bad=int((d.label == 0).sum()),
                bad_wrong_name=int(((d.label == 0) & d.b_error.fillna("").str.contains("not found in generated code")).sum()),
                tasks_with_any_bad=int(d[d.label == 0].task_id.nunique()),
                handoff_fails_incl_dropped_tasks=int(sum(1 - h["b_outcome"] for r in recs for h in r["handoffs"])),
                bad_rate_95pct_upper=(3 / len(d)) if (d.label == 0).sum() == 0 else None,  # rule of three when 0 bad
                sources_kept=json.dumps(d.drop_duplicates("task_id").source.value_counts().to_dict()),
                note=f"{len(recs)} of 248 dev tasks collected (stopped at 136 by decision); first 97 in task-list order, the rest interleaved by source")
    (ROOT / "integration/results").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summ]).to_csv(ROOT / "integration/results/natural_gate_dataset_summary.csv", index=False)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", action="store_true", help="stage 2: compute features and write natural_dataset.csv")
    ap.add_argument("--key-slice", default=None)
    ap.add_argument("--limit-check", action="store_true", help="print the task split and exit")
    a = ap.parse_args()
    if a.limit_check:
        ts = dev_tasks(); print(len(ts), pd.Series([t["source"] for t in ts]).value_counts().to_dict())
    elif a.features:
        build_features()
    else:
        collect(a.key_slice)
