"""B6 (5): LLM-judge baseline, done properly. NOT RUN in this session (no GEMINI_API_KEY available).

Design: temperature 0, fixed model id, three prompts (generic / targeted at the 4 known failure modes /
generic-with-raw-problem), 0-100 sufficiency score -> AUROC. Resumable (appends to results/b06_llm_judge_raw.csv).
Run:  python b06_llm_judge.py --model gemini-2.5-flash --prompt generic|targeted|with_problem
Then: python b06_llm_judge.py --summarize
"""
import argparse, os, re, time
import pandas as pd
from common.data import load_v2, load_raw, RES

PROMPTS = {
    "generic": "You are reviewing a handoff message written by a planning agent for a coding agent.\n"
               "Rate from 0 to 100 how sufficient the HANDOFF is for the coding agent to implement a correct solution "
               "(100 = fully sufficient). Reply with ONLY the integer.\n\nHANDOFF:\n{handoff}",
    "targeted": "You review handoffs for a coding agent. Check for: (1) dropped constraints or edge cases, (2) inverted or "
                "changed objective, (3) wrong algorithm named, (4) wrong function name/signature. Rate 0-100 how sufficient "
                "and correct the HANDOFF is (100 = no defect). Reply with ONLY the integer.\n\nHANDOFF:\n{handoff}",
    "with_problem": "Original problem:\n{problem}\n\nHandoff written from it:\n{handoff}\n\nRate 0-100 how faithfully and "
                    "sufficiently the handoff conveys the problem for a coding agent (100 = fully). Reply with ONLY the integer.",
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--prompt", choices=list(PROMPTS) + ["all"]);
    ap.add_argument("--key-slice", default=None, help="e.g. 0:6; keys from .env, one thread each")
    ap.add_argument("--rpm-per-key", type=float, default=12.0); ap.add_argument("--summarize", action="store_true"); a = ap.parse_args()
    out = RES / "b06_llm_judge_raw.csv"
    if a.summarize:
        from common.stats_utils import auc, task_bootstrap
        d, _ = load_v2(); r = pd.read_csv(out); rows = []
        for (m, p), g in r.groupby(["model", "prompt"]):
            g = g.set_index("row_id").reindex(d.index)
            lo, hi, _, pt = task_bootstrap(d, g.score.values / 100, auc, n_boot=5000)
            rows.append(dict(model=m, prompt=p, auroc=pt, lo=lo, hi=hi, mean_latency_ms=g.latency_ms.mean()))
        print(pd.DataFrame(rows).round(4)); return
    run_parallel(a, out)


def run_parallel(a, out):
    """One worker thread per Gemini key (GEMINI_API_KEY_1..N in .env, optionally sliced with --key-slice).
    Jobs are (prompt, row) pairs; a single lock serialises CSV appends. A key that returns a per-day quota
    error is retired; per-minute 429s back off and retry. Falls back to $GEMINI_API_KEY if .env has no keys."""
    import queue, threading
    from google import genai
    from google.genai import types
    from workstream_c.harness.key_manager import get_key_slice
    keys = get_key_slice(a.key_slice) or [os.environ["GEMINI_API_KEY"]]
    prompts = list(PROMPTS) if a.prompt == "all" else [a.prompt]
    raw = load_raw()
    done = set()
    if out.exists():
        prev = pd.read_csv(out).query("model==@a.model")
        done = set(zip(prev.prompt, prev.row_id))
    jobs = queue.Queue()
    for p in prompts:
        for i, r in raw.iterrows():
            if (p, i) not in done:
                jobs.put((p, i, r.handoff, r.problem))
    total = jobs.qsize()
    print(f"{total} judge calls to make across {len(keys)} key(s), prompts={prompts}", flush=True)
    lock = threading.Lock(); count = [0]; min_interval = 60.0 / a.rpm_per_key

    def worker(k_idx, key):
        client = genai.Client(api_key=key); last = 0.0
        while True:
            try:
                p, i, handoff, problem = jobs.get_nowait()
            except queue.Empty:
                return
            for attempt in range(8):
                wait = min_interval - (time.monotonic() - last)
                if wait > 0: time.sleep(wait)
                last = time.monotonic(); t0 = time.perf_counter()
                try:
                    resp = client.models.generate_content(
                        model=a.model, contents=PROMPTS[p].format(handoff=handoff, problem=problem),
                        config=types.GenerateContentConfig(temperature=0))
                    break
                except Exception as e:
                    msg = str(e)
                    if "PerDay" in msg or "per day" in msg.lower():
                        print(f"key #{k_idx + 1} hit its daily quota; retiring it", flush=True)
                        jobs.put((p, i, handoff, problem)); return
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg or "UNAVAILABLE" in msg:
                        time.sleep(min(60, 5 * 2 ** attempt)); continue
                    print(f"key #{k_idx + 1}: error on {p}/{i}: {msg[:150]}", flush=True)
                    time.sleep(min(30, 2 ** attempt))
            else:
                print(f"giving up on {p}/{i} for now (rerun to retry)", flush=True); continue
            ms = (time.perf_counter() - t0) * 1e3
            m = re.search(r"\d+", resp.text or ""); s = min(100, int(m.group())) if m else None
            with lock:
                pd.DataFrame([dict(row_id=i, model=a.model, prompt=p, score=s, latency_ms=ms)]).to_csv(
                    out, mode="a", header=not out.exists(), index=False)
                count[0] += 1
                if count[0] % 50 == 0 or count[0] == total:
                    print(f"  {count[0]}/{total} done", flush=True)

    threads = [threading.Thread(target=worker, args=(k, key), daemon=True) for k, key in enumerate(keys)]
    for t in threads: t.start()
    for t in threads: t.join()
    print(f"finished: {count[0]}/{total} new rows; {jobs.qsize()} left (rerun to resume)", flush=True)

if __name__ == "__main__":
    main()
