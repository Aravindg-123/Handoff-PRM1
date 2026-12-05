"""Task 4: does the best offline LLM judge (b06 with_problem prompt) catch natural handoff failures?

Scoring (API calls), with b06_llm_judge.py's with_problem prompt, model and call settings unchanged
(temperature 0, first integer in the reply, capped at 100). One worker thread per key in .env;
results are appended to integration/results/judge_natural_raw.csv and reruns skip finished items.
  --score live_clean      900 clean live handoffs (workstream_c/results/clean_agent_a_handoffs.csv)
  --score natural         the Task 3 natural dataset (integration/natural_dataset.csv)
  --score live_corrupted  900 corrupted live handoffs, regenerated as in gate1_targets_and_name_check.py
Analysis (--analyze, no API calls):
  * cutoff chosen on the dev scores only (results/b06_llm_judge_raw.csv, prompt with_problem): the highest
    cutoff whose false-block rate on clean dev rows is <= 5% (a handoff is blocked when score < cutoff);
  * AUROC with task-bootstrap CI on the live clean handoffs for: any failure, handoff-caused,
    handoff-caused excluding wrong-name (content errors); and on the natural dataset;
  * cascade replay (blocked -> always_fallback outcome, passed -> ungated outcome) for ungated, stage 1
    (recorded), judge only, stage 1 then judge.
Outputs: integration/results/judge_natural_raw.csv, judge_natural_detection.csv, judge_natural_replay.csv,
judge_natural_cutoff.json.
"""
import argparse, json, os, queue, re, sys, threading, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from b06_llm_judge import PROMPTS  # noqa: E402  the exact prompt used offline

RES = ROOT / "integration" / "results"
RAW = RES / "judge_natural_raw.csv"
MODEL = "gemini-3.5-flash-lite"
PROMPT = "with_problem"
NF = "not found in generated code"
NB = 5000


# ------------------------------------------------------------------ inputs
def problems():
    from tasks.all_tasks import ALL_TASKS
    return {t["id"]: t for t in ALL_TASKS}


def live_frame():
    L = pd.read_csv(ROOT / "workstream_c/results/live_results_main.csv")
    L["cond"] = np.where(L.handoff_type == "clean", "clean", "corrupted")
    k = ["task_id", "seed", "cond"]
    a = lambda arm, col: L[L.arm == arm].set_index(k)[col]
    P = pd.DataFrame({"ung": a("ungated", "outcome"), "afb": a("always_fallback", "outcome"),
                      "s1_dec": a("stage1_only", "decision"), "s1_score": a("stage1_only", "stage1_score"),
                      "type": a("ungated", "handoff_type"), "source": a("ungated", "source"),
                      "err": a("ungated", "error_message")}).reset_index()
    P["handoff_caused"] = (P.ung == 0) & (P.afb == 1)
    P["name_err"] = P.err.fillna("").str.contains(NF)
    return P


def items(which):
    T = problems()
    if which == "natural":
        d = pd.read_csv(ROOT / "integration/natural_dataset.csv")
        return [(f"natural|{r.task_id}|{r.temperature}|{r.seed}", r.handoff_text, T[r.task_id]["problem"]) for r in d.itertuples()]
    clean = pd.read_csv(ROOT / "workstream_c/results/clean_agent_a_handoffs.csv").set_index(["task_id", "seed"]).handoff_text
    P = live_frame()
    if which == "live_clean":
        P = P[P.cond == "clean"]
        return [(f"live_clean|{r.task_id}|{r.seed}", clean[(r.task_id, r.seed)], T[r.task_id]["problem"]) for r in P.itertuples()]
    from workstream_c.run_live import CORRUPTION_CHOICES  # regenerate exactly as gate1_targets_and_name_check.py
    fn = dict(CORRUPTION_CHOICES)
    P = P[P.cond == "corrupted"]
    return [(f"live_corrupted|{r.task_id}|{r.seed}", fn[r.type](clean[(r.task_id, r.seed)], T[r.task_id]["entry_point"]),
             T[r.task_id]["problem"]) for r in P.itertuples()]


# ------------------------------------------------------------------ scoring (same call as b06_llm_judge.py)
def score(which, key_slice):
    from google import genai
    from google.genai import types
    from workstream_c.harness.key_manager import get_key_slice
    its = items(which)
    done = set(pd.read_csv(RAW).item_id) if RAW.exists() else set()
    jobs = queue.Queue()
    for it in its:
        if it[0] not in done:
            jobs.put(it)
    keys = get_key_slice(key_slice)
    total = jobs.qsize(); print(f"{which}: {len(its)} items, {total} to score on {len(keys)} keys", flush=True)
    lock = threading.Lock(); n = [0]; min_interval = 60.0 / 12

    def worker(k, key):
        time.sleep(4 * k)  # stagger start-up
        client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=120_000)); last = 0.0; strikes = 0
        while True:
            try:
                iid, h, p = jobs.get_nowait()
            except queue.Empty:
                return
            for attempt in range(10):
                w = min_interval - (time.monotonic() - last)
                if w > 0: time.sleep(w)
                last = time.monotonic(); t0 = time.perf_counter()
                try:
                    resp = client.models.generate_content(model=MODEL, contents=PROMPTS[PROMPT].format(handoff=h, problem=p),
                                                          config=types.GenerateContentConfig(temperature=0))
                    strikes = 0; break
                except Exception as e:
                    msg = str(e)
                    if "PerDay" in msg or "per day" in msg.lower() or strikes >= 8:
                        print(f"key #{k + 1}: daily quota or repeated 429s; worker stops", flush=True)
                        jobs.put((iid, h, p)); return
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg or "UNAVAILABLE" in msg:
                        strikes += "429" in msg or "RESOURCE_EXHAUSTED" in msg
                        time.sleep(min(60, 5 * 2 ** min(attempt, 4))); continue
                    print(f"key #{k + 1}: error on {iid}: {msg[:120]}", flush=True); time.sleep(min(30, 2 ** attempt))
            else:
                print(f"giving up on {iid} (rerun to retry)", flush=True); continue
            ms = (time.perf_counter() - t0) * 1e3
            m = re.search(r"\d+", resp.text or ""); s = min(100, int(m.group())) if m else None
            with lock:
                pd.DataFrame([dict(item_id=iid, set=which, model=MODEL, prompt=PROMPT, score=s, latency_ms=ms)]).to_csv(
                    RAW, mode="a", header=not RAW.exists(), index=False)
                n[0] += 1
                if n[0] % 100 == 0 or n[0] == total:
                    print(f"  {n[0]}/{total}", flush=True)

    th = [threading.Thread(target=worker, args=(i, k), daemon=True) for i, k in enumerate(keys)]
    for t in th: t.start()
    for t in th: t.join()
    print(f"{which}: finished {n[0]}/{total}; {jobs.qsize()} left (rerun to resume)", flush=True)


# ------------------------------------------------------------------ analysis
def dev_cutoff():
    from common.data import load_v2
    d, _ = load_v2()
    r = pd.read_csv(ROOT / "results/b06_llm_judge_raw.csv").query("prompt == @PROMPT")
    s = r.set_index("row_id").score.reindex(d.index)
    clean = s[d.label == 1]
    best = None
    for c in range(0, 102):
        fbr = float((clean < c).mean())
        if fbr <= 0.05:
            best = (c, fbr, float((s[d.label == 0] < c).mean()))
    c, fbr, det = best
    out = dict(rule="highest cutoff with clean-dev false-block rate <= 5% (block if score < cutoff)",
               cutoff=c, dev_clean_false_block=fbr, dev_corrupted_detection=det, dev_rows=int(s.notna().sum()))
    json.dump(out, open(RES / "judge_natural_cutoff.json", "w"), indent=1)
    return out


def task_ci(df, s):
    from common.stats_utils import auc, task_bootstrap
    lo, hi, _, pt = task_bootstrap(df.reset_index(drop=True), np.asarray(s), auc, n_boot=NB)
    return pt, lo, hi


def analyze():
    cut = dev_cutoff(); print("cutoff:", cut)
    R = pd.read_csv(RAW).drop_duplicates("item_id", keep="first")
    sc = R.set_index("item_id").score
    lat = R.groupby("set").latency_ms.median()
    P = live_frame()
    P["iid"] = [f"live_{c}|{t}|{s}" for c, t, s in zip(P.cond, P.task_id, P.seed)]
    P["j"] = sc.reindex(P.iid).values
    det = []
    c = P[P.cond == "clean"].copy()
    missing = int(c.j.isna().sum())
    tg = [("any failure", c.assign(label=c.ung.astype(int))),
          ("handoff-caused", c.assign(label=1 - c.handoff_caused.astype(int)))]
    e = c[~(c.handoff_caused & c.name_err)]
    tg.append(("handoff-caused excl. wrong-name (content errors)", e.assign(label=1 - e.handoff_caused.astype(int))))
    for tgt, dd in tg:
        dd = dd[dd.j.notna()]
        for name, col in [("LLM judge (with_problem)", "j"), ("deployed PRM (recorded stage1_score)", "s1_score")]:
            pt, lo, hi = task_ci(dd, dd[col].values)
            det.append(dict(set="live clean", target=tgt, scorer=name, n=len(dd), positives_bad=int((dd.label == 0).sum()),
                            auroc=pt, lo=lo, hi=hi))
    if (RES.parent / "natural_dataset.csv").exists():
        N = pd.read_csv(RES.parent / "natural_dataset.csv")
        N["j"] = sc.reindex([f"natural|{t}|{T}|{s}" for t, T, s in zip(N.task_id, N.temperature, N.seed)]).values
        N = N[N.j.notna()]
        if len(N) and N.label.nunique() == 2:
            pt, lo, hi = task_ci(N, N.j.values)
            det.append(dict(set="natural dev (Task 3)", target="handoff-caused (Agent A told the name)",
                            scorer="LLM judge (with_problem)", n=len(N), positives_bad=int((N.label == 0).sum()), auroc=pt, lo=lo, hi=hi))
    det = pd.DataFrame(det)
    det["median_latency_ms"] = det.set.map({"live clean": lat.get("live_clean"), "natural dev (Task 3)": lat.get("natural")})
    det.to_csv(RES / "judge_natural_detection.csv", index=False)
    pd.set_option("display.width", 220); print(det.round(3).to_string())
    print("median judge latency per call (ms):", lat.round(0).to_dict(), "| clean items missing a score:", missing)

    # ---- cascade replay
    jb = (P.j < cut["cutoff"]).fillna(False).values  # an unscored or unparsable item is not blocked
    s1b = (P.s1_dec == "BLOCK").values
    gates = {"ungated": np.zeros(len(P), bool), "stage 1 only (recorded)": s1b, "judge only": jb,
             "stage 1 then judge": s1b | jb, "always fallback": np.ones(len(P), bool)}
    tasks = P.task_id.values; ut = np.unique(tasks); tix = {t: np.where(tasks == t)[0] for t in ut}
    rng = np.random.RandomState(42)
    rows = []
    for cond in ["clean", "corrupted"]:
        m = (P.cond == cond).values & (P.j.notna().values if cond == "corrupted" else np.ones(len(P), bool))
        if cond == "corrupted" and P[P.cond == "corrupted"].j.notna().sum() == 0:
            continue
        mi = np.where(m)[0]; mt = tasks[mi]; mut = np.unique(mt); mix = {t: mi[mt == t] for t in mut}
        boots = [np.concatenate([mix[t] for t in rng.choice(mut, len(mut))]) for _ in range(NB)]
        for name, b in gates.items():
            out = np.where(b, P.afb, P.ung).astype(float); d = out - P.ung.values
            v = [d[i].mean() for i in boots]
            hc = m & P.handoff_caused.values; ce = hc & ~P.name_err.values
            rows.append(dict(cond=cond, gate=name, n=int(m.sum()), pass1=out[m].mean(), delta_vs_ungated_pp=100 * d[m].mean(),
                             lo_pp=100 * np.percentile(v, 2.5), hi_pp=100 * np.percentile(v, 97.5), block_rate=b[m].mean(),
                             caught_handoff_caused=b[hc].mean() if hc.any() else np.nan,
                             caught_content_errors=b[ce].mean() if ce.any() else np.nan))
    rp = pd.DataFrame(rows); rp.to_csv(RES / "judge_natural_replay.csv", index=False); print(rp.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", choices=["live_clean", "natural", "live_corrupted"])
    ap.add_argument("--key-slice", default=None)
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.score:
        score(a.score, a.key_slice)
    if a.analyze:
        analyze()
