"""System 2 baseline: an open LLM reads the message and writes JSON probabilities, with or without thinking first.

usage: python run_llm.py MODEL think|nothink N     (N = how many test_small messages, in fixed order)
Results are appended to a JSONL file, so an interrupted run resumes where it stopped.
"""
import json
import re
import sys
import time
import urllib.request

import numpy as np

from common import DESCRIPTIONS, LABELS, RESULTS, load_splits, save_preds

MODEL, MODE, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
THINK = MODE == "think"
NAME = f"llm_{MODEL.replace(':', '-').replace('.', '_')}_{MODE}"
OUT = RESULTS / f"{NAME}.jsonl"

SYSTEM = (
    "You are a disaster-response triage classifier. Read a Turkish message posted after the 2023 earthquakes in Turkey. "
    "For every label, give the probability (0 to 1) that the label applies. Labels can co-occur. "
    "'Alakasiz' means the message is not an aid request.\nLabels:\n"
    + "\n".join(f"- {label}: {DESCRIPTIONS[label]}" for label in LABELS)
    + "\nAnswer with one JSON object only, mapping every label name above to a number between 0 and 1."
)


def call(text):
    body = {"model": MODEL, "stream": False, "think": THINK,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            "options": {"temperature": 0, "num_ctx": 8192}}
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as r:
        res = json.loads(r.read())
    return res, time.perf_counter() - t0


def parse(content):
    """Best-effort read of the JSON answer. Returns (probabilities, list of schema violations)."""
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        return np.zeros(len(LABELS)), ["no_json"]
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return np.zeros(len(LABELS)), ["bad_json"]
    p, problems = np.zeros(len(LABELS)), []
    for j, label in enumerate(LABELS):
        v = obj.get(label)
        if v is None:
            problems.append("missing_label")
        elif not isinstance(v, (int, float)) or isinstance(v, bool):
            problems.append("not_a_number")
        elif not 0 <= v <= 1:
            problems.append("out_of_range")
            p[j] = min(max(v, 0), 1)
        else:
            p[j] = v
    if set(obj) - set(LABELS):
        problems.append("unknown_label")
    return p, sorted(set(problems))


if __name__ == "__main__":
    S = load_splits()
    te_x = S["test"][0]
    idx = S["test_small_idx"][:N]
    done = {}
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["i"]] = rec
    with OUT.open("a", encoding="utf-8") as f:
        for k, i in enumerate(idx):
            if int(i) in done:
                continue
            res, sec = call(te_x[i])
            msg = res["message"]
            p, problems = parse(msg.get("content", ""))
            rec = {"i": int(i), "p": p.tolist(), "problems": problems, "seconds": sec,
                   "prompt_tokens": res.get("prompt_eval_count"), "output_tokens": res.get("eval_count"),
                   "thinking_chars": len(msg.get("thinking") or ""), "content": msg.get("content", "")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[int(i)] = rec
            print(f"[{NAME}] {k + 1}/{len(idx)} {sec:.1f}s out={rec['output_tokens']} problems={problems}", flush=True)
    recs = [done[int(i)] for i in idx]
    p = np.array([r["p"] for r in recs])
    save_preds(NAME, "test_small", p, idx, float(np.mean([r["seconds"] for r in recs])),
               {"violation_rate": float(np.mean([bool(r["problems"]) for r in recs])),
                "mean_output_tokens": float(np.mean([r["output_tokens"] or 0 for r in recs])),
                "n": len(recs)})
