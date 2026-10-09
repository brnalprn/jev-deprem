"""A stronger System 2 baseline: the same open LLM with a Turkish instruction and worked examples (few-shot).

The examples are training messages, one per label (a message carrying only that label) plus one message with two
labels; they are chosen by a fixed random seed among messages of 40-200 characters, before any test message is seen.
Nothing is tuned on the test split. The answers are scored on the same 150 test messages as the zero-shot run.

usage: python run_llm_fewshot.py qwen3:8b 150
Results are appended to a JSONL file, so an interrupted run resumes where it stopped.
"""
import json
import sys
import time
import urllib.request

import numpy as np

from common import DESCRIPTIONS_TR, LABELS, RESULTS, load_splits, save_preds

MODEL, N = sys.argv[1], int(sys.argv[2])
NAME = f"llm_{MODEL.replace(':', '-').replace('.', '_')}_fewshot"
OUT = RESULTS / f"{NAME}.jsonl"
PAIR = ("Enkaz Kaldirma", "Arama Ekipmani")  # the most frequent two-label request

SYSTEM = (
    "Sen bir afet triyaj sınıflandırıcısısın. 2023 Türkiye depremlerinden sonra paylaşılan Türkçe bir mesajı oku. "
    "Her etiket için mesaja uyma olasılığını 0 ile 1 arasında ver. Bir mesaj birden çok etiket taşıyabilir. "
    "'Alakasiz', mesajın bir yardım talebi olmadığı anlamına gelir.\nEtiketler:\n"
    + "\n".join(f"- {label}: {DESCRIPTIONS_TR[label]}" for label in LABELS)
    + "\nYalnızca bir JSON nesnesiyle cevap ver; yukarıdaki her etiket adını 0 ile 1 arasında bir sayıya eşle."
)


def examples(tr_x, tr_y, seed=0):
    rng = np.random.default_rng(seed)
    ok = np.array([40 <= len(t) <= 200 for t in tr_x])
    picks = []
    for j, _ in enumerate(LABELS):
        only = np.where(ok & (tr_y[:, j] == 1) & (tr_y.sum(1) == 1))[0]
        picks.append(int(rng.choice(only)))
    a, b = LABELS.index(PAIR[0]), LABELS.index(PAIR[1])
    both = np.where(ok & (tr_y[:, a] == 1) & (tr_y[:, b] == 1) & (tr_y.sum(1) == 2))[0]
    picks.append(int(rng.choice(both)))
    return [(tr_x[i], {label: float(tr_y[i, j]) for j, label in enumerate(LABELS)}) for i in picks]


def call(messages):
    body = {"model": MODEL, "stream": False, "think": False, "messages": messages,
            "options": {"temperature": 0, "num_ctx": 8192}}
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as r:
        res = json.loads(r.read())
    return res, time.perf_counter() - t0


if __name__ == "__main__":
    sys.argv = [sys.argv[0], MODEL, "nothink", str(N)]  # run_llm reads its own arguments on import
    from run_llm import parse
    S = load_splits()
    shots = examples(*S["train"])
    prefix = [{"role": "system", "content": SYSTEM}]
    for text, ans in shots:
        prefix += [{"role": "user", "content": text}, {"role": "assistant", "content": json.dumps(ans)}]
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
            res, sec = call(prefix + [{"role": "user", "content": te_x[i]}])
            msg = res["message"]
            p, problems = parse(msg.get("content", ""))
            rec = {"i": int(i), "p": p.tolist(), "problems": problems, "seconds": sec,
                   "prompt_tokens": res.get("prompt_eval_count"), "output_tokens": res.get("eval_count"),
                   "content": msg.get("content", "")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[int(i)] = rec
            print(f"[{NAME}] {k + 1}/{len(idx)} {sec:.1f}s prompt={rec['prompt_tokens']} problems={problems}", flush=True)
    recs = [done[int(i)] for i in idx]
    p = np.array([r["p"] for r in recs])
    save_preds(NAME, "test_small", p, idx, float(np.mean([r["seconds"] for r in recs])),
               {"violation_rate": float(np.mean([bool(r["problems"]) for r in recs])),
                "mean_output_tokens": float(np.mean([r["output_tokens"] or 0 for r in recs])),
                "n": len(recs), "n_examples": len(shots)})
