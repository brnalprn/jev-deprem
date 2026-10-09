"""Open Jev-style System 1 model: Laya-multilingual (mmBERT encoder + typed decision head), used zero-shot.

usage: python run_laya.py speed | select | test [small|full]
"""
import json
import sys
import time

import numpy as np
import torch
from huggingface_hub import snapshot_download

from common import DESCRIPTIONS, DESCRIPTIONS_TR, LABELS, RESULTS, ROOT, load_splits, save_preds

sys.path.insert(0, str(ROOT / "vendor" / "laya"))
from rl_agent_api import RLAgent  # noqa: E402  vendored from convaiinnovations/laya (Apache-2.0), read before use
from rl_common import QTYPES, build_sequence, predict_items  # noqa: E402

torch.set_num_threads(14)
CPU = torch.device("cpu")


VARIANTS = ("noul_en", "choice_en", "noul_tr", "choice_tr")


def questions(variant):
    """Typed questions, one per label. The English definitions are the ones the LLM sees."""
    kind, lang = variant.split("_")
    qs = {}
    for label in LABELS:
        if lang == "en":
            ins, no, yes = f"Does this earthquake message say that {DESCRIPTIONS[label]}?", "no", "yes"
        else:
            ins, no, yes = f"Bu deprem mesajında şu durum var mı: {DESCRIPTIONS_TR[label]}?", "hayır", "evet"
        if kind == "noul":
            qs[label] = {"type": "noul", "instructions": ins}
        else:  # README workaround for weak noul answers: a two-option choice with neutral keys
            qs[label] = {"type": "choice", "instructions": ins, "criteria": {"A": no, "B": yes}}
    return qs


def load_agent():
    return RLAgent(snapshot_download("convaiinnovations/laya-multilingual"), device="cpu")


def run(agent, texts, variant, progress=""):
    qs = {k: RLAgent._to_internal(v) for k, v in questions(variant).items()}
    items = []
    for t in texts:
        for label in LABELS:
            ids, markers = build_sequence(agent.tok, t, qs[label], agent.cfg["max_len"], agent.cfg["head_max_len"])
            items.append({"ids": ids, "markers": markers, "qtype": QTYPES[qs[label]["t"]], "target": [0.0, 0.0],
                          "label": -1, "episode": 0, "ep_step": 0, "ep_len": 1, "src": "exp"})
    out = predict_items(agent.model, items, pad_id=agent.tok.pad_token_id, device=CPU, max_tokens=8192,
                        use_amp=False, progress=progress)
    agent.model.eval()
    logits = np.stack([o["logits"] for o in out]).reshape(len(texts), len(LABELS), 2)
    act = np.stack([o["act"][0] for o in out]).reshape(len(texts), len(LABELS))
    z = logits - logits.max(-1, keepdims=True)
    p = np.exp(z)[..., 1] / np.exp(z).sum(-1)  # option 1 is "true" (noul) or "B: yes" (choice)
    return p, logits, act


def single_latency(agent, texts, variant, n=30):
    qs = questions(variant)
    t0 = time.perf_counter()
    for t in texts[:n]:
        agent.system_one(t, qs)
    return (time.perf_counter() - t0) / n


if __name__ == "__main__":
    mode = sys.argv[1]
    S = load_splits()
    agent = load_agent()
    if mode == "speed":
        te_x = S["test"][0]
        print(f"single message, 11 questions: {single_latency(agent, te_x, 'noul_en', 10) * 1000:.0f} ms")
        t0 = time.perf_counter()
        run(agent, te_x[:40], "noul_en")
        print(f"batched: {(time.perf_counter() - t0) / 40 * 1000:.0f} ms/msg")
    elif mode == "select":  # choose the question variant on validation data, never on test
        from sklearn.metrics import roc_auc_score
        va_x, va_y = S["val"]
        pick = np.sort(np.random.RandomState(7).choice(len(va_x), 100, replace=False))
        res = {}
        for variant in VARIANTS:
            p, logits, act = run(agent, [va_x[i] for i in pick], variant, progress=variant)
            y = va_y[pick]
            aucs = [roc_auc_score(y[:, j], p[:, j]) for j in range(len(LABELS)) if 0 < y[:, j].sum() < len(y)]
            res[variant] = float(np.mean(aucs))
            np.savez(RESULTS / f"laya_val_{variant}.npz", p=p, logits=logits, act=act, idx=pick)
            print(f"{variant}: val macro-AUROC {res[variant]:.3f}, mean P(yes) {p.mean():.3f}")
        (RESULTS / "laya_variant.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif mode == "test":
        res = json.loads((RESULTS / "laya_variant.json").read_text(encoding="utf-8"))
        variant = max(res, key=res.get)
        te_x = S["test"][0]
        idx = S["test_small_idx"] if sys.argv[2] == "small" else np.arange(len(te_x))
        lat = single_latency(agent, te_x, variant)
        t0 = time.perf_counter()
        p, logits, act = run(agent, [te_x[i] for i in idx], variant, progress="test")
        batched = (time.perf_counter() - t0) / len(idx)
        split = "test_small" if sys.argv[2] == "small" else "test"
        np.savez(RESULTS / f"laya_{split}_raw.npz", logits=logits, act=act, idx=idx)
        save_preds("laya_zeroshot", split, p, idx, lat, {"batched_seconds_per_msg": batched, "variant": variant})
        print(f"laya {variant} on {split}: {lat * 1000:.0f} ms/msg single, {batched * 1000:.0f} ms/msg batched")
