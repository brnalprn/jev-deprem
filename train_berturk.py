"""Our own BERTurk classifier, trained only on the training split.

Same base model as the 2023 deprem-ml BERT (dbmdz/bert-base-turkish-128k-uncased), so the comparison with it is fair
and no test message can leak into training. Weights are saved outside OneDrive (about 740 MB).
usage: python train_berturk.py speed | train
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import LABELS, RESULTS, load_splits

BASE = "dbmdz/bert-base-turkish-128k-uncased"
MODEL_DIR = Path.home() / "jev-deprem-models" / "berturk_deprem"
MAX_LEN, BATCH, EPOCHS, LR, SEED = 128, 32, 3, 5e-5, 0

torch.set_num_threads(14)
torch.manual_seed(SEED)
S = load_splits()
tok = AutoTokenizer.from_pretrained(BASE)


def batches(texts, labels=None, shuffle=False, rng=None):
    """Length-bucketed batches so padding stays small on CPU."""
    lens = [len(t) for t in texts]
    order = np.argsort(lens)
    chunks = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
    if shuffle:
        rng.shuffle(chunks)
    for idx in chunks:
        enc = tok([texts[i] for i in idx], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        yield idx, enc, None if labels is None else torch.tensor(labels[idx], dtype=torch.float32)


@torch.no_grad()
def predict(model, texts):
    model.eval()
    out = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    for idx, enc, _ in batches(texts):
        out[idx] = torch.sigmoid(model(**enc).logits).numpy()
    return out


def macro_f1(p, y, th=0.5):
    keep = y.sum(0) > 0
    return f1_score(y[:, keep], (p >= th).astype(int)[:, keep], average="macro", zero_division=0)


def new_model():
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(LABELS), problem_type="multi_label_classification")
    model.get_input_embeddings().weight.requires_grad_(False)  # the 128k-word table stays fixed: faster on CPU
    return model


def train():
    tr_x, tr_y = S["train"]
    va_x, va_y = S["val"]
    model = new_model()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(tr_x) / BATCH))
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    rng = np.random.RandomState(SEED)
    best, t0, step = None, time.time(), 0
    for epoch in range(EPOCHS):
        model.train()
        for _, enc, y in batches(tr_x, tr_y, shuffle=True, rng=rng):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(**enc).logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0:
                print(f"epoch {epoch + 1} step {step}/{steps} loss {loss.item():.4f} {(time.time() - t0) / 60:.1f} min",
                      flush=True)
        pv = predict(model, va_x)
        f1 = macro_f1(pv, va_y)
        print(f"epoch {epoch + 1}: validation macro-F1 {f1:.3f}", flush=True)
        if best is None or f1 > best[0]:
            best = (f1, epoch + 1, {k: v.detach().clone() for k, v in model.state_dict().items()}, pv)
    f1, epoch, state, pv = best
    model.load_state_dict(state)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tok.save_pretrained(MODEL_DIR)
    # per-label thresholds on validation only
    th = np.full(len(LABELS), 0.5)
    for j in range(len(LABELS)):
        th[j] = max(np.linspace(0.05, 0.95, 19),
                    key=lambda t: f1_score(va_y[:, j], (pv[:, j] >= t).astype(int), zero_division=0))
    te_x = S["test"][0]
    t1 = time.perf_counter()
    for t in te_x[:50]:
        predict(model, [t])
    single = (time.perf_counter() - t1) / 50
    pt = predict(model, te_x)
    np.savez(RESULTS / "preds_berturk_own_test.npz", p=pt, idx=np.arange(len(te_x)), th=th)
    np.savez(RESULTS / "preds_berturk_own_val.npz", p=pv, idx=np.arange(len(va_x)), th=th)
    timing_path = RESULTS / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8"))
    timing["berturk_own/test"] = {"seconds_per_msg": single, "best_epoch": epoch, "val_macro_f1": f1}
    timing_path.write_text(json.dumps(timing, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"done: best epoch {epoch}, val macro-F1 {f1:.3f}, {single * 1000:.0f} ms/msg, model in {MODEL_DIR}")


if __name__ == "__main__":
    if sys.argv[1] == "speed":
        tr_x, tr_y = S["train"]
        model = new_model()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
        rng = np.random.RandomState(SEED)
        gen = batches(tr_x, tr_y, shuffle=True, rng=rng)
        t0 = time.time()
        for i in range(3):
            _, enc, y = next(gen)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(**enc).logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        per = (time.time() - t0) / 3
        n = EPOCHS * int(np.ceil(len(tr_x) / BATCH))
        print(f"{per:.1f} s/step, {n} steps, estimate {per * n / 60:.0f} min")
    else:
        train()
