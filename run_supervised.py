"""Supervised System 1 baselines: TF-IDF + logistic regression, and the 2023 deprem-ml BERT that ran in the field."""
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_union
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import LABELS, load_splits, save_preds

torch.set_num_threads(14)
S = load_splits()
tr_x, tr_y = S["train"]
va_x, va_y = S["val"]
te_x, te_y = S["test"]
test_idx = np.arange(len(te_x))


def per_message_latency(predict, texts, n):
    t0 = time.perf_counter()
    for t in texts[:n]:
        predict([t])
    return (time.perf_counter() - t0) / n


def tfidf_lr():
    vec = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    )
    X, Xv = vec.fit_transform(tr_x), None
    Xv = vec.transform(va_x)
    best = None
    for C in (1.0, 4.0, 16.0):  # pick C on the validation split only
        clfs = [LogisticRegression(C=C, max_iter=3000).fit(X, tr_y[:, j]) for j in range(len(LABELS))]
        pv = np.stack([c.predict_proba(Xv)[:, 1] for c in clfs], 1)
        f1 = f1_score(va_y, (pv >= 0.5).astype(int), average="macro", zero_division=0)
        print(f"  tfidf C={C}: val macro-F1 {f1:.3f}")
        if best is None or f1 > best[0]:
            best = (f1, C, clfs, pv)
    _, C, clfs, pv = best

    def predict(texts):
        Z = vec.transform(texts)
        return np.stack([c.predict_proba(Z)[:, 1] for c in clfs], 1)

    lat = per_message_latency(predict, te_x, 200)
    save_preds("tfidf_lr", "val", pv, np.arange(len(va_x)), lat, {"C": C})
    save_preds("tfidf_lr", "test", predict(te_x), test_idx, lat, {"C": C})
    print(f"tfidf_lr done: C={C}, {lat * 1000:.2f} ms/msg")


def deprem_bert_2023():
    name = "deprem-ml/deprem_bert_128k_v13_beta"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    by_name = {v: int(k) for k, v in model.config.id2label.items()}
    cols = [by_name[label] for label in LABELS]

    @torch.no_grad()
    def predict(texts, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, max_length=128, padding=True, return_tensors="pt")
            out.append(torch.sigmoid(model(**enc).logits)[:, cols].numpy())
        return np.concatenate(out)

    lat = per_message_latency(predict, te_x, 50)
    t0 = time.perf_counter()
    p = predict(te_x)
    batched = (time.perf_counter() - t0) / len(te_x)
    save_preds("deprem_bert_2023", "test", p, test_idx, lat, {"batched_seconds_per_msg": batched})
    print(f"deprem_bert_2023 done: {lat * 1000:.1f} ms/msg single, {batched * 1000:.1f} ms/msg batched")


if __name__ == "__main__":
    tfidf_lr()
    deprem_bert_2023()
