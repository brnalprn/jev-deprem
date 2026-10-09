"""How many human-labelled messages does a small System 1 model need to match the zero-shot LLM?

TF-IDF is fitted on all training texts (unlabelled text is cheap); the classifiers see only N labelled messages.
Balanced class weights: with few labels an unweighted model almost never crosses 0.5 on rare labels, which
understates what small labelled sets can do (unweighted run kept in results/learning_curve_unweighted.json).
"""
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_union

from common import LABELS, RESULTS, load_splits, score

S = load_splits()
tr_x, tr_y = S["train"]
te_x, te_y = S["test"]
vec = make_union(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
    TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
)
X = vec.fit_transform(tr_x)
Xt = vec.transform(te_x)
H2H = S["test_small_idx"][:150]


def fit_predict(rows):
    p = np.zeros((Xt.shape[0], len(LABELS)))
    for j in range(len(LABELS)):
        y = tr_y[rows, j]
        if 0 < y.sum() < len(y):  # a label never seen in the sample stays at probability 0
            clf = LogisticRegression(C=16.0, max_iter=3000, class_weight="balanced")
            p[:, j] = clf.fit(X[rows], y).predict_proba(Xt)[:, 1]
    return p


out = []
for n in (25, 50, 100, 200, 400, 800, 1600, 3200, len(tr_x)):
    seeds = range(3) if n < len(tr_x) else range(1)
    h2h, full = [], []
    for s in seeds:
        rows = np.random.RandomState(100 + s).choice(len(tr_x), n, replace=False)
        p = fit_predict(rows)
        h2h.append(score(p[H2H], te_y[H2H].astype(int))["macro_f1"])
        full.append(score(p, te_y.astype(int))["macro_f1"])
    out.append({"n_labelled": int(n), "macro_f1_h2h": h2h, "macro_f1_full_test": full})
    print(n, f"h2h {np.mean(h2h):.3f}  full {np.mean(full):.3f}", flush=True)
(RESULTS / "learning_curve.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
