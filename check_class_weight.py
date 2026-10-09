"""Balanced vs unweighted class weights for the TF-IDF model (C=16): macro-F1, ECE and missed rescue requests.

The main TF-IDF model has no class weights; the learning-curve experiment (run_learning_curve.py) uses balanced ones.
    python check_class_weight.py   -> results/tfidf_class_weight.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_union

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))
from common import LABELS, ece, load_splits  # noqa: E402
import evaluate_policy as EP  # noqa: E402

S = load_splits()
tr_x, tr_y = S["train"]
va_x, va_y = S["val"]
te_x, te_y = S["test"]
vec = make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                 TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True))
X, Xv, Xt = vec.fit_transform(tr_x), vec.transform(va_x), vec.transform(te_x)
out = {}
for cw in (None, "balanced"):
    clfs = [LogisticRegression(C=16.0, max_iter=3000, class_weight=cw).fit(X, tr_y[:, j]) for j in range(len(LABELS))]
    pv = np.stack([c.predict_proba(Xv)[:, 1] for c in clfs], 1)
    pt = np.stack([c.predict_proba(Xt)[:, 1] for c in clfs], 1)
    res = {}
    for name, th in (("0.5", np.full(len(LABELS), 0.5)), ("cost", EP.THRESHOLDS)):
        pred, pred_v = EP.labels_matrix(pt, th), EP.labels_matrix(pv, th)
        res[name] = {"val_macro": f1_score(va_y, pred_v, average="macro", zero_division=0),
                     "test_macro": f1_score(te_y, pred, average="macro", zero_division=0),
                     "missed_rescue": int(((te_y[:, EP.RESCUE] == 1) & (pred[:, EP.RESCUE] == 0)).sum()),
                     "rescue_precision": float((pred[:, EP.RESCUE] & te_y[:, EP.RESCUE]).sum()
                                               / max(pred[:, EP.RESCUE].sum(), 1))}
    res["ece_test"], res["ece_val"] = ece(pt, te_y), ece(pv, va_y)
    out[str(cw)] = res
    print(cw, json.dumps(res, default=float))
(ROOT / "results" / "tfidf_class_weight.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
