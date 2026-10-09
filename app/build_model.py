"""Build the app's fast model (TF-IDF + logistic regression) from the training split plus reviewer corrections.

The validation split is kept out of training: its probabilities set the human hand-off level in the app.
usage: python app/build_model.py
"""
import csv
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_union

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import LABELS, clean, load_splits  # noqa: E402

BUNDLE = HERE / "model_tfidf.joblib"
CORRECTIONS = HERE / "corrections.csv"


def load_corrections():
    """Reviewer-confirmed messages from the app: text + the labels the reviewer ticked."""
    if not CORRECTIONS.exists():
        return [], np.zeros((0, len(LABELS)), dtype=np.int8)
    texts, ys = [], []
    with CORRECTIONS.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            chosen = set(filter(None, row["labels"].split("|")))
            texts.append(clean(row["text"]))
            ys.append([int(label in chosen) for label in LABELS])
    return texts, np.array(ys, dtype=np.int8).reshape(-1, len(LABELS))


def build():
    t0 = time.time()
    S = load_splits()
    tr_x, tr_y = S["train"]
    va_x, _ = S["val"]
    cx, cy = load_corrections()
    texts, y = tr_x + cx, np.vstack([tr_y, cy])
    vec = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    )
    X = vec.fit_transform(texts)
    clfs = [LogisticRegression(C=16.0, max_iter=3000).fit(X, y[:, j]) for j in range(len(LABELS))]
    Xv = vec.transform(va_x)
    val_probs = np.stack([c.predict_proba(Xv)[:, 1] for c in clfs], 1)
    joblib.dump({"vec": vec, "clfs": clfs, "val_probs": val_probs, "n_train": len(texts),
                 "n_corrections": len(cx)}, BUNDLE, compress=3)
    print(f"model built: {len(texts)} messages ({len(cx)} corrections) in {time.time() - t0:.0f} s -> {BUNDLE.name}")


if __name__ == "__main__":
    build()
