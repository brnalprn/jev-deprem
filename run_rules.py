"""Keyword-rule baseline (rules.py): predictions on the validation and test splits, timed per message."""
import time

import numpy as np

from common import load_splits, save_preds
from rules import predict_rules

S = load_splits()
for split in ("val", "test"):
    texts = S[split][0]
    t0 = time.perf_counter()
    for t in texts[:500]:
        predict_rules([t])
    seconds = (time.perf_counter() - t0) / 500
    save_preds("rules", split, predict_rules(texts).astype(np.float32), np.arange(len(texts)), seconds)
    print(split, f"{seconds * 1000:.3f} ms/msg")
