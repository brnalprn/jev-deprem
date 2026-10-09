"""Bring the Colab outputs into results/ so evaluate.py scores them next to the local systems.

usage: python import_colab.py [folder]    default folder: colab_results/ (the downloaded MyDrive/jev-deprem-colab)

Inference cost depends on the architecture, not the weights: fine-tuned Laya reuses the CPU latency measured for
zero-shot Laya, and the TF-IDF students reuse the TF-IDF latency. Colab GPU timings are not comparable with them.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from common import RESULTS, ROOT, load_splits

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "colab_results"
SAME_ARCH = {
    "laya_ft_human": "laya_zeroshot/test_small",
    "laya_ft_llm": "laya_zeroshot/test_small",
    "tfidf_llm_soft": "tfidf_lr/test",
    "tfidf_llm_soft_bal": "tfidf_lr/test",
    "tfidf_human_same_msgs": "tfidf_lr/test",
}

n_test = len(load_splits()["test"][0])
timing_path = RESULTS / "timing.json"
timing = json.loads(timing_path.read_text(encoding="utf-8"))
for f in sorted(SRC.glob("preds_*_test.npz")):
    name = f.name[len("preds_"):-len("_test.npz")]
    if len(np.load(f)["idx"]) != n_test:
        print(f"skipped {f.name}: not the whole test split (SMOKE run?)")
        continue
    shutil.copy(f, RESULTS / f.name)
    if name in SAME_ARCH:
        timing[f"{name}/test"] = {**timing[SAME_ARCH[name]], "note": f"same architecture as {SAME_ARCH[name]}"}
    print("copied", f.name)
for f in SRC.glob("*.json*"):
    shutil.copy(f, RESULTS / f"colab_{f.name}")
    print("copied", f.name)
timing_path.write_text(json.dumps(timing, indent=2, ensure_ascii=False), encoding="utf-8")
print("now run: python evaluate.py")
