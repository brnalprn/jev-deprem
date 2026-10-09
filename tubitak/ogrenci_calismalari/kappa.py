"""Agreement between two labellings: Cohen's kappa per label and exact agreement per message.

    python tubitak/ogrenci_calismalari/kappa.py etiketleme_300.csv              # the student vs the data set
    python tubitak/ogrenci_calismalari/kappa.py etiketleme_300.csv arkadas.csv  # the student vs a second labeller

Kappa = (p_o - p_e) / (1 - p_e): p_o is the share of messages on which both say the same (label present or not),
p_e the share expected by chance from how often each side uses the label.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import LABELS, load_splits  # noqa: E402
from etiketleme_dosyasi import COLUMNS  # noqa: E402


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    ids = [int(r["id"]) for r in rows]
    y = np.array([[1 if (r.get(COLUMNS[label]) or "").strip() in ("1", "x", "X") else 0 for label in LABELS]
                  for r in rows])
    return ids, y


def kappa(a, b):
    p_o = np.mean(a == b)
    p_e = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if p_e == 1 else (p_o - p_e) / (1 - p_e)


if __name__ == "__main__":
    ids, mine = read(sys.argv[1])
    if len(sys.argv) > 2:
        ids2, other = read(sys.argv[2])
        assert ids == ids2, "the two files must hold the same messages in the same order"
        who = "ikinci etiketleyici"
    else:
        other = load_splits()["test"][1][ids]
        who = "veri seti"
    print(f"{len(ids)} mesaj; karşılaştırma: sen ve {who}\n")
    print(f"{'etiket':16s} {'sen':>5s} {who[:5]:>5s} {'kappa':>7s}")
    ks = []
    for j, label in enumerate(LABELS):
        k = kappa(mine[:, j], other[:, j])
        ks.append(k)
        print(f"{COLUMNS[label]:16s} {mine[:, j].sum():5d} {other[:, j].sum():5d} {k:7.2f}")
    print(f"\nortalama kappa (etiketler): {np.nanmean(ks):.2f}")
    print(f"bütün etiketleri aynı olan mesaj: %{100 * np.mean((mine == other).all(1)):.1f}")
