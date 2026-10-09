"""Two message sets (A and B) of the same size and the same number of rescue requests for the user drill.

Writes, in the project folder:
  tatbikat_A.txt, tatbikat_B.txt          one message per line; paste into the app or load with "Dosyadan yükle"
  tatbikat_A_el.csv, tatbikat_B_el.csv    the same messages as an Excel sheet for the by-hand condition
  tatbikat_cevap_anahtari.csv             the data set's labels; keep it to yourself, participants must not see it
Messages are real (masked) test messages: do not hand out copies, collect the sheets back and delete the files after.

    python tubitak/ogrenci_calismalari/tatbikat_setleri.py 60
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import LABELS, load_splits, mask_strict  # noqa: E402
from etiketleme_dosyasi import COLUMNS  # noqa: E402

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    texts, y = load_splits()["test"]
    rescue = y[:, LABELS.index("Enkaz Kaldirma")] == 1
    rng = np.random.default_rng(2027)
    k = n // 2  # about half rescue requests, as in the data set, split evenly between the two sets
    pos = rng.choice(np.where(rescue)[0], 2 * k, replace=False)
    neg = rng.choice(np.where(~rescue)[0], 2 * (n - k), replace=False)
    sets = {"A": np.r_[pos[:k], neg[:n - k]], "B": np.r_[pos[k:], neg[n - k:]]}
    with (ROOT / "tatbikat_cevap_anahtari.csv").open("w", encoding="utf-8-sig", newline="") as fk:
        key = csv.writer(fk, delimiter=";")
        key.writerow(["set", "sira", "id", *[COLUMNS[label] for label in LABELS]])
        for name, rows in sets.items():
            rows = rng.permutation(rows)
            (ROOT / f"tatbikat_{name}.txt").write_text("\n".join(mask_strict(texts[i]) for i in rows) + "\n", encoding="utf-8")
            with (ROOT / f"tatbikat_{name}_el.csv").open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow(["sira", "mesaj", *[COLUMNS[label] for label in LABELS]])
                for s, i in enumerate(rows, 1):
                    w.writerow([s, mask_strict(texts[i]), *[""] * len(LABELS)])
                    key.writerow([name, s, int(i), *y[i].tolist()])
    print(f"tatbikat_A ve tatbikat_B: her biri {n} mesaj ({k} kurtarma talebi). Cevap anahtarını katılımcılara gösterme.")
