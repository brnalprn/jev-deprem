"""Write an Excel-friendly sheet of N random test messages for the student to label by hand.

The data set's own labels are NOT in the sheet, so the student labels blind. Messages are masked the same way as in
the app (phones, links, user names). The file holds real messages: keep it on this computer and delete it afterwards.

    python tubitak/ogrenci_calismalari/etiketleme_dosyasi.py 300      -> etiketleme_300.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import LABELS, load_splits, mask_strict  # noqa: E402

COLUMNS = {"Enkaz Kaldirma": "kurtarma", "Barınma": "barinma", "Alakasiz": "alakasiz", "Yemek": "yemek",
           "Isinma": "isinma", "Giysi": "giysi", "Arama Ekipmani": "arama_ekipmani", "Saglik": "saglik", "Su": "su",
           "Elektrik Kaynagi": "elektrik", "Lojistik": "lojistik"}

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    texts = load_splits()["test"][0]
    rows = np.sort(np.random.default_rng(2204).choice(len(texts), n, replace=False))
    out = ROOT / f"etiketleme_{n}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:  # BOM and ';' so Turkish Excel opens it directly
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "mesaj", *[COLUMNS[label] for label in LABELS]])
        for i in rows:
            w.writerow([int(i), mask_strict(texts[i]), *[""] * len(LABELS)])
    print(f"{out.name}: {n} mesaj. Uyan etiketlerin altına 1 yaz, boş bırakılan 0 sayılır.")
