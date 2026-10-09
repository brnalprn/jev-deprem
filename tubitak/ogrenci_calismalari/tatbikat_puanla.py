"""Score the user drill: by hand vs with the app, for every participant, against the answer key.

Fill in tatbikat_sureler.csv (';'-separated, one row per participant and condition):
    katilimci;kosul;set;dosya;dakika
    K1;el;A;K1_A_el.csv;14,5
    K1;uygulama;B;tatbikat_K1.csv;6,0
kosul is "el" (the Excel sheet filled in by hand) or "uygulama" (the CSV exported from the app with ?katilimci=K1).
In the hand sheet a row with no 1 at all counts as "not decided", so tell participants to mark alakasiz when a message
asks for nothing. In the app file the column son_etiketler is used (empty = waited in the human queue, not decided).

    python tubitak/ogrenci_calismalari/tatbikat_puanla.py tatbikat_sureler.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common import LABELS  # noqa: E402
from etiketleme_dosyasi import COLUMNS  # noqa: E402

RESCUE = LABELS.index("Enkaz Kaldirma")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def key_for(set_name):
    rows = [r for r in read_csv(ROOT / "tatbikat_cevap_anahtari.csv") if r["set"] == set_name]
    return np.array([[int(r[COLUMNS[label]]) for label in LABELS] for r in sorted(rows, key=lambda r: int(r["sira"]))])


def decisions(path, condition, n):
    """(n, labels) 0/1 matrix and a mask of messages that got a decision."""
    rows = read_csv(path)
    y, done = np.zeros((n, len(LABELS)), int), np.zeros(n, bool)
    for r in rows:
        i = int(r["sira"]) - 1
        if condition == "el":
            y[i] = [1 if (r.get(COLUMNS[label]) or "").strip() in ("1", "x", "X") else 0 for label in LABELS]
            done[i] = y[i].any()
        else:
            final = (r.get("son_etiketler") or "").strip()
            done[i] = bool(final)
            y[i] = [int(label in final.split("|")) for label in LABELS]
    return y, done


def score(truth, y, done, minutes):
    resc = truth[:, RESCUE] == 1
    flagged = (y[:, RESCUE] == 1) & done
    return {"bulunan_kurtarma": int((flagged & resc).sum()), "kurtarma": int(resc.sum()),
            "yanlis_kurtarma": int((flagged & ~resc).sum()),
            "tam_dogru_mesaj_%": 100 * float(((y == truth).all(1) & done).mean()),
            "karar_verilmeyen": int((~done).sum()), "dakika": minutes,
            "mesaj_basina_saniye": 60 * minutes / len(truth)}


if __name__ == "__main__":
    plan = read_csv(sys.argv[1] if len(sys.argv) > 1 else ROOT / "tatbikat_sureler.csv")
    results = {}
    for row in plan:
        truth = key_for(row["set"])
        y, done = decisions(ROOT / row["dosya"], row["kosul"], len(truth))
        s = score(truth, y, done, float(row["dakika"].replace(",", ".")))
        results[(row["katilimci"], row["kosul"])] = s
        print(row["katilimci"], row["kosul"], row["set"], {k: round(v, 1) if isinstance(v, float) else v for k, v in s.items()})
    people = sorted({p for p, _ in results if (p, "el") in results and (p, "uygulama") in results})
    print(f"\n{len(people)} katılımcı iki koşulu da tamamladı.")
    for metric in ("mesaj_basina_saniye", "bulunan_kurtarma", "yanlis_kurtarma", "tam_dogru_mesaj_%"):
        el = np.array([results[(p, "el")][metric] for p in people], float)
        app = np.array([results[(p, "uygulama")][metric] for p in people], float)
        line = f"{metric:22s} el {el.mean():6.1f}   uygulama {app.mean():6.1f}   fark {np.mean(app - el):+6.1f}"
        if len(people) >= 5 and np.any(app != el):
            line += f"   Wilcoxon p = {stats.wilcoxon(app, el).pvalue:.3f}"
        print(line)
