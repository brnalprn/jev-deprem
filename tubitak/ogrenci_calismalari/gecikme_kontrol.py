"""Human check of the delay cues and of the silent places that the silence radar lists.

check_need.py reads delay cues with rules ("4 gündür", "ekip gelmedi"); one AI session judged 40 samples per cue
(seed 2030). This script writes the same 200 samples for the student to judge, and counts the answers.

    python tubitak/ogrenci_calismalari/gecikme_kontrol.py ornek    -> gecikme_ornek.csv (fill the last column)
    python tubitak/ogrenci_calismalari/gecikme_kontrol.py yerler   -> sessiz_yerler.csv (20 silent places to look up)
    python tubitak/ogrenci_calismalari/gecikme_kontrol.py puanla   -> counts and 95 % intervals from the filled files

The sheets hold real messages (masked like in the app). Keep them on this computer and delete them afterwards.
"""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
from common import RESULTS, mask_strict  # noqa: E402
import check_need  # noqa: E402

SAMPLES = ROOT / "gecikme_ornek.csv"
PLACES = ROOT / "sessiz_yerler.csv"
READING = {"waited": lambda wait: f"{int(wait)} saattir bekliyor", "gelmedi": lambda wait: "ekip gelmemiş",
           "yarida": lambda wait: "çalışma yarıda kalmış", "yetersiz": lambda wait: "ekip ya da makine yetersiz",
           "alive": lambda wait: "yaşam belirtisi var"}


def write(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # BOM and ';' so Turkish Excel opens it directly
        w = csv.writer(f, delimiter=";")
        w.writerow(header)
        w.writerows(rows)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def wilson(k, n, z=1.96):
    """95 % Wilson interval for k out of n."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def samples():
    df = check_need.load()
    leaders = df[df["group"] == df.index]
    rows = []
    for cue, total, picked in check_need.reading_samples(check_need.with_cues(leaders[leaders["rescue"]])):
        for k, (i, wait, shown, text) in enumerate(picked, 1):
            rows.append([f"{cue}-{k:02d}", cue, READING[cue](wait), mask_strict(shown), mask_strict(" ".join(text.split())), ""])
    write(SAMPLES, ["no", "ipucu", "kodun_okudugu", "parca", "mesaj", "dogru_mu"], rows)
    print(f"{SAMPLES.name}: {len(rows)} örnek. 'dogru_mu' sütununa e (kodun okuduğu doğru), h (yanlış) ya da s (sınırda) yaz.")


def places():
    silent = json.loads((RESULTS / "silence.json").read_text(encoding="utf-8"))["silent_places"][:20]
    write(PLACES, ["il", "ilce", "mahalle", "tur", "nufus", "beklenen_mesaj", "haritada_var", "yerlesim_mi", "baska_yazilis"],
          [[p["il"], p["ilce"], p["mahalle"], p["tur"], p["nufus"], str(p["beklenen"]).replace(".", ","), "", "", ""]
           for p in silent])
    print(f"{PLACES.name}: {len(silent)} yer. haritada_var ve yerlesim_mi sütunlarına e/h yaz; verideki başka yazılışı "
          "(ör. Serinyol / Seriniyol) baska_yazilis'a ekle.")


def score():
    if SAMPLES.exists():
        marks = {}
        for row in read(SAMPLES):
            answer = (row["dogru_mu"] or "").strip().lower()[:1]
            if answer in ("e", "h", "s"):
                marks.setdefault(row["ipucu"], []).append(answer)
        print("ipucu      okunan  yanlış (%95 GA)        sınırda   | yapay zekâ oturumu: yanlış, sınırda")
        for cue in READING:
            got = marks.get(cue, [])
            lo, hi = wilson(got.count("h"), len(got))
            ai = check_need.CHECK
            print(f"{cue:9s} {len(got):7d}  {got.count('h'):3d}  [{lo:.2f}, {hi:.2f}] {got.count('s'):10d}   | "
                  f"{ai['wrong'][cue]}, {ai['borderline'][cue]}")
    else:
        print(f"{SAMPLES.name} yok: önce 'ornek' çalıştır.")
    if PLACES.exists():
        rows = [r for r in read(PLACES) if (r["haritada_var"] or "").strip() or (r["yerlesim_mi"] or "").strip()]
        if rows:
            exists = sum((r["haritada_var"] or "").strip().lower()[:1] == "e" for r in rows)
            home = sum((r["yerlesim_mi"] or "").strip().lower()[:1] == "e" for r in rows)
            other = sum(bool((r["baska_yazilis"] or "").strip()) for r in rows)
            print(f"sessiz yerler: {len(rows)} bakıldı; haritada var {exists}, yerleşim {home}, verideki başka yazılış {other}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    {"ornek": samples, "yerler": places, "puanla": score}.get(command, lambda: print(__doc__))()
