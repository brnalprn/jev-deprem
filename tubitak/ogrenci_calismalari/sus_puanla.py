"""System Usability Scale scores (Brooke, 1996) from a ';'-separated file: katilimci;s1;...;s10 (answers 1-5).

    python tubitak/ogrenci_calismalari/sus_puanla.py sus.csv
"""
import csv
import sys

import numpy as np


def sus(answers):
    """Odd items count (answer - 1), even items (5 - answer); the sum times 2.5 gives 0-100."""
    a = np.asarray(answers, float)
    return 2.5 * ((a[0::2] - 1).sum() + (5 - a[1::2]).sum())


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    scores = []
    for r in rows:
        answers = [int(r[f"s{k}"]) for k in range(1, 11)]
        assert all(1 <= v <= 5 for v in answers), f"{r['katilimci']}: answers must be 1-5"
        scores.append(sus(answers))
        print(f"{r['katilimci']:8s} {scores[-1]:5.1f}")
    s = np.array(scores)
    print(f"\n{len(s)} katılımcı: ortalama {s.mean():.1f}, en düşük {s.min():.1f}, en yüksek {s.max():.1f}")
