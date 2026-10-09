"""Measure the place extraction (app/location.py) and store the hand check, in results/location_check.json.

Coverage is how often a province, district, neighbourhood or address hint is found in the rescue requests of the test
split; it says nothing about whether the place is right. For that, 100 random rescue requests of the validation split
(seed 2028) were read in one AI session (Claude) after the rules were written; the verdicts are typed in below. This is
not a human check. The first version of the extractor (11 provinces of the quake zone, no neighbourhoods) was checked
the same way on 100 test requests by two AI sessions; those counts are kept under "v1".

    python check_location.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
from common import LABELS, RESULTS, load_splits  # noqa: E402
import location  # noqa: E402

# verdicts of the reading, by position in the sample (0-99); every position not listed is "correct"
CHECK = {
    "province": {},
    "district": {17: "missed", 22: "correct_none", 65: "correct_none", 80: "correct_none", 98: "correct_none"},
    "neighbourhood": {1: "correct_none", 4: "correct_none", 6: "correct_none", 11: "correct_none", 17: "correct_none",
                      18: "correct_none", 34: "correct_none", 61: "correct_none", 66: "correct_none",
                      87: "correct_none", 98: "correct_none", 65: "missed", 76: "missed", 83: "missed", 93: "missed",
                      74: "wrong"},
}
CHECK_NOTES = {
    17: "'Hatay Merkez' means Antakya; Hatay has no district called Merkez",
    65: "'Şaziye mah.' is a misspelling",
    74: "the address says Atatürk Mahallesi (misspelled); İbrahimli, the area name, was taken instead",
    76: "Akevler is written far from any address word",
    83: "Cumhuriyet without 'mahallesi' is too common a name to be read alone",
    93: "'BULUNEKİNCİ MAH.': the neighbourhood is glued to the word before it",
}
OLD = RESULTS / "location_check.json"


def main():
    s = load_splits()
    rescue = LABELS.index("Enkaz Kaldirma")
    x, y = s["test"]
    rows = [x[i] for i in range(len(x)) if y[i, rescue]]
    start = time.perf_counter()
    found = [location.locate(t) for t in rows]
    ms = (time.perf_counter() - start) / len(rows) * 1000
    coverage = {k: sum(1 for f in found if f[k]) / len(found) for k in ("province", "district", "neighbourhood", "address")}

    vx, vy = s["val"]
    pool = [i for i in range(len(vx)) if vy[i, rescue]]
    sample = sorted(np.random.RandomState(2028).choice(pool, 100, replace=False).tolist())
    verdicts = {k: {} for k in CHECK}
    for k, marks in CHECK.items():
        for pos in range(len(sample)):
            v = marks.get(pos, "correct")
            verdicts[k][v] = verdicts[k].get(v, 0) + 1

    old = json.loads(OLD.read_text(encoding="utf-8"))
    v1 = old.get("v1") or {key: old[key] for key in ("note", "test_rows", "coverage_on_test_rescue", "readers", "agreement")}
    out = {
        "note": __doc__.split("\n\n")[1].replace("\n", " "),
        "gazetteer": {"provinces": len(location._PROV), "districts": len(location._DIST),
                      "neighbourhoods_and_villages": sum(len(r) for r in location._NB.values()),
                      "source": "TurkiyeAPI data set 2025 (MIT licence; TÜİK, PTT, HGM)"},
        "n_test_rescue": len(rows), "coverage_on_test_rescue": coverage, "ms_per_message": round(ms, 2),
        "check": {"split": "val", "seed": 2028, "rows": sample, "reader": "one AI session (Claude), not a human",
                  "verdicts": verdicts, "notes": {str(k): v for k, v in CHECK_NOTES.items()}},
        "v1": v1,
    }
    OLD.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("coverage_on_test_rescue", "ms_per_message")}, indent=1))
    print(json.dumps(verdicts, indent=1))


if __name__ == "__main__":
    main()
