"""Decision policy of the triage app: cost-based thresholds, human hand-off and priority.

With calibrated probabilities the cheapest decision is "label present" when
    p >= c_fp / (c_fp + c_fn) = 1 / (1 + r),   r = cost of a missed request / cost of a false alarm.
So a label whose miss is 9 times worse than a false alarm is flagged from p >= 0.10.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LABELS, clean  # noqa: E402,F401  (clean is re-exported for the server)

NAMES = {
    "Enkaz Kaldirma": "Kurtarma (enkaz)", "Barınma": "Barınma", "Alakasiz": "Alakasız", "Yemek": "Yemek",
    "Isinma": "Isınma", "Giysi": "Giysi / battaniye", "Arama Ekipmani": "Arama ekipmanı", "Saglik": "Sağlık",
    "Su": "Su", "Elektrik Kaynagi": "Elektrik", "Lojistik": "Lojistik",
}
# r = cost of missing the need / cost of a false alarm. These values are a starting assumption (an AI suggestion,
# fixed before the test split was scored); tubitak/ogrenci_calismalari/2_uzman_gorusmesi.md shows how to replace
# them with a disaster expert's answers.
COST_RATIO = {
    "Enkaz Kaldirma": 9.0, "Saglik": 4.0, "Arama Ekipmani": 3.0, "Su": 2.0, "Yemek": 2.0, "Barınma": 2.0,
    "Isinma": 2.0, "Giysi": 2.0, "Elektrik Kaynagi": 2.0, "Lojistik": 2.0,
    "Alakasiz": 0.25,  # calling a real request "irrelevant" is the expensive mistake here
}
THRESHOLDS = np.array([1.0 / (1.0 + COST_RATIO[label]) for label in LABELS])
PRIORITY = ["Enkaz Kaldirma", "Saglik", "Arama Ekipmani", "Su", "Yemek", "Isinma", "Barınma", "Elektrik Kaynagi",
            "Giysi", "Lojistik", "Alakasiz"]


def confidence(p):
    """Confidence of a message = margin of its least certain decision from that label's threshold.

    A decision is sure when p is far from the threshold (0 = exactly on it, 1 = p at 0 or 1), so a rescue flag at
    p = 0.2 with threshold 0.1 counts as unsure and goes to a person.
    """
    t = THRESHOLDS
    margin = np.where(p >= t, (p - t) / (1.0 - t), (t - p) / t)
    return margin.min(axis=-1)


def hand_off_threshold(val_probs, coverage):
    """Confidence level above which messages are handled automatically, so that `coverage` of the
    validation messages would have been automatic."""
    if coverage >= 1.0:
        return -1.0
    if coverage <= 0.0:
        return float("inf")  # volunteers can check everything
    return float(np.quantile(confidence(val_probs), 1.0 - coverage))


def decide(p, tau):
    """p: (n, 11) probabilities -> list of decisions for the UI."""
    out = []
    conf = confidence(p)
    for row, c in zip(p, conf):
        labels = [LABELS[j] for j in range(len(LABELS)) if row[j] >= THRESHOLDS[j]]
        if len(labels) > 1 and "Alakasiz" in labels:
            labels.remove("Alakasiz")  # a message with a real need is never "irrelevant"
        rank = min((PRIORITY.index(label) for label in labels), default=len(PRIORITY))
        out.append({
            "labels": labels,
            "probs": {label: round(float(v), 3) for label, v in zip(LABELS, row)},
            "confidence": round(float(c), 3),
            "route": "otomatik" if c >= tau and labels else "insan",  # no label found: a person decides
            "priority": rank,
        })
    return out
