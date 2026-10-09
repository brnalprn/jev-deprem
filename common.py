"""Shared data loading, cleaning, label definitions and metrics for the Jev-style earthquake triage experiment."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# Labels with at least 38 positives in the test split. Tuvalet (10) and Cenaze (2) are too rare to score.
LABELS = ["Enkaz Kaldirma", "Barınma", "Alakasiz", "Yemek", "Isinma", "Giysi",
          "Arama Ekipmani", "Saglik", "Su", "Elektrik Kaynagi", "Lojistik"]

# One shared definition per label, used verbatim by every zero-shot system (typed model and LLM).
DESCRIPTIONS = {
    "Enkaz Kaldirma": "people are trapped under rubble and need search and rescue",
    "Barınma": "people need shelter: tents, containers or a place to stay",
    "Alakasiz": "the message is not a request for earthquake aid (news, opinion, prayer, spam)",
    "Yemek": "people need food",
    "Isinma": "people need heating: heaters, stoves, fuel or firewood",
    "Giysi": "people need clothing or blankets",
    "Arama Ekipmani": "rescuers need equipment or machinery: excavators, cranes, lights, tools",
    "Saglik": "people need medical help, medicine or an ambulance",
    "Su": "people need drinking water",
    "Elektrik Kaynagi": "people need a power source: generator, electricity or phone charging",
    "Lojistik": "transport or logistics is needed: vehicles, drivers, delivery of supplies",
}

# Turkish wording of the same definitions, only for the typed model's question-language test (chosen on validation).
DESCRIPTIONS_TR = {
    "Enkaz Kaldirma": "enkaz altında kalan insanlar var ve arama kurtarma gerekiyor",
    "Barınma": "insanların barınmaya ihtiyacı var: çadır, konteyner ya da kalacak yer",
    "Alakasiz": "mesaj bir deprem yardım talebi değil (haber, görüş, dua, reklam)",
    "Yemek": "insanların yiyeceğe ihtiyacı var",
    "Isinma": "insanların ısınmaya ihtiyacı var: ısıtıcı, soba, yakıt ya da odun",
    "Giysi": "insanların giysiye ya da battaniyeye ihtiyacı var",
    "Arama Ekipmani": "kurtarma ekiplerinin ekipman ya da iş makinesine ihtiyacı var: kepçe, vinç, ışık, alet",
    "Saglik": "insanların tıbbi yardıma, ilaca ya da ambulansa ihtiyacı var",
    "Su": "insanların içme suyuna ihtiyacı var",
    "Elektrik Kaynagi": "insanların enerji kaynağına ihtiyacı var: jeneratör, elektrik ya da telefon şarjı",
    "Lojistik": "ulaşım ya da lojistik gerekiyor: araç, şoför, yardım malzemesi taşıma",
}

_URL = re.compile(r"https?://\S+")
_PHONE = re.compile(r"\+?\d(?:[\s\-]?\d){9,12}")
_MENTION = re.compile(r"@\w+")

# A second, stricter pass used by the app for what it shows and stores (not for model input, so the experiments stay
# reproducible): phone numbers written with brackets or other separators that clean() leaves, e.g. "0 (5xx) xxx xx xx".
_PHONE_LOOSE = re.compile(r"(?<!\d)(?:\+?90[\s\-.]*)?\(?\s*0?\s*\(?[2-5]\d{2}\s*\)?[\s\-./]*\d{3}[\s\-./]*\d{2}[\s\-./]*\d{2}(?!\d)")
_NOT_PHONE = re.compile(r"\d{1,2}[./]\d{1,2}[./]\d{2,4}|\d{1,2}[.:]\d{2}(?!\d)|\d{2,3}\.\d{3,}")  # dates, times, coordinates
_DIGITS10 = re.compile(r"(?:\d[\s\-.()/]*){10,}")


def mask_strict(text: str) -> str:
    """clean() plus the stricter phone pass; what the app displays and writes to corrections.csv."""
    return _PHONE_LOOSE.sub("<tel>", clean(text))


def looks_like_phone(text: str) -> bool:
    """Audit helper: 10 or more digits in a row (separators allowed) after dates, times and coordinates are removed."""
    return bool(_DIGITS10.search(_NOT_PHONE.sub(" ", text)))



def clean(text: str) -> str:
    """Mask the personal data the 'anonymized' release still contains (phones, links, handles)."""
    text = text.replace("[MASK]", "***")
    text = _URL.sub("<url>", text)
    text = _PHONE.sub("<tel>", text)
    text = _MENTION.sub("@kullanici", text)
    return re.sub(r"\s+", " ", text).strip()


def _load(name):
    df = pd.read_parquet(DATA / f"{name}.parquet")
    texts = [clean(t) for t in df["image_url"]]
    y = np.array([[int(label in set(ls)) for label in LABELS] for ls in df["label"]], dtype=np.int8)
    return texts, y


def load_splits(seed: int = 0, val_frac: float = 0.15, n_small: int = 300):
    """train/val come from the train release, test is the separate test release.

    test_small is a fixed random subset of test used for the slow systems (LLMs); every system is scored on it.
    """
    tr_x, tr_y = _load("train")
    te_x, te_y = _load("test")
    tr_t = pd.read_parquet(DATA / "train.parquet")["label_creation_time"].to_numpy()  # when volunteers labelled it
    test_set = set(te_x)
    keep = [i for i, t in enumerate(tr_x) if t not in test_set]  # drop train texts that also appear in test
    tr_x, tr_y, tr_t = [tr_x[i] for i in keep], tr_y[keep], tr_t[keep]
    perm = np.random.RandomState(seed).permutation(len(tr_x))
    n_val = int(len(perm) * val_frac)
    val_i, fit_i = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    small = np.sort(np.random.RandomState(seed + 1).choice(len(te_x), n_small, replace=False))
    return {
        "train": ([tr_x[i] for i in fit_i], tr_y[fit_i]),
        "val": ([tr_x[i] for i in val_i], tr_y[val_i]),
        "test": (te_x, te_y),
        "test_small_idx": small,
        "train_time": tr_t[fit_i],  # label creation time (ms) of the train messages, for the time-ordered stream
    }


# ----------------------------------------------------------------------------- metrics
def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of P(label present) over every (message, label) decision."""
    p, y = p.ravel(), y.ravel()
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            total += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return float(total)


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10):
    p, y = p.ravel(), y.ravel()
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        sel = idx == b
        if sel.any():
            rows.append((float(p[sel].mean()), float(y[sel].mean()), int(sel.sum())))
    return rows


def risk_coverage(p: np.ndarray, y: np.ndarray, threshold: float = 0.5):
    """Message-level selective prediction: a message is auto-handled only if every label decision is confident.

    Confidence of a message = min over labels of max(p, 1 - p). Error = any label decision wrong.
    Returns (coverage, error) arrays sorted from most to least confident, plus AURC.
    """
    conf = np.minimum(p, 1 - p).max(axis=1)  # distance of the least certain label from a sure answer
    conf = 1 - conf
    wrong = ((p >= threshold).astype(int) != y).any(axis=1).astype(float)
    order = np.argsort(-conf, kind="stable")
    err = np.cumsum(wrong[order]) / np.arange(1, len(order) + 1)
    cov = np.arange(1, len(order) + 1) / len(order)
    return cov, err, float(err.mean())


def score(p: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (p >= threshold).astype(int)
    present = y.sum(0) > 0  # macro-F1 only over labels that occur in the scored messages
    aucs = [roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    cov, err, aurc = risk_coverage(p, y, threshold)

    def err_at(c):
        return float(err[max(0, int(np.ceil(c * len(err))) - 1)])

    return {
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y[:, present], pred[:, present], average="macro", zero_division=0)),
        "macro_auroc": float(np.mean(aucs)),
        "exact_match": float((pred == y).all(axis=1).mean()),
        "ece": ece(p, y),
        "brier": float(((p - y) ** 2).mean()),
        "aurc": aurc,
        "error_at_50pct": err_at(0.5),
        "error_at_80pct": err_at(0.8),
        "error_at_100pct": err_at(1.0),
        "per_label_f1": {l: float(v) for l, v in zip(LABELS, f1_score(y, pred, average=None, zero_division=0))},
    }


def save_preds(name: str, split: str, p: np.ndarray, idx: np.ndarray, seconds_per_msg: float, extra: dict = None):
    np.savez(RESULTS / f"preds_{name}_{split}.npz", p=p.astype(np.float32), idx=idx)
    meta_path = RESULTS / "timing.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta[f"{name}/{split}"] = {"seconds_per_msg": seconds_per_msg, **(extra or {})}
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
