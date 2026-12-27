"""The public demo's only server code: classify messages and compute the silence radar. It keeps nothing: no message is
written to disk or to a log, and there is no shared state between visitors. Same modules and model as app/server.py."""
import sys
import time
import types
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT)]
sys.modules["pandas"] = types.ModuleType("pandas")  # common.py needs it only for the data set, which is not here
import common  # noqa: E402,F401
del sys.modules["pandas"]

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from flask import Flask, jsonify, request  # noqa: E402

import silence  # noqa: E402
from common import mask_strict  # noqa: E402
from dedup import near_copy_groups  # noqa: E402
from gecikme import note as delay_note  # noqa: E402
from location import FOCUS, locate, postal_code  # noqa: E402
from policy import LABELS, clean, decide, hand_off_threshold  # noqa: E402

MODEL = joblib.load(ROOT / "app" / "model_tfidf.joblib")
MAX_MESSAGES, MAX_CHARS = 500, 1000
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1_000_000


def body():
    b = request.get_json(force=True, silent=True)
    return b if isinstance(b, dict) else {}


def rows(value):
    return value if isinstance(value, list) else []


def place_of(text):
    p = dict(locate(text) or {})
    p["postal"] = postal_code(p.get("province"), p.get("district"), p.get("neighbourhood"))
    return p


@app.get("/api/hazir")
def ready():
    """Called when the page opens, so that the function is awake before the first message."""
    return jsonify({"ok": True})


@app.post("/api/triage")
def triage():
    b = body()
    raw = [m.strip()[:MAX_CHARS] for m in rows(b.get("messages")) if isinstance(m, str) and m.strip()][:MAX_MESSAGES]
    try:
        coverage = float(b.get("coverage", 0.8))
        coverage = coverage if 0 <= coverage <= 1 else 0.8  # also catches nan
    except (TypeError, ValueError):
        coverage = 0.8
    texts, shown = [clean(m) for m in raw], [mask_strict(m) for m in raw]
    t0 = time.perf_counter()
    if texts:
        X = MODEL["vec"].transform(texts)
        p = np.stack([c.predict_proba(X)[:, 1] for c in MODEL["clfs"]], 1)
    else:
        p = np.zeros((0, len(LABELS)))
    ms = (time.perf_counter() - t0) * 1000
    results = [{"text": t, "group": g, "place": place_of(t), "note": delay_note(c), **d} for t, c, g, d in
               zip(shown, texts, near_copy_groups(texts), decide(p, hand_off_threshold(MODEL["val_probs"], coverage)))]
    return jsonify({"results": results, "ms_per_msg": round(ms / max(1, len(texts)), 2)})


@app.post("/api/sessizlik")
def radar():
    b = body()
    places = [p for p in rows(b.get("yerler")) if isinstance(p, dict)][:MAX_MESSAGES]
    places = [{k: p.get(k) if isinstance(p.get(k), str) else None for k in ("province", "district", "neighbourhood")} for p in places]
    if b.get("demo"):
        places += silence.demo_places()
    counts = Counter(p["province"] for p in places)
    scope = [p for p in FOCUS if counts[p] >= silence.MIN_PROVINCE]
    if not scope:
        return jsonify({"toplam": len(places), "mahalle_bulunan": 0, "iller": [], "az_duyulan_ilceler": [], "sessiz_mahalleler": []})
    return jsonify(silence.radar(places, provinces=scope, top=8))
