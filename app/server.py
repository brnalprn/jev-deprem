"""Offline earthquake-message triage app. Everything runs on this computer; no message leaves it.

usage: python app/server.py            then open http://localhost:8765
       python app/server.py --yerel-ag  also serve the field form on this computer's own Wi-Fi/hotspot (no internet)

Field mode: phones that join the laptop's hotspot open http://<laptop address>:8765/gonder and send requests. They can
reach only that form; the board, the messages and the corrections stay on the laptop itself (requests from other
devices to any other address are refused).
"""
import csv
import json
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, abort, jsonify, request, send_from_directory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from policy import LABELS, NAMES, PRIORITY, THRESHOLDS, clean, decide, hand_off_threshold  # noqa: E402 (adds the project root)
from common import mask_strict  # noqa: E402
from dedup import near_copy_groups  # noqa: E402
from gecikme import note as delay_note  # noqa: E402
from location import DISTRICTS, FOCUS, locate, neighbourhoods  # noqa: E402
import dispatch  # noqa: E402
import silence  # noqa: E402

BERT_DIR = Path.home() / "jev-deprem-models" / "berturk_deprem"
CORRECTIONS = HERE / "corrections.csv"
INBOX = HERE / "gelen_kutusu.csv"  # requests sent from the field form, in arrival order
LAN = "--yerel-ag" in sys.argv
# the only addresses other devices on the local network may use: the request form and the field-team page
FIELD_PATHS = {"/gonder", "/api/gelen", "/ekip", "/api/ekip/gorevler", "/api/ekip/durum"}
POLICY_RESULTS = HERE.parent / "results" / "policy.json"
app = Flask(__name__, static_folder=str(HERE / "static"))
state = {"retraining": False, "last_retrain": None}


class TfidfModel:
    name, label, results_key = "tfidf", "Hızlı (TF-IDF)", "tfidf_lr"

    def __init__(self):
        b = joblib.load(HERE / "model_tfidf.joblib")
        self.vec, self.clfs, self.val_probs = b["vec"], b["clfs"], b["val_probs"]
        self.info = f"{b['n_train']} etiketli mesaj, {b['n_corrections']} düzeltme"

    def predict(self, texts):
        X = self.vec.transform(texts)
        return np.stack([c.predict_proba(X)[:, 1] for c in self.clfs], 1)


class BertModel:
    name, label, results_key = "bert", "Doğru (BERTurk)", "berturk_own"

    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(BERT_DIR)
        self.model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR).eval()
        val = np.load(HERE.parent / "results" / "preds_berturk_own_val.npz")
        self.val_probs = val["p"]
        self.info = "eğitim kümesiyle eğitilmiş BERTurk"

    def predict(self, texts):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = self.tok(texts[i:i + 32], truncation=True, max_length=128, padding=True, return_tensors="pt")
                out.append(self.torch.sigmoid(self.model(**enc).logits).numpy())
        return np.concatenate(out)


MODELS = {"tfidf": TfidfModel()}
if (BERT_DIR / "config.json").exists():
    MODELS["bert"] = BertModel()

EXAMPLES = [  # invented messages for demos; the real data set is never shown
    "Antakya Cumhuriyet mahallesinde 4 katlı bina çöktü enkaz altından ses geliyor iş makinesi lazım lütfen paylaşın",
    "Kahramanmaraş merkez çadır kentte 30 aile var battaniye ve bebek maması çok acil",
    "Adıyaman'da yaralılar var ambulans ulaşamıyor, insülin kullanan hasta var ilaç bitti",
    "Deprem bölgesine yardım götürecek tır şoförü aranıyor yarın İstanbul'dan yola çıkılacak",
    "Allah yardımcımız olsun çok büyük bir acı yaşıyoruz",
    "Malatya'da çadırda kalan ailelerin ısınmak için soba ve oduna ihtiyacı var",
    "İslahiye köylerine içme suyu ulaşmıyor, su bitti",
    "Köyde elektrik yok jeneratör lazım telefonları şarj edemiyoruz",
    "Kırıkhan'da enkaz başında ekip var ama ışık yok projektör ve kesici alet gerekiyor",
    "Nurdağı'nda kalacak yer yok, 2 çocukla dışarıdayız konteyner ya da çadır bulunabilir mi",
    "ENKAZ ALTINDAKİ ANNEMDEN 2 GÜNDÜR HABER YOK ELBİSTAN GÜL APARTMANI ULAŞABİLECEK KİMSE VARSA 0500 000 00 00",
    "Spor salonunda kışlık mont ve ayakkabı toplanıyor, getirebilecekler gelsin",
    "Haberlere göre deprem 7,7 büyüklüğündeymiş, artçılar devam ediyor",
    "Pazarcık'ta sıcak yemek dağıtımı yapılamadı 100 kişilik yemek ihtiyacı var",
    "Gaziantep'ten Hatay'a gidecek gönüllü doktorlar için araç lazım",
    "RT Antakya Cumhuriyet mahallesinde 4 katlı bina çöktü, enkaz altından ses geliyor! iş makinesi lazım lütfen paylaşın",
    "Kahramanmaraş merkez çadır kentte 30 aile var, battaniye ve bebek maması çok acil lütfen",
]


def capacity_curves():
    """Measured on the test split by evaluate_policy.py: human share -> error rate of the automatic decisions."""
    if not POLICY_RESULTS.exists():
        return {}
    res = json.loads(POLICY_RESULTS.read_text(encoding="utf-8"))
    return {m.name: res[m.results_key]["capacity_curve"] for m in MODELS.values()
            if "capacity_curve" in res.get(m.results_key, {})}


@app.before_request
def only_this_computer():
    """Everything except the field form is for the coordinator's own computer."""
    if request.remote_addr not in ("127.0.0.1", "::1") and not (
            request.path in FIELD_PATHS and request.method in ("GET", "POST")):
        abort(403)


def lan_addresses():
    try:
        ips = {a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    except OSError:
        ips = set()
    return sorted(ip for ip in ips if not ip.startswith("127."))


@app.get("/gonder")
def field_form():
    return send_from_directory(app.static_folder, "gonder.html")


@app.post("/api/gelen")
def field_submit():
    """A request typed on a phone in the field. Kept on this computer only."""
    body = request.get_json(force=True)
    text = " | ".join(part for part in (
        (body.get("mesaj") or "").strip()[:1000],
        f"Adres: {(body.get('adres') or '').strip()[:300]}" if (body.get("adres") or "").strip() else "",
        f"Tel: {(body.get('tel') or '').strip()[:40]}" if (body.get("tel") or "").strip() else "") if part)
    if not (body.get("mesaj") or "").strip():
        return jsonify({"ok": False, "hata": "Mesaj boş"}), 400
    new = not INBOX.exists()
    with INBOX.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "text"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(text.split())])
    return jsonify({"ok": True})


@app.get("/api/gelen")
def field_inbox():
    """For the board (this computer only, see only_this_computer): requests after the first `since` ones."""
    if request.remote_addr not in ("127.0.0.1", "::1"):
        abort(403)
    rows = list(csv.DictReader(INBOX.open(encoding="utf-8"))) if INBOX.exists() else []
    since = int(request.args.get("since", 0))
    return jsonify({"total": len(rows), "messages": [r["text"] for r in rows[since:]]})


# ---- teams and tasks: the coordinator's side (this computer only)
@app.get("/api/ekipler")
def team_list():
    rows = dispatch.tasks()
    return jsonify({"ekipler": [{**t, "acik": sum(1 for g in rows if g.get("ekip") == t["id"] and g["durum"] in dispatch.OPEN)}
                                for t in dispatch.teams()],
                    "beceriler": dispatch.SKILLS, "iller": DISTRICTS, "uzakliklar": dispatch.DISTANCES})


@app.post("/api/ekipler")
def team_add():
    b = request.get_json(force=True)
    if not (b.get("ad") or "").strip():
        return jsonify({"ok": False, "hata": "Ekip adı boş"}), 400
    return jsonify(dispatch.add_team(b["ad"], b.get("il"), b.get("ilce"), b.get("beceriler", []), b.get("kapasite", 1),
                                     b.get("mahalle", "")))


@app.get("/api/mahalleler")
def neighbourhood_list():
    """The neighbourhoods and villages of one district, for the team form."""
    return jsonify(neighbourhoods(request.args.get("il", ""), request.args.get("ilce", "")))


@app.post("/api/ekipler/sil")
def team_remove():
    dispatch.remove_team(int(request.get_json(force=True)["id"]))
    return jsonify({"ok": True})


@app.get("/api/gorevler")
def task_list():
    return jsonify({"gorevler": dispatch.tasks()})


@app.post("/api/gorevler/oner")
def task_suggest():
    """Body: the messages whose needs are known (automatic decisions and volunteer-checked ones)."""
    return jsonify({"gorevler": dispatch.suggest(request.get_json(force=True).get("talepler", []))})


@app.post("/api/sessizlik")
def silence_radar():
    """Body: {"yerler": [{"province", "district", "neighbourhood"}, ...], "demo": true|false}. One place per request
    (near-copies merged). With "demo" the invented spread of silence.demo_places() is added."""
    b = request.get_json(force=True)
    places = list(b.get("yerler", [])) + (silence.demo_places() if b.get("demo") else [])
    counts = Counter(p.get("province") for p in places)
    scope = [p for p in FOCUS if counts[p] >= silence.MIN_PROVINCE]  # the provinces of the quake zone with enough requests
    if not scope:
        return jsonify({"toplam": len(places), "mahalle_bulunan": 0, "iller": [], "az_duyulan_ilceler": [],
                        "sessiz_mahalleler": []})
    return jsonify(silence.radar(places, provinces=scope, top=int(b.get("top", 8))))


@app.post("/api/gorevler/kesif")
def scouting_tasks():
    """Body: {"yerler": [{"il", "ilce", "mahalle", "nufus", "beklenen"}]}: silent places the coordinator wants looked at."""
    created = dispatch.add_scouting(request.get_json(force=True).get("yerler", [])[:20])
    return jsonify({"eklenen": len(created), "gorevler": dispatch.suggest([])})


@app.post("/api/gorevler/durum")
def task_state():
    b = request.get_json(force=True)
    task = dispatch.set_state(int(b["id"]), b["durum"])
    return (jsonify(task), 200) if task else (jsonify({"ok": False}), 400)


# ---- the field team's side (local network, with the team's code)
@app.get("/ekip")
def team_page():
    return send_from_directory(app.static_folder, "ekip.html")


@app.post("/api/ekip/gorevler")
def team_tasks():
    view = dispatch.team_view(str(request.get_json(force=True).get("kod", "")).strip())
    return (jsonify(view), 200) if view else (jsonify({"ok": False, "hata": "Ekip kodu bulunamadı"}), 404)


@app.post("/api/ekip/durum")
def team_report():
    b = request.get_json(force=True)
    task = dispatch.set_state(int(b["id"]), b["durum"], team_code=str(b.get("kod", "")).strip())
    return (jsonify(task), 200) if task else (jsonify({"ok": False}), 400)


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/info")
def info():
    return jsonify({
        "models": [{"name": m.name, "label": m.label, "info": m.info} for m in MODELS.values()],
        "labels": [{"key": k, "name": NAMES[k], "threshold": round(float(t), 2)} for k, t in zip(LABELS, THRESHOLDS)],
        "priority": PRIORITY, "examples": EXAMPLES, "retraining": state["retraining"],
        "last_retrain": state["last_retrain"], "capacity_curves": capacity_curves(),
        "field_urls": [f"http://{ip}:8765/gonder" for ip in lan_addresses()] if LAN else [],
        "team_urls": [f"http://{ip}:8765/ekip" for ip in lan_addresses()] if LAN else [],
    })


@app.post("/api/triage")
def triage():
    body = request.get_json(force=True)
    raw = [m.strip() for m in body.get("messages", []) if m and m.strip()][:5000]
    model = MODELS.get(body.get("model", "tfidf"), MODELS["tfidf"])
    coverage = float(body.get("coverage", 0.8))
    texts = [clean(m) for m in raw]  # model input, exactly as in the experiments
    shown = [mask_strict(m) for m in raw]  # what is displayed and stored: also catches phones written with brackets
    t0 = time.perf_counter()
    p = model.predict(texts) if texts else np.zeros((0, len(LABELS)))
    ms = (time.perf_counter() - t0) * 1000
    tau = hand_off_threshold(model.val_probs, coverage)
    results = [{"text": t, "group": g, "place": locate(t), "note": delay_note(c), **d}
               for t, c, g, d in zip(shown, texts, near_copy_groups(texts), decide(p, tau))]
    return jsonify({"results": results, "ms_total": round(ms, 1), "ms_per_msg": round(ms / max(1, len(texts)), 2),
                    "tau": round(tau, 3), "model": model.label})


@app.post("/api/correct")
def correct():
    body = request.get_json(force=True)
    labels = [label for label in body.get("labels", []) if label in LABELS]
    new = not CORRECTIONS.exists()
    with CORRECTIONS.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["text", "labels", "time"])
        w.writerow([mask_strict(body.get("text", "")), "|".join(labels), time.strftime("%Y-%m-%d %H:%M")])
    return jsonify({"ok": True})


def _retrain():
    try:
        subprocess.run([sys.executable, str(HERE / "build_model.py")], check=True)
        MODELS["tfidf"] = TfidfModel()
        state["last_retrain"] = time.strftime("%H:%M")
    finally:
        state["retraining"] = False


@app.post("/api/retrain")
def retrain():
    if not state["retraining"]:
        state["retraining"] = True
        threading.Thread(target=_retrain, daemon=True).start()
    return jsonify({"retraining": True})


if __name__ == "__main__":
    app.run(host="0.0.0.0" if LAN else "127.0.0.1", port=8765, debug=False)
