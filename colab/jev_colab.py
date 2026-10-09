# %% [markdown]
# # Jev tarzı deprem modeli: ince ayar ve damıtma (Colab)
#
# Yerel pilot deneyin devamı. İki soru:
#
# - **A. İnce ayar:** açık Jev modeli Laya, deprem mesajlarının insan etiketleriyle eğitilirse ne olur?
#   Sıfır atışta makro-F1 0,23 idi. Model kartı yeteneğin ince ayardan geldiğini söylüyor.
# - **B. Damıtma:** insan etiketi hiç yokken bir LLM (Qwen3-8B) eğitim mesajlarını etiketler.
#   Küçük modeller bu etiketlerle eğitilir. Öğrenci, öğretmeni (0,62) ve insan etiketli modeli ne kadar yakalar?
#
# **Çalıştırmadan önce:** Çalışma zamanı > Çalışma zamanı türünü değiştir > **T4 GPU**. Sonra Tümünü çalıştır.
# Drive bağlama izni istenir; tüm çıktılar `MyDrive/jev-deprem-colab/` klasörüne yazılır.
# Oturum koparsa aynı hücreleri yeniden çalıştır: LLM etiketleri kaldığı yerden devam eder.
#
# **Süre (T4, yaklaşık):** A 20–30 dk. B: model indirme 5 dk, 3.000 mesaj etiketleme 60–80 dk, öğrenciler 15 dk.
# Etiketleme uzun sürdüğü için sekmeyi açık tut. Kapanırsa hücreleri yeniden çalıştırman yeterli.
#
# Bitince `MyDrive/jev-deprem-colab/` klasörünü indir, bilgisayarında `jev-deprem/colab_results/` altına koy ve
# `python import_colab.py` ile `python evaluate.py` çalıştır.

# %% Ayarlar
RUN_A = True           # A: Laya'yı insan etiketleriyle ince ayarla
RUN_B = True           # B: LLM öğretmen etiketlesin, öğrenciler bu etiketlerle eğitilsin
N_TEACH = 3000         # öğretmenin etiketleyeceği eğitim mesajı sayısı (hepsi: 6857)
TEACHER = "qwen3:8b"   # yerel deneydeki LLM ile aynı model
TEACHER_THINK = False  # True: daha iyi etiket ama yaklaşık 5 kat yavaş
EPOCHS = 1
SAVE_MODEL = True      # A'daki ince ayarlı modeli Drive'a kaydet (yaklaşık 1,3 GB, yerelde demo için)
SMOKE = False          # True: her şeyi birkaç mesajla dene (hata ayıklama)

# %% Kurulum
import os
import sys

os.environ["USE_TF"] = "0"  # Colab'daki TensorFlow, transformers model kurulumunu kilitleyebiliyor (Laya README)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
IN_COLAB = "google.colab" in sys.modules

import json
import random
import re
import shutil
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyarrow", "scikit-learn", "transformers>=4.48"],
                   check=True)
    from google.colab import drive

    drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/jev-deprem-colab")
else:
    OUT = Path("colab_out")
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_union

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("cihaz:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "(GPU yok, yavaş olur)")
print("çıktı klasörü:", OUT)

# Yerel deneyle aynı sürümler
REV = {
    "laya": "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851",
    "laya-multilingual": "e4e9ddf21a7b1903b7acffd8814ad4307bf63a67",
    "train": "b2be2025606000512e9d43e61d46f1430644a802",
    "test": "c86bc5e4a545890f72914360d16f358bc0a19098",
}

# %% Veri ve ölçümler (yerel common.py ile birebir aynı)
LABELS = ["Enkaz Kaldirma", "Barınma", "Alakasiz", "Yemek", "Isinma", "Giysi",
          "Arama Ekipmani", "Saglik", "Su", "Elektrik Kaynagi", "Lojistik"]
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
_URL = re.compile(r"https?://\S+")
_PHONE = re.compile(r"\+?\d(?:[\s\-]?\d){9,12}")
_MENTION = re.compile(r"@\w+")


def clean(text):
    text = text.replace("[MASK]", "***")
    text = _URL.sub("<url>", text)
    text = _PHONE.sub("<tel>", text)
    text = _MENTION.sub("@kullanici", text)
    return re.sub(r"\s+", " ", text).strip()


def _load(name, repo, file):
    df = pd.read_parquet(hf_hub_download(repo, file, repo_type="dataset", revision=REV[name]))
    texts = [clean(t) for t in df["image_url"]]
    y = np.array([[int(label in set(ls)) for label in LABELS] for ls in df["label"]], dtype=np.int8)
    return texts, y


def load_splits(seed=0, val_frac=0.15, n_small=300):
    tr_x, tr_y = _load("train", "deprem-private/intent_train_v13_anonymized",
                       "data/train-00000-of-00001-9ed7e0e7781e4925.parquet")
    te_x, te_y = _load("test", "deprem-private/intent_test_v13_anonymized",
                       "data/train-00000-of-00001-3fe9eb5ff75d6786.parquet")
    test_set = set(te_x)
    keep = [i for i, t in enumerate(tr_x) if t not in test_set]
    tr_x, tr_y = [tr_x[i] for i in keep], tr_y[keep]
    perm = np.random.RandomState(seed).permutation(len(tr_x))
    n_val = int(len(perm) * val_frac)
    val_i, fit_i = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    small = np.sort(np.random.RandomState(seed + 1).choice(len(te_x), n_small, replace=False))
    return {"train": ([tr_x[i] for i in fit_i], tr_y[fit_i]), "val": ([tr_x[i] for i in val_i], tr_y[val_i]),
            "test": (te_x, te_y), "test_small_idx": small}


def ece(p, y, bins=15):
    p, y = p.ravel(), y.ravel()
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def score(p, y, th=0.5):
    pred = (p >= th).astype(int)
    present = y.sum(0) > 0
    aucs = [roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]
    conf = 1 - np.minimum(p, 1 - p).max(axis=1)
    wrong = ((p >= 0.5).astype(int) != y).any(axis=1)[np.argsort(-conf, kind="stable")]
    err = np.cumsum(wrong) / np.arange(1, len(wrong) + 1)
    return {"macro_f1": float(f1_score(y[:, present], pred[:, present], average="macro", zero_division=0)),
            "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
            "macro_auroc": float(np.mean(aucs)) if aucs else float("nan"),
            "ece": ece(p, y), "brier": float(((p - y) ** 2).mean()),
            "error_at_80pct": float(err[max(0, int(np.ceil(0.8 * len(err))) - 1)])}


def tune_thresholds(p, y):
    """Per-label F1-maximising threshold, fitted only on held-out training data."""
    th = np.full(p.shape[1], 0.5)
    for j in range(p.shape[1]):
        if y[:, j].sum() > 0:
            th[j] = max(np.linspace(0.05, 0.95, 19),
                        key=lambda t: f1_score(y[:, j], (p[:, j] >= t).astype(int), zero_division=0))
    return th


S = load_splits()
tr_x, tr_y = S["train"]
va_x, va_y = S["val"]
te_x, te_y = S["test"]
H2H = S["test_small_idx"][:150]  # yerel kafa kafaya karşılaştırmadaki 150 mesaj
TEST_IDX = np.arange(len(te_x))
if SMOKE:
    tr_x, tr_y, va_x, va_y = tr_x[:8], tr_y[:8], va_x[:8], va_y[:8]
    TEST_IDX, H2H = np.array(H2H[:6]), np.array(H2H[:6])
print(f"eğitim {len(tr_x)}, doğrulama {len(va_x)}, test {len(TEST_IDX)}")

RESULTS = json.loads((OUT / "results_colab.json").read_text(encoding="utf-8")) if (OUT / "results_colab.json").exists() else {}


def report(name, p_test, th=None, extra=None):
    """Score on the local head-to-head messages and on the whole test split; save predictions in local format."""
    y = te_y[TEST_IDX].astype(int)
    pos = {int(i): k for k, i in enumerate(TEST_IDX)}
    h = np.array([pos[int(i)] for i in H2H])
    r = {"h2h": score(p_test[h], y[h]), "full_test": score(p_test, y), **(extra or {})}
    if th is not None:
        r["h2h_tuned_threshold"] = score(p_test[h], y[h], th)
        r["full_test_tuned_threshold"] = score(p_test, y, th)
    RESULTS[name] = r
    np.savez(OUT / f"preds_{name}_test.npz", p=p_test.astype(np.float32), idx=TEST_IDX,
             th=th if th is not None else np.full(len(LABELS), 0.5))
    (OUT / "results_colab.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{name}: kafa kafaya makro-F1 {r['h2h']['macro_f1']:.3f}, tüm test {r['full_test']['macro_f1']:.3f}, "
          f"ECE {r['full_test']['ece']:.3f}")


# %% Laya kodu (model deposundan, yerelde okunmuş sürüm)
code_dir = Path("laya_code")
code_dir.mkdir(exist_ok=True)
for f in ("rl_common.py", "rl_agent_api.py"):
    shutil.copy(hf_hub_download("convaiinnovations/laya", f, revision=REV["laya"]), code_dir / f)
sys.path.insert(0, str(code_dir.resolve()))
from rl_agent_api import RLAgent  # noqa: E402
from rl_common import QTYPES, build_sequence, collate_items, predict_items  # noqa: E402

LAYA_DIR = snapshot_download("convaiinnovations/laya-multilingual", revision=REV["laya-multilingual"])


def fresh_agent():
    agent = RLAgent(LAYA_DIR, device=DEVICE.type)
    agent.model.to(DEVICE)
    return agent


def question(label):
    return {"t": "noul", "ins": f"Does this earthquake message say that {DESCRIPTIONS[label]}?", "crit": None}


def make_items(agent, texts, targets=None, shuffle=False, seed=0):
    """One sequence per (message, label). targets = P(label present); the two options are shuffled for training."""
    rng = random.Random(seed)
    items = []
    for i, text in enumerate(texts):
        for j, label in enumerate(LABELS):
            order = [0, 1]
            if shuffle:
                rng.shuffle(order)
            ids, markers = build_sequence(agent.tok, text, question(label), agent.cfg["max_len"],
                                          agent.cfg["head_max_len"], option_order=order)
            t = [0.5, 0.5] if targets is None else [1 - float(targets[i, j]), float(targets[i, j])]
            items.append({"ids": ids, "markers": markers, "qtype": QTYPES["noul"], "target": [t[k] for k in order],
                          "label": -1, "episode": 0, "ep_step": 0, "ep_len": 1, "src": "deprem"})
    return items


def token_batches(items, max_tokens, rng):
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    out, cur, cur_max = [], [], 0
    for i in order:
        n = len(items[i]["ids"])
        if cur and max(cur_max, n) * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, n)
    if cur:
        out.append(cur)
    rng.shuffle(out)
    return out


def finetune(agent, items, epochs=1, lr_enc=2e-5, lr_head=1e-4, max_tokens=8192, act_weight=0.5, seed=0):
    """Log-score (a proper scoring rule) on the answer + act/escalate head trained to flag its own mistakes."""
    model = agent.model
    model.train()
    model.encoder.get_input_embeddings().weight.requires_grad_(False)  # the 256k-token vocabulary stays fixed
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": lr_enc}, {"params": head, "lr": lr_head}], weight_decay=0.01)
    rng = random.Random(seed)
    plan = [b for _ in range(epochs) for b in token_batches(items, max_tokens, rng)]
    warm = max(1, int(0.05 * len(plan)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 1 - s / len(plan)))
    amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    t0 = time.time()
    for step, idx in enumerate(plan):
        b = collate_items([[items[i] for i in idx]], agent.tok.pad_token_id)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp):
            logits, act = model(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["marker_pos"].to(DEVICE),
                                b["marker_mask"].to(DEVICE), b["qtype"].to(DEVICE))
        target = b["target"].to(DEVICE)
        loss_answer = -(target * torch.log_softmax(logits.float(), -1)).sum(-1).mean()
        escalate = (logits.argmax(-1) != target.argmax(-1)).long()  # act head: 0 = act, 1 = escalate
        loss = loss_answer + act_weight * F.cross_entropy(act.float(), escalate)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(enc + head, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 100 == 0 or step == len(plan) - 1:
            print(f"  adım {step + 1}/{len(plan)}  kayıp {loss_answer.item():.4f}  {time.time() - t0:.0f} sn", flush=True)
    model.eval()


def predict(agent, texts):
    items = make_items(agent, texts)
    out = predict_items(agent.model, items, pad_id=agent.tok.pad_token_id, device=DEVICE,
                        max_tokens=16384 if DEVICE.type == "cuda" else 8192, use_amp=DEVICE.type == "cuda",
                        dtype=torch.float16)
    agent.model.eval()
    logits = np.stack([o["logits"] for o in out]).reshape(len(texts), len(LABELS), 2)
    act = np.stack([o["act"][0] for o in out]).reshape(len(texts), len(LABELS))
    return logits, act


def probs(logits, T=1.0):
    z = logits / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e[..., 1] / e.sum(-1)


def fit_temperature(logits, y):
    """One temperature for the (noul, 2 options) bucket, the refit the Laya README asks for."""
    def nll(T):
        p = np.clip(probs(logits, T), 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    return float(min(np.exp(np.linspace(np.log(0.05), np.log(20), 121)), key=nll))


def act_head_auroc(p, act, y):
    correct = ((p >= 0.5).astype(int) == y).ravel()
    return float(roc_auc_score(correct, act.ravel())) if 0 < correct.mean() < 1 else float("nan")


def save_agent(agent, path, T):
    path.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    save_file({k: v.contiguous().cpu() for k, v in agent.model.state_dict().items()}, str(path / "model.safetensors"))
    cfg = dict(agent.cfg, temperature_by_options={"noul:2": T})
    (path / "rl_agent_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for sub in ("tokenizer", "encoder"):
        shutil.copytree(Path(LAYA_DIR) / sub, path / sub, dirs_exist_ok=True)


# %% A. Laya + insan etiketleri
if RUN_A:
    agent = fresh_agent()
    finetune(agent, make_items(agent, tr_x, tr_y, shuffle=True), epochs=EPOCHS)
    lv, _ = predict(agent, va_x)
    T = fit_temperature(lv, va_y)
    th = tune_thresholds(probs(lv, T), va_y)
    lt, at = predict(agent, [te_x[i] for i in TEST_IDX])
    pt = probs(lt, T)
    report("laya_ft_human", pt, th, {"temperature": T, "act_head_auroc": act_head_auroc(pt, at, te_y[TEST_IDX]),
                                     "mean_act_prob": float(at.mean())})
    if SAVE_MODEL and not SMOKE:
        save_agent(agent, OUT / "laya_ft_human_model", T)
    del agent
    torch.cuda.empty_cache() if DEVICE.type == "cuda" else None

# %% B1. LLM öğretmen: Ollama ile Qwen3-8B (yerel deneyle aynı model ve istem)
PARALLEL = 4 if TEACHER_THINK else 8
NUM_CTX = 4096 if TEACHER_THINK else 2048
SYSTEM = (
    "You are a disaster-response triage classifier. Read a Turkish message posted after the 2023 earthquakes in Turkey. "
    "For every label, give the probability (0 to 1) that the label applies. Labels can co-occur. "
    "'Alakasiz' means the message is not an aid request.\nLabels:\n"
    + "\n".join(f"- {label}: {DESCRIPTIONS[label]}" for label in LABELS)
    + "\nAnswer with one JSON object only, mapping every label name above to a number between 0 and 1."
)


def start_ollama():
    if IN_COLAB and shutil.which("ollama") is None:
        subprocess.run("apt-get -qq install -y pciutils zstd > /dev/null && curl -fsSL https://ollama.com/install.sh | sh",
                       shell=True, check=True)
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
    except Exception:
        env = dict(os.environ, OLLAMA_NUM_PARALLEL=str(PARALLEL), OLLAMA_KEEP_ALIVE="-1")
        subprocess.Popen(["ollama", "serve"], env=env, stdout=open("ollama.log", "w"), stderr=subprocess.STDOUT)
        for _ in range(60):
            try:
                urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
                break
            except Exception:
                time.sleep(2)
    print(f"{TEACHER} indiriliyor (yaklaşık 5 GB)...", flush=True)
    subprocess.run(["ollama", "pull", TEACHER], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)


def call(text):
    body = {"model": TEACHER, "stream": False, "think": TEACHER_THINK,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            "options": {"temperature": 0, "num_ctx": NUM_CTX}}
    for attempt in range(3):
        try:
            req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=1800) as r:
                return json.loads(r.read()), time.perf_counter() - t0
        except Exception as e:  # a dropped connection should not stop a long labelling run
            if attempt == 2:
                raise
            print("  yeniden deneniyor:", e)
            time.sleep(5)


def parse(content):
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        return np.zeros(len(LABELS)), ["no_json"]
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return np.zeros(len(LABELS)), ["bad_json"]
    p, problems = np.zeros(len(LABELS)), []
    for j, label in enumerate(LABELS):
        v = obj.get(label)
        if v is None:
            problems.append("missing_label")
        elif not isinstance(v, (int, float)) or isinstance(v, bool):
            problems.append("not_a_number")
        elif not 0 <= v <= 1:
            problems.append("out_of_range")
            p[j] = min(max(v, 0), 1)
        else:
            p[j] = v
    if set(obj) - set(LABELS):
        problems.append("unknown_label")
    return p, sorted(set(problems))


def label_with_teacher(texts, keys, path):
    """Parallel labelling with a JSONL file on Drive, so a dropped session resumes where it stopped."""
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["key"]] = rec
    todo = [(k, t) for k, t in zip(keys, texts) if k not in done]
    print(f"öğretmen: {len(done)} hazır, {len(todo)} kaldı")
    t0 = time.time()
    with ThreadPoolExecutor(PARALLEL) as ex, path.open("a", encoding="utf-8") as f:
        futures = {ex.submit(call, t): k for k, t in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            res, sec = fut.result()
            p, problems = parse(res["message"].get("content", ""))
            rec = {"key": futures[fut], "p": p.tolist(), "problems": problems, "seconds": sec,
                   "output_tokens": res.get("eval_count")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[rec["key"]] = rec
            if n % 100 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)}  {el / 60:.1f} dk, kalan ~{el / n * (len(todo) - n) / 60:.0f} dk", flush=True)
    return np.array([done[k]["p"] for k in keys]), [done[k]["problems"] for k in keys]


if RUN_B:
    start_ollama()
    mode = "think" if TEACHER_THINK else "nothink"
    n_teach = min(N_TEACH, len(tr_x)) if not SMOKE else 4
    teach_rows = np.sort(np.random.RandomState(7).choice(len(tr_x), n_teach, replace=False))
    P_teach, prob_teach = label_with_teacher([tr_x[i] for i in teach_rows], [f"train:{i}" for i in teach_rows],
                                             OUT / f"teacher_{mode}_train.jsonl")
    h2h_small = H2H if not SMOKE else H2H[:3]
    P_h2h, prob_h2h = label_with_teacher([te_x[i] for i in h2h_small], [f"test:{i}" for i in h2h_small],
                                         OUT / f"teacher_{mode}_test.jsonl")
    y_teach = tr_y[teach_rows]
    RESULTS["teacher"] = {
        "model": TEACHER, "think": TEACHER_THINK, "n_train_labelled": int(n_teach),
        "agreement_with_humans_on_train_macro_f1": score(P_teach, y_teach.astype(int))["macro_f1"],
        "h2h_on_colab": score(P_h2h, te_y[h2h_small].astype(int)),
        "violation_rate": float(np.mean([bool(p) for p in prob_teach])),
    }
    print("öğretmenin eğitim mesajlarında insan etiketine uyumu, makro-F1:",
          round(RESULTS["teacher"]["agreement_with_humans_on_train_macro_f1"], 3))
    # Etiketsiz senaryo: kalibrasyon ve eşik de öğretmen etiketli mesajların %10'undan seçilir
    rng = np.random.RandomState(8)
    hold = np.zeros(n_teach, bool)
    hold[rng.choice(n_teach, max(1, n_teach // 10), replace=False)] = True

# %% B2. Öğrenci 1: TF-IDF, öğretmenin olasılıklarıyla (yumuşak etiket)
if RUN_B:
    vec = make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                     TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True))
    X_all = vec.fit_transform(tr_x)  # etiketsiz metin serbest: sözlük tüm eğitim metninden
    Xt = vec.transform([te_x[i] for i in TEST_IDX])
    X_fit, X_hold = X_all[teach_rows[~hold]], X_all[teach_rows[hold]]

    def soft_lr(X, P, balanced):
        """Each message appears twice: as positive with weight p and as negative with weight 1 - p."""
        models = []
        for j in range(P.shape[1]):
            pj = P[:, j]
            if pj.max() < 1e-6 or pj.min() > 1 - 1e-6:
                models.append(None)
                continue
            pi = pj.mean()
            wp, wn = (pj / pi, (1 - pj) / (1 - pi)) if balanced else (pj, 1 - pj)
            models.append(LogisticRegression(C=16.0, max_iter=3000).fit(
                sp.vstack([X, X]), np.r_[np.ones(len(pj)), np.zeros(len(pj))], sample_weight=np.r_[wp, wn]))
        return models

    def lr_predict(models, X):
        return np.stack([np.zeros(X.shape[0]) if m is None else m.predict_proba(X)[:, 1] for m in models], 1)

    for balanced, name in ((False, "tfidf_llm_soft"), (True, "tfidf_llm_soft_bal")):
        models = soft_lr(X_fit, P_teach[~hold], balanced)
        th = tune_thresholds(lr_predict(models, X_hold), (P_teach[hold] >= 0.5).astype(int))
        report(name, lr_predict(models, Xt), th, {"n_llm_labels": int((~hold).sum()), "human_labels": 0})

    # Karşılaştırma: aynı mesajlar, insan etiketiyle (dengeli ağırlık)
    Y_fit = tr_y[teach_rows[~hold]]
    models = [LogisticRegression(C=16.0, max_iter=3000, class_weight="balanced").fit(X_fit, Y_fit[:, j])
              if 0 < Y_fit[:, j].sum() < len(Y_fit) else None for j in range(len(LABELS))]
    report("tfidf_human_same_msgs", lr_predict(models, Xt), None, {"human_labels": int((~hold).sum())})

# %% B3. Öğrenci 2: Laya, öğretmenin olasılıklarıyla
if RUN_B:
    agent = fresh_agent()
    fit_rows = teach_rows[~hold]
    finetune(agent, make_items(agent, [tr_x[i] for i in fit_rows], P_teach[~hold], shuffle=True), epochs=EPOCHS)
    lh, _ = predict(agent, [tr_x[i] for i in teach_rows[hold]])
    T = fit_temperature(lh, P_teach[hold])
    th = tune_thresholds(probs(lh, T), (P_teach[hold] >= 0.5).astype(int))
    lt, at = predict(agent, [te_x[i] for i in TEST_IDX])
    pt = probs(lt, T)
    report("laya_ft_llm", pt, th, {"temperature": T, "act_head_auroc": act_head_auroc(pt, at, te_y[TEST_IDX]),
                                   "n_llm_labels": int(len(fit_rows)), "human_labels": 0})
    del agent

# %% Özet tablo
rows = [("Sıfır atış Laya (yerel)", 0.228), ("Qwen3-8B düşünmeden, öğretmen (yerel)", 0.620),
        ("TF-IDF insan etiketi, 6.857 (yerel)", 0.769), ("deprem-ml BERT 2023 (yerel)", 0.889)]
print("| sistem | kafa kafaya makro-F1 | ayarlı eşikle | tüm test makro-F1 | tüm test ECE |")
print("|---|---|---|---|---|")
for name, v in rows:
    print(f"| {name} | {v:.3f} | | | |")
for name, r in RESULTS.items():
    if name == "teacher":
        continue
    tuned = r.get("h2h_tuned_threshold", {}).get("macro_f1")
    print(f"| {name} | {r['h2h']['macro_f1']:.3f} | {'' if tuned is None else f'{tuned:.3f}'} | "
          f"{r['full_test']['macro_f1']:.3f} | {r['full_test']['ece']:.3f} |")
if "teacher" in RESULTS:
    print("\nöğretmen, Colab'da aynı 150 mesaj: makro-F1", round(RESULTS["teacher"]["h2h_on_colab"]["macro_f1"], 3),
          "| şema ihlali oranı", round(RESULTS["teacher"]["violation_rate"], 3))
