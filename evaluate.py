"""Score every system on the same messages, write results/metrics.json + results/tables.md, draw the figures."""
import json

import matplotlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, FuncFormatter, NullLocator  # noqa: E402

from common import LABELS, RESULTS, ece, load_splits, reliability, risk_coverage, score  # noqa: E402

S = load_splits()
Y = S["test"][1].astype(int)
SMALL = S["test_small_idx"]
TIMING = json.loads((RESULTS / "timing.json").read_text(encoding="utf-8"))

# key, prediction split, display name, group
SYSTEMS = [
    ("tfidf_lr", "test", "TF-IDF + LR", "Sistem 1 · eğitimli"),
    ("deprem_bert_2023", "test", "deprem-ml BERT (2023)", "Sistem 1 · eğitimli"),
    ("berturk_own", "test", "BERTurk (bizim)", "Sistem 1 · eğitimli"),
    ("rules", "test", "Anahtar kelime kuralı", "Kural · eğitimsiz"),
    ("laya_zeroshot", "test_small", "Tipli model (eğitimsiz)", "Sistem 1 · sıfır atış"),
    ("llm_qwen3-8b_nothink", "test_small", "Dil modeli (düşünmeden)", "Sistem 2 · dil modeli"),
    ("llm_qwen3-8b_fewshot", "test_small", "Dil modeli (örnekli yönerge)", "Sistem 2 · dil modeli"),
    ("llm_qwen3-8b_think", "test_small", "Dil modeli (düşünerek)", "Sistem 2 · dil modeli"),
    # Colab step (import_colab.py): fine-tuning and distillation
    ("laya_ft_human", "test", "Tipli model + insan etiketi", "Sistem 1 · eğitimli"),
    ("tfidf_human_same_msgs", "test", "TF-IDF, aynı mesajlar insan etiketiyle", "Sistem 1 · eğitimli"),
    ("tfidf_llm_soft", "test", "TF-IDF + dil modeli etiketi", "Sistem 1 · eğitimli"),
    ("tfidf_llm_soft_bal", "test", "TF-IDF + dil modeli etiketi (dengeli)", "Sistem 1 · eğitimli"),
    ("laya_ft_llm", "test", "Tipli model + dil modeli etiketi", "Sistem 1 · eğitimli"),
]
ZERO_SHOT = {"laya_zeroshot", "llm_qwen3-8b_nothink", "llm_qwen3-8b_think", "llm_qwen3-8b_fewshot"}
LLM_LABELLED = {"tfidf_llm_soft", "tfidf_llm_soft_bal", "laya_ft_llm"}  # trained without a single human label
# the figures show a curated subset; tables list every system
SCATTER_KEYS = ["tfidf_lr", "berturk_own", "deprem_bert_2023", "rules", "laya_zeroshot", "laya_ft_human",
                "llm_qwen3-8b_nothink", "llm_qwen3-8b_fewshot", "tfidf_llm_soft", "laya_ft_llm"]
CAL_KEYS = ["tfidf_lr", "berturk_own", "deprem_bert_2023", "laya_zeroshot"]  # one row in the report


def load(key, split):
    f = RESULTS / f"preds_{key}_{split}.npz"
    if not f.exists():
        return None, None
    z = np.load(f)
    th = z["th"] if "th" in z.files and not np.allclose(z["th"], 0.5) else None
    return dict(zip(z["idx"].tolist(), z["p"])), th


PRED, TH = {}, {}
for _k, _s, _, _ in SYSTEMS:
    PRED[_k], TH[_k] = load(_k, _s)


def rows(key, idx):
    return np.array([PRED[key][int(i)] for i in idx], dtype=float)


def crossfit_platt(p, y, folds=5, seed=0):
    """Light calibration fitted on held-out folds of messages: slope on logit(p) plus one intercept per label."""
    n, k = p.shape
    z = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    feats = np.concatenate([z.reshape(-1, 1), np.tile(np.eye(k), (n, 1))], 1).reshape(n, k, k + 1)
    out = np.zeros_like(p)
    fold = np.random.RandomState(seed).permutation(n) % folds
    for f in range(folds):
        tr, te = fold != f, fold == f
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(feats[tr].reshape(-1, k + 1), y[tr].ravel())
        out[te] = clf.predict_proba(feats[te].reshape(-1, k + 1))[:, 1].reshape(-1, k)
    return out


def bootstrap(p, y, fn, n=1000, seed=0):
    rng = np.random.RandomState(seed)
    vals = [fn(p[s], y[s]) for s in (rng.randint(0, len(y), len(y)) for _ in range(n))]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def macro_f1(p, y):
    keep = y.sum(0) > 0
    return f1_score(y[:, keep], (p[:, keep] >= 0.5).astype(int), average="macro", zero_division=0)


def seconds(key, split):
    return TIMING[f"{key}/{split}"]["seconds_per_msg"]


def evaluate_subset(idx, keys):
    y = Y[idx]
    out = {}
    for key in keys:
        split = next(s for k, s, _, _ in SYSTEMS if k == key)
        p = rows(key, idx)
        variants = {"raw": p}
        if key in ZERO_SHOT:
            variants["calibrated"] = crossfit_platt(p, y)
        for v, pv in variants.items():
            r = score(pv, y)
            if v == "calibrated":  # fold-wise maps reorder messages across folds; ranking quality is the raw one
                r["macro_auroc"] = float("nan")
            r["macro_f1_ci95"] = bootstrap(pv, y, macro_f1)
            r["ece_ci95"] = bootstrap(pv, y, ece)
            r["seconds_per_msg"] = seconds(key, split)
            if v == "raw" and TH[key] is not None:  # thresholds chosen on held-out training data in Colab
                r["macro_f1_tuned_threshold"] = score(pv, y, TH[key])["macro_f1"]
            out[f"{key}/{v}"] = r
    return out


def available(idx):
    return [k for k, _, _, _ in SYSTEMS if PRED[k] is not None and all(int(i) in PRED[k] for i in idx)]


def n_done(key):
    return 0 if PRED[key] is None else sum(int(i) in PRED[key] for i in SMALL)


results = {"n_test": int(len(Y))}
n_h2h = n_done("llm_qwen3-8b_nothink")
n_think = n_done("llm_qwen3-8b_think")
H2H, THINK = SMALL[:n_h2h], SMALL[:n_think]
results["head_to_head"] = {"n_messages": int(n_h2h), "scores": evaluate_subset(H2H, available(H2H))}
results["think_vs_nothink"] = {"n_messages": int(n_think), "scores": evaluate_subset(THINK, available(THINK))}
FULL = [k for k, s, _, _ in SYSTEMS if s == "test" and PRED[k] is not None and len(PRED[k]) == len(Y)]
results["full_test_supervised"] = {k: score(rows(k, np.arange(len(Y))), Y) for k in FULL}


def micro_f1(p, y):
    return f1_score(y, (p >= 0.5).astype(int), average="micro", zero_division=0)


def paired_diff(pa, pb, y, fn, n=2000, seed=0):
    """Point estimate and 95% interval of fn(a) - fn(b), resampling the same messages for both systems."""
    rng = np.random.RandomState(seed)
    d = []
    for _ in range(n):
        s = rng.randint(0, len(y), len(y))
        d.append(fn(pa[s], y[s]) - fn(pb[s], y[s]))
    return [float(fn(pa, y) - fn(pb, y)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


if n_think:
    pt, pn, yt = rows("llm_qwen3-8b_think", THINK), rows("llm_qwen3-8b_nothink", THINK), Y[THINK]
    results["think_vs_nothink"]["think_minus_nothink"] = {
        "macro_f1": paired_diff(pt, pn, yt, macro_f1), "micro_f1": paired_diff(pt, pn, yt, micro_f1)}


def macro_f1_at(p, y, th):
    keep = y.sum(0) > 0
    return f1_score(y[:, keep], (p >= th).astype(int)[:, keep], average="macro", zero_division=0)


def paired_diff_th(a, b, idx, n=2000, seed=0, tuned=True):
    """macro-F1(a) - macro-F1(b) on the same messages; each system at its own thresholds (0.5 if it has none,
    or always 0.5 with tuned=False)."""
    y = Y[idx]
    pa, pb = rows(a, idx), rows(b, idx)
    ta = TH[a] if tuned and TH[a] is not None else 0.5
    tb = TH[b] if tuned and TH[b] is not None else 0.5
    rng = np.random.RandomState(seed)
    d = []
    for _ in range(n):
        s = rng.randint(0, len(y), len(y))
        d.append(macro_f1_at(pa[s], y[s], ta) - macro_f1_at(pb[s], y[s], tb))
    return [float(macro_f1_at(pa, y, ta) - macro_f1_at(pb, y, tb)), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5))]


# Colab step: paired comparisons on the head-to-head messages
PAIRS = {
    "finetune_effect": ("laya_ft_human", "laya_zeroshot"),        # what task data does to the typed model
    "finetuned_typed_vs_tfidf": ("laya_ft_human", "tfidf_lr"),
    "student_vs_teacher": ("tfidf_llm_soft", "llm_qwen3-8b_nothink"),  # distillation, 0 human labels
    "llm_labels_vs_human_labels": ("tfidf_llm_soft", "tfidf_human_same_msgs"),  # same 2,700 messages
    "own_berturk_vs_2023_bert": ("berturk_own", "deprem_bert_2023"),
    "own_berturk_vs_llm": ("berturk_own", "llm_qwen3-8b_nothink"),
    "own_berturk_vs_tfidf": ("berturk_own", "tfidf_lr"),
    "rules_vs_llm": ("rules", "llm_qwen3-8b_nothink"),
    "fewshot_vs_zeroshot_llm": ("llm_qwen3-8b_fewshot", "llm_qwen3-8b_nothink"),
    "tfidf_vs_llm": ("tfidf_lr", "llm_qwen3-8b_nothink"),
    "tfidf_vs_fewshot_llm": ("tfidf_lr", "llm_qwen3-8b_fewshot"),
    "own_berturk_vs_fewshot_llm": ("berturk_own", "llm_qwen3-8b_fewshot"),
}
UNTUNED = {"own_berturk_vs_2023_bert", "own_berturk_vs_llm", "own_berturk_vs_tfidf", "rules_vs_llm",
           "fewshot_vs_zeroshot_llm", "own_berturk_vs_fewshot_llm", "tfidf_vs_llm", "tfidf_vs_fewshot_llm"}  # compared as in the 0.5 table
results["paired_macro_f1"] = {k: paired_diff_th(a, b, H2H, tuned=k not in UNTUNED) for k, (a, b) in PAIRS.items()
                              if PRED[a] is not None and PRED[b] is not None}
colab_path = RESULTS / "colab_results_colab.json"
if colab_path.exists() and PRED["laya_ft_human"] is not None:
    colab = json.loads(colab_path.read_text(encoding="utf-8"))
    ft = rows("laya_ft_human", np.arange(len(Y)))
    ok = ((ft >= 0.5).astype(int) == Y).ravel()
    results["laya_ft_act_head"] = {
        "auroc_act_prob_vs_correct": colab["laya_ft_human"]["act_head_auroc"],  # act probabilities stayed in Colab
        "auroc_confidence_vs_correct": float(roc_auc_score(ok, np.abs(ft - 0.5).ravel())),
        "mean_act_prob": colab["laya_ft_human"]["mean_act_prob"],
    }
    results["teacher_colab"] = colab["teacher"]

# Laya's own act/escalate head: does P(act) separate right from wrong decisions better than plain confidence?
raw = np.load(RESULTS / "laya_test_small_raw.npz")
lay_idx = raw["idx"]
lay_p = rows("laya_zeroshot", lay_idx)
correct = ((lay_p >= 0.5).astype(int) == Y[lay_idx]).ravel()
results["laya_act_head"] = {
    "auroc_act_prob_vs_correct": float(roc_auc_score(correct, raw["act"].ravel())),
    "auroc_confidence_vs_correct": float(roc_auc_score(correct, np.abs(lay_p - 0.5).ravel())),
    "mean_act_prob": float(raw["act"].mean()),
}

# LLM output problems
for key in ("llm_qwen3-8b_nothink", "llm_qwen3-8b_think", "llm_qwen3-8b_fewshot"):
    f = RESULTS / f"{key}.jsonl"
    if f.exists():
        recs = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
        kinds = {}
        for r in recs:
            for pr in r["problems"]:
                kinds[pr] = kinds.get(pr, 0) + 1
        results[f"{key}_output"] = {
            "n": len(recs),
            "violation_rate": float(np.mean([bool(r["problems"]) for r in recs])),
            "violations_by_kind": kinds,
            "mean_output_tokens": float(np.mean([r["output_tokens"] or 0 for r in recs])),
            "mean_seconds": float(np.mean([r["seconds"] for r in recs])),
        }

(RESULTS / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

# ----------------------------------------------------------------------------- tables
NAME = {k: n for k, _, n, _ in SYSTEMS}
GROUP = {k: g for k, _, _, g in SYSTEMS}


def table(block):
    lines = ["| sistem | grup | makro-F1 [%95 GA] | ayarlı eşikle | mikro-F1 | makro-AUROC | ECE | Brier | "
             "%80 kapsamda hata | sn/mesaj |", "|---|---|---|---|---|---|---|---|---|---|"]
    for key_v, r in block["scores"].items():
        key, v = key_v.split("/")
        name = NAME[key] + (" + kalibrasyon" if v == "calibrated" else "")
        group = GROUP[key] + (" (0 insan etiketi)" if key in LLM_LABELLED else "")
        lo, hi = r["macro_f1_ci95"]
        auroc = "–" if np.isnan(r["macro_auroc"]) else f"{r['macro_auroc']:.3f}"
        tuned = f"{r['macro_f1_tuned_threshold']:.3f}" if "macro_f1_tuned_threshold" in r else "–"
        lines.append(f"| {name} | {group} | {r['macro_f1']:.3f} [{lo:.2f}–{hi:.2f}] | {tuned} | {r['micro_f1']:.3f} | "
                     f"{auroc} | {r['ece']:.3f} | {r['brier']:.3f} | {r['error_at_80pct']:.2f} | "
                     f"{r['seconds_per_msg']:.3f} |")
    return "\n".join(lines)


md = [f"## Kafa kafaya ({results['head_to_head']['n_messages']} test mesajı)", table(results["head_to_head"]), "",
      f"## Düşünme etkisi ({results['think_vs_nothink']['n_messages']} test mesajı)", table(results["think_vs_nothink"]), "",
      f"## Tüm test ({results['n_test']} mesaj, sadece eğitimli modeller)",
      "| sistem | makro-F1 | mikro-F1 | makro-AUROC | ECE |", "|---|---|---|---|---|"]
for k, r in results["full_test_supervised"].items():
    md.append(f"| {NAME[k]} | {r['macro_f1']:.3f} | {r['micro_f1']:.3f} | {r['macro_auroc']:.3f} | {r['ece']:.3f} |")
(RESULTS / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
print(json.dumps({k: v for k, v in results.items() if k.endswith("_output") or k == "laya_act_head"}, indent=2))
print("think - nothink:", results["think_vs_nothink"].get("think_minus_nothink"))
print("paired macro-F1 differences:", json.dumps(results.get("paired_macro_f1"), indent=1))
print("fine-tuned Laya act head:", results.get("laya_ft_act_head"))

# ----------------------------------------------------------------------------- figures
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
GROUP_COLOR = {"Sistem 1 · eğitimli": "#2a78d6", "Sistem 1 · sıfır atış": "#eb6834", "Sistem 2 · dil modeli": "#1baf7a",
               "Kural · eğitimsiz": "#52514e"}
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))  # Turkish decimal comma on the axes


def style(ax):
    ax.xaxis.set_major_formatter(COMMA)
    ax.yaxis.set_major_formatter(COMMA)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def log_ticks(ax, ticks, labels):
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter(labels))
    ax.xaxis.set_minor_locator(NullLocator())


# one colour per group in every figure; systems inside a group differ by line style or marker shape
LINE_STYLE = {"tfidf_lr": "-", "deprem_bert_2023": "--", "berturk_own": "-.", "laya_ft_human": ":",
              "laya_zeroshot": "-", "llm_qwen3-8b_nothink": "-"}
MARKER = {k: ("D" if k in LLM_LABELLED else "o") for k, _, _, _ in SYSTEMS}


block = results["head_to_head"]["scores"]
H2H_KEYS = [k for k in SCATTER_KEYS if f"{k}/raw" in block]

# 1) speed vs quality: filled marker = 0.5 threshold; ring = thresholds chosen on training data (no test labels)
fig, ax = plt.subplots(figsize=(8, 4.8))
style(ax)
placed = []  # (log10 x, label y) of labels already drawn, to keep neighbouring labels apart
for key in sorted(H2H_KEYS, key=lambda k: -block[f"{k}/raw"]["macro_f1"]):
    r, g = block[f"{key}/raw"], GROUP[key]
    x, y = r["seconds_per_msg"], r["macro_f1"]
    ax.scatter(x, y, s=70, color=GROUP_COLOR[g], marker=MARKER[key], zorder=3, edgecolor=SURFACE, linewidth=2)
    if "macro_f1_tuned_threshold" in r:
        yt = r["macro_f1_tuned_threshold"]
        ax.plot([x, x], [y, yt], color=GROUP_COLOR[g], linewidth=1, zorder=2)
        ax.scatter(x, yt, s=70, facecolor=SURFACE, edgecolor=GROUP_COLOR[g], marker=MARKER[key], linewidth=1.8,
                   zorder=3)
    ly = y
    while any(abs(np.log10(x) - px) < 0.8 and abs(ly - py) < 0.045 for px, py in placed):
        ly -= 0.045
    placed.append((np.log10(x), ly))
    left = key == "deprem_bert_2023"
    ax.annotate(NAME[key], (x, y), xytext=(x / 1.35 if left else x * 1.35, (y if left else ly) - 0.012),
                textcoords="data", color=INK2, fontsize=9, ha="right" if left else "left")
ax.set_xscale("log")
ax.set_xlim(0.0001, 200)
log_ticks(ax, [0.0001, 0.001, 0.01, 0.1, 1, 10, 100], ["0,1 ms", "1 ms", "10 ms", "100 ms", "1 sn", "10 sn", "100 sn"])
ax.set_ylim(0, 1.03)
ax.set_xlabel("mesaj başına süre, bu bilgisayarın CPU'sunda (log ölçek)")
ax.set_ylabel("makro-F1")
ax.set_title(f"Hız ve doğruluk: {results['head_to_head']['n_messages']} deprem mesajı", loc="left", color=INK, fontsize=12)
handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=c, label=g) for g, c in GROUP_COLOR.items()]
if any(k in LLM_LABELLED for k in H2H_KEYS):
    handles.append(plt.Line2D([], [], marker="D", linestyle="", markersize=7, color=MUTED,
                              label="elmas: dil modeli etiketiyle eğitildi"))
if any("macro_f1_tuned_threshold" in block[f"{k}/raw"] for k in H2H_KEYS):
    handles.append(plt.Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=SURFACE,
                              markeredgecolor=MUTED, markeredgewidth=1.8, label="halka: eğitim verisinden seçilen eşik"))
ax.legend(handles=handles, frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
fig.tight_layout()
fig.savefig(RESULTS / "fig_hiz_dogruluk.png", dpi=160, bbox_inches="tight")

# 2) calibration, one small panel per system (raw probabilities)
keys = [k for k in CAL_KEYS if f"{k}/raw" in block]
ncol = 3 if len(keys) in (5, 6) else min(4, len(keys))
nrow = int(np.ceil(len(keys) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 3.3 * nrow), sharey=True, squeeze=False)
for ax in axes.ravel()[len(keys):]:
    ax.set_visible(False)
for ax, key in zip(axes.ravel(), keys):
    style(ax)
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="--")
    pts = [pt for pt in reliability(rows(key, H2H), Y[H2H]) if pt[2] >= 10]  # skip bins with < 10 decisions
    ax.plot([a for a, _, _ in pts], [b for _, b, _ in pts], color="#2a78d6", linewidth=2, marker="o", markersize=5)
    ax.set_title(f"{NAME[key]}\nECE {block[key + '/raw']['ece']:.3f}".replace(".", ","), fontsize=9, color=INK, loc="left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("modelin verdiği olasılık", fontsize=8)
for row in axes:
    row[0].set_ylabel("gerçekleşme oranı")
fig.suptitle("Kalibrasyon: çizgi köşegene ne kadar yakınsa olasılıklar o kadar dürüst", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig(RESULTS / "fig_kalibrasyon.png", dpi=160, bbox_inches="tight")

# 3) risk-coverage: send the least confident messages to a human, how many errors remain?
fig, ax = plt.subplots(figsize=(8, 4.6))
style(ax)
ends = []
RC_KEYS = [k for k in ("tfidf_lr", "berturk_own", "deprem_bert_2023", "laya_ft_human", "laya_zeroshot",
                      "llm_qwen3-8b_nothink") if f"{k}/raw" in block]
for key in RC_KEYS:
    cov, err, _ = risk_coverage(rows(key, H2H), Y[H2H])
    start = int(np.ceil(0.05 * len(cov)))  # the first few messages are too few to read a rate from
    ax.plot(cov[start:], err[start:], color=GROUP_COLOR[GROUP[key]], linestyle=LINE_STYLE.get(key, "-"),
            linewidth=2, label=NAME[key])
    ends.append([err[-1], NAME[key]])
ends.sort()
for j in range(1, len(ends)):  # keep direct labels at least 0.04 apart
    ends[j][0] = max(ends[j][0], ends[j - 1][0] + 0.04)
for y_end, name in ends:
    ax.annotate(name, (1.0, y_end), xytext=(6, 0), textcoords="offset points", va="center", color=INK2, fontsize=9,
                annotation_clip=False)
ax.set_xlabel("otomatik işlenen mesaj oranı (kalanı insana gider)")
ax.set_ylabel("otomatik işlenenlerde hatalı mesaj oranı")
ax.set_title("Emin değilse insana sor: kapsam ve hata", loc="left", color=INK, fontsize=12)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
fig.tight_layout()
fig.savefig(RESULTS / "fig_kapsam_hata.png", dpi=160, bbox_inches="tight")

# 4) learning curve: how many labelled messages the small model needs to pass the zero-shot systems
lc_path = RESULTS / "learning_curve.json"
if lc_path.exists() and results["head_to_head"]["n_messages"] == 150:
    lc = json.loads(lc_path.read_text(encoding="utf-8"))
    results["learning_curve"] = lc
    fig, ax = plt.subplots(figsize=(8, 4.4))
    style(ax)
    n = [r["n_labelled"] for r in lc]
    ax.fill_between(n, [min(r["macro_f1_h2h"]) for r in lc], [max(r["macro_f1_h2h"]) for r in lc],
                    color=GROUP_COLOR["Sistem 1 · eğitimli"], alpha=0.15, linewidth=0)
    m = [float(np.mean(r["macro_f1_h2h"])) for r in lc]
    ax.plot(n, m, color=GROUP_COLOR["Sistem 1 · eğitimli"], linewidth=2, marker="o", markersize=5)
    ax.annotate("TF-IDF + LR (dengeli sınıf ağırlığı), N etiketli mesajla", (n[-1], m[-1]), xytext=(-8, 8),
                textcoords="offset points",
                ha="right", color=INK2, fontsize=9)
    for key in ("llm_qwen3-8b_nothink", "laya_zeroshot"):
        v = block[f"{key}/raw"]["macro_f1"]
        ax.axhline(v, color=GROUP_COLOR[GROUP[key]], linewidth=1.5, linestyle="--")
        ax.annotate(f"{NAME[key]}, sıfır atış: {v:.2f}".replace(".", ","), (n[0], v), xytext=(0, 5), textcoords="offset points",
                    color=INK2, fontsize=9)
    student = block.get("tfidf_llm_soft/raw", {})
    if "macro_f1_tuned_threshold" in student:  # the same model family trained on LLM labels only
        v = student["macro_f1_tuned_threshold"]
        ax.axhline(v, color=GROUP_COLOR["Sistem 1 · eğitimli"], linewidth=1.5, linestyle="-.")
        ax.annotate(f"TF-IDF + dil modeli etiketi, 0 insan etiketi: {v:.2f}".replace(".", ","), (n[0], v), xytext=(0, -13),
                    textcoords="offset points", ha="left", color=INK2, fontsize=9)
    ax.set_xscale("log")
    log_ticks(ax, n, [f"{v:,}".replace(",", ".") for v in n])
    ax.set_ylim(0, 1)
    ax.set_xlabel("insan etiketli eğitim mesajı sayısı (log ölçek)")
    ax.set_ylabel("makro-F1, aynı 150 test mesajı")
    ax.set_title("Küçük model kaç etiketle sıfır atış modelleri geçiyor?", loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_etiket_egrisi.png", dpi=160, bbox_inches="tight")
    (RESULTS / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print("figures written")
