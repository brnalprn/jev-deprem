"""Measure the app's decision policy on the whole test split: cost-based thresholds and human hand-off.

The app's fast model is the same TF-IDF model as `tfidf_lr` (same training split and settings), so its saved
test and validation predictions are reused. Our BERTurk is scored too when its predictions exist.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
from common import LABELS, RESULTS, load_splits  # noqa: E402
from policy import COST_RATIO, THRESHOLDS, confidence, decide, hand_off_threshold  # noqa: E402

S = load_splits()
Y = S["test"][1].astype(int)
RESCUE = LABELS.index("Enkaz Kaldirma")


def labels_matrix(p, th):
    pred = (p >= th).astype(int)
    irr = LABELS.index("Alakasiz")
    pred[(pred.sum(1) > 1) & (pred[:, irr] == 1), irr] = 0  # same rule as the app
    return pred


def evaluate(name):
    te, va = np.load(RESULTS / f"preds_{name}_test.npz"), np.load(RESULTS / f"preds_{name}_val.npz")
    p, pv = te["p"], va["p"]
    out = {}
    for policy, th in (("threshold_0.5", np.full(len(LABELS), 0.5)), ("cost_based", THRESHOLDS)):
        pred = labels_matrix(p, th)
        out[policy] = {
            "macro_f1": float(f1_score(Y, pred, average="macro", zero_division=0)),
            "rescue_recall": float(recall_score(Y[:, RESCUE], pred[:, RESCUE])),
            "rescue_precision": float(precision_score(Y[:, RESCUE], pred[:, RESCUE])),
            "missed_rescue_messages": int(((Y[:, RESCUE] == 1) & (pred[:, RESCUE] == 0)).sum()),
            "exact_match": float((pred == Y).all(1).mean()),
        }
    pred = labels_matrix(p, THRESHOLDS)
    wrong = (pred != Y).any(1)
    for cov in (0.6, 0.8, 0.9, 1.0):
        tau = hand_off_threshold(pv, cov)
        d = decide(p, tau)
        auto = np.array([x["route"] == "otomatik" for x in d])
        out[f"coverage_{int(cov * 100)}"] = {
            "share_automatic_on_test": float(auto.mean()),
            "error_rate_automatic": float(wrong[auto].mean()) if auto.any() else float("nan"),
            "error_rate_human_queue": float(wrong[~auto].mean()) if (~auto).any() else float("nan"),
            "missed_rescue_in_automatic": int(((Y[:, RESCUE] == 1) & (pred[:, RESCUE] == 0) & auto).sum()),
        }
    out["overall_error_rate"] = float(wrong.mean())
    out["n_rescue_messages"] = int(Y[:, RESCUE].sum())
    out["mean_confidence"] = float(confidence(p).mean())
    return out


def rescue_cost_sensitivity(name, ratios=(1, 2, 4, 9, 19, 49), split="test"):
    """Only the rescue cost ratio r changes; every other threshold stays as in the app. r = 9 was fixed beforehand;
    the validation split shows the same trade-off without looking at the test messages."""
    p = np.load(RESULTS / f"preds_{name}_{split}.npz")["p"]
    y = (Y if split == "test" else S["val"][1].astype(int))[:, RESCUE]
    out = []
    for r in ratios:
        th = THRESHOLDS.copy()
        th[RESCUE] = 1.0 / (1.0 + r)
        flag = labels_matrix(p, th)[:, RESCUE]
        out.append({"r": r, "threshold": float(th[RESCUE]), "missed": int(((y == 1) & (flag == 0)).sum()),
                    "false_alarms": int(((y == 0) & (flag == 1)).sum()),
                    "recall": float(recall_score(y, flag)), "precision": float(precision_score(y, flag))})
    return out


def capacity_curve(name, shares=np.round(np.arange(0.0, 0.61, 0.05), 2)):
    """Share of messages volunteers can check -> hand-off level from the validation split -> errors on test."""
    te, va = np.load(RESULTS / f"preds_{name}_test.npz"), np.load(RESULTS / f"preds_{name}_val.npz")
    p, pv = te["p"], va["p"]
    pred = labels_matrix(p, THRESHOLDS)
    wrong = (pred != Y).any(1)
    missed = (Y[:, RESCUE] == 1) & (pred[:, RESCUE] == 0)
    out = []
    for c in shares:
        auto = np.array([d["route"] == "otomatik" for d in decide(p, hand_off_threshold(pv, 1.0 - c))])
        out.append({"human_share_target": float(c), "human_share_test": float(1 - auto.mean()),
                    "auto_error_rate": float(wrong[auto].mean()), "auto_missed_rescue": int((missed & auto).sum())})
    return out


def rescue_reach(name):
    """Reading order: arrival order (random) vs. rescue probability first. How many messages must be read
    before 50/90/99 % of the rescue requests have been seen?"""
    p = np.load(RESULTS / f"preds_{name}_test.npz")["p"]
    rescue = Y[:, RESCUE] == 1
    ranked = np.where(rescue[np.argsort(-p[:, RESCUE], kind="stable")])[0] + 1
    rng = np.random.default_rng(0)
    arrival = np.mean([np.where(rescue[rng.permutation(len(Y))])[0] + 1 for _ in range(200)], axis=0)
    return {f"{int(q * 100)}": {"priority": int(ranked[int(np.ceil(q * rescue.sum())) - 1]),
                                "arrival": float(arrival[int(np.ceil(q * rescue.sum())) - 1])}
            for q in (0.5, 0.9, 0.99)}


def error_analysis(name):
    """Per-label errors at the app's thresholds and the most common swaps (true label missed, other label added)."""
    p = np.load(RESULTS / f"preds_{name}_test.npz")["p"]
    pred = labels_matrix(p, THRESHOLDS)
    extra, missing = (pred == 1) & (Y == 0), (pred == 0) & (Y == 1)
    per_label = {label: {"f1": float(f1_score(Y[:, j], pred[:, j])), "false_alarms": int(extra[:, j].sum()),
                         "missed": int(missing[:, j].sum()), "n": int(Y[:, j].sum())}
                 for j, label in enumerate(LABELS)}
    swaps = {}
    for i in np.where(missing.any(1) & extra.any(1))[0]:
        for a in np.where(missing[i])[0]:
            for b in np.where(extra[i])[0]:
                key = f"{LABELS[a]} -> {LABELS[b]}"
                swaps[key] = swaps.get(key, 0) + 1
    only_extra, only_missing = extra.any(1) & ~missing.any(1), missing.any(1) & ~extra.any(1)
    return {"per_label": per_label, "top_swaps": dict(sorted(swaps.items(), key=lambda kv: -kv[1])[:8]),
            "share_wrong": float((pred != Y).any(1).mean()), "share_only_extra": float(only_extra.mean()),
            "share_only_missing": float(only_missing.mean()),
            "share_both": float((extra.any(1) & missing.any(1)).mean())}


def leakage_check(threshold=0.9):
    """Near copies across the split: test messages with a training message at cosine >= threshold (character
    n-grams). Exact copies were already removed by load_splits. Scores are recomputed on the clean test messages."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors
    train_texts = S["train"][0] + S["val"][0]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit(train_texts + S["test"][0])
    d, _ = NearestNeighbors(n_neighbors=1, metric="cosine").fit(vec.transform(train_texts)).kneighbors(
        vec.transform(S["test"][0]))
    clean = (1 - d[:, 0]) < threshold
    out = {"threshold": threshold, "share_test_with_near_copy": float(1 - clean.mean()), "n_clean": int(clean.sum())}
    for name in ("tfidf_lr", "berturk_own", "deprem_bert_2023", "rules"):
        f = RESULTS / f"preds_{name}_test.npz"
        if not f.exists():
            continue
        pred = labels_matrix(np.load(f)["p"], np.full(len(LABELS), 0.5))
        out[name] = {"macro_f1_all": float(f1_score(Y, pred, average="macro", zero_division=0)),
                     "macro_f1_clean": float(f1_score(Y[clean], pred[clean], average="macro", zero_division=0)),
                     "macro_f1_near_copies": float(f1_score(Y[~clean], pred[~clean], average="macro", zero_division=0))}
    return out


def near_duplicates(threshold=0.9):
    """Share of training messages with a near copy (character n-gram TF-IDF cosine >= threshold)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit_transform(S["train"][0])
    d, _ = NearestNeighbors(n_neighbors=2, metric="cosine").fit(X).kneighbors(X)
    return {"threshold": threshold, "share_with_near_copy": float(((1 - d[:, 1]) >= threshold).mean())}


def figure(res):
    import matplotlib.pyplot as plt

    INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    look = {"tfidf_lr": ("TF-IDF", "#2a78d6", "-", "o"), "berturk_own": ("BERTurk", INK, "-.", "s")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax in axes:
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    app_r = res["rescue_cost_ratio_in_app"]
    for key, (name, color, ls, mk) in look.items():
        if key not in res:
            continue
        sens = res[key]["rescue_cost_sensitivity"]
        x, y = [s["false_alarms"] for s in sens], [s["missed"] for s in sens]
        axes[0].plot(x, y, color=color, linestyle=ls, marker=mk, markersize=5, linewidth=1.8, label=name)
        for s in sens:
            if s["r"] == app_r:  # ring around the ratio the app uses
                axes[0].scatter(s["false_alarms"], s["missed"], s=150, facecolor="none", edgecolor="#c8352c",
                                linewidth=1.8, zorder=4)
            if key == "tfidf_lr":  # r values once, next to the TF-IDF points; the last ones below the BERTurk line
                below = s["r"] >= 19
                axes[0].annotate(f"r = {s['r']}", (s["false_alarms"], s["missed"]), xytext=(4, -13 if below else 4),
                                 textcoords="offset points", fontsize=8.5, color=INK2)
        cap = res[key]["capacity_curve"]
        axes[1].plot([c["human_share_test"] * 100 for c in cap], [c["auto_error_rate"] * 100 for c in cap],
                     color=color, linestyle=ls, marker=mk, markersize=4, linewidth=1.8, label=name)
    axes[0].set_xlabel("kurtarma yanlış alarmı (mesaj)")
    axes[0].set_ylabel("kaçırılan kurtarma talebi (919 içinde)")
    axes[0].set_title("Kurtarma maliyet oranı r değişince", loc="left", color=INK, fontsize=11)
    axes[0].scatter([], [], s=150, facecolor="none", edgecolor="#c8352c", linewidth=1.8, label="uygulamadaki oran (r = 9)")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set_xlabel("insana giden mesaj payı (%)")
    axes[1].set_ylabel("otomatik kararlarda hatalı mesaj (%)")
    axes[1].set_title("Gönüllü kapasitesi arttıkça", loc="left", color=INK, fontsize=11)
    axes[1].set_ylim(0, None)
    fig.suptitle("Karar politikası: bütün test kümesi (2.028 mesaj)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_politika.png", dpi=160, bbox_inches="tight")


def annotator_agreement(name):
    """The labels come from volunteers' majority votes (label confidence 2/3 or 3/3, so three labellers per message).
    How often does the model err on messages where a labeller disagreed, compared with unanimous ones?"""
    import pandas as pd
    conf = pd.read_parquet(Path(__file__).resolve().parent / "data" / "test.parquet")["label_confidence"]
    split = np.array([min(c) < 0.99 for c in conf])  # at least one label decided 2 to 1
    wrong = (labels_matrix(np.load(RESULTS / f"preds_{name}_test.npz")["p"], THRESHOLDS) != Y).any(1)
    return {"share_messages_split_vote": float(split.mean()), "n_split_vote": int(split.sum()),
            "error_rate_unanimous": float(wrong[~split].mean()), "error_rate_split_vote": float(wrong[split].mean()),
            "share_of_errors_on_split_vote": float((wrong & split).sum() / wrong.sum())}


def masking_check():
    """G5 audit on every message of the train and test releases: how many still contain something that looks like a
    phone number (10+ digits once dates, times and coordinates are removed), a link or a user name, before cleaning,
    after clean() (model input) and after the app's stricter pass (what it shows and stores)?"""
    import re
    import pandas as pd
    from common import clean, looks_like_phone, mask_strict
    raw = [t for name in ("train", "test")
           for t in pd.read_parquet(Path(__file__).resolve().parent / "data" / f"{name}.parquet")["image_url"]]
    link = re.compile(r"https?://|www\.", re.I)
    handle = re.compile(r"@(?!kullanici\b)\w+")
    out = {"n_messages": len(raw)}
    for tag, texts in (("raw", raw), ("clean", [clean(t) for t in raw]), ("app", [mask_strict(t) for t in raw])):
        out[tag] = {"phone_like": int(sum(looks_like_phone(t) for t in texts)),
                    "link": int(sum(bool(link.search(t)) for t in texts)),
                    "handle": int(sum(bool(handle.search(t)) for t in texts))}
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["masking"]:
        print(json.dumps(masking_check(), indent=1))
        sys.exit()
    if sys.argv[1:] == ["figure"]:
        figure(json.loads((RESULTS / "policy.json").read_text(encoding="utf-8")))
        sys.exit()
    res = {}
    for name in ("tfidf_lr", "berturk_own"):
        if (RESULTS / f"preds_{name}_test.npz").exists() and (RESULTS / f"preds_{name}_val.npz").exists():
            res[name] = evaluate(name)
            res[name]["rescue_cost_sensitivity"] = rescue_cost_sensitivity(name)
            res[name]["rescue_cost_sensitivity_val"] = rescue_cost_sensitivity(name, split="val")
            res[name]["capacity_curve"] = capacity_curve(name)
            res[name]["rescue_reach"] = rescue_reach(name)
            res[name]["errors"] = error_analysis(name)
            res[name]["annotator_agreement"] = annotator_agreement(name)
    if (RESULTS / "preds_rules_test.npz").exists():  # keyword rules: yes/no answers, so no thresholds and no hand-off
        pred = labels_matrix(np.load(RESULTS / "preds_rules_test.npz")["p"], np.full(len(LABELS), 0.5))
        res["rules"] = {"macro_f1": float(f1_score(Y, pred, average="macro", zero_division=0)),
                        "rescue_recall": float(recall_score(Y[:, RESCUE], pred[:, RESCUE])),
                        "rescue_precision": float(precision_score(Y[:, RESCUE], pred[:, RESCUE])),
                        "missed_rescue_messages": int(((Y[:, RESCUE] == 1) & (pred[:, RESCUE] == 0)).sum()),
                        "overall_error_rate": float((pred != Y).any(1).mean())}
        from rules import predict_rules  # what the missed rescue requests look like (validation split only)
        yv = S["val"][1].astype(int)
        pv = predict_rules(S["val"][0])
        miss = (yv[:, RESCUE] == 1) & (pv[:, RESCUE] == 0)
        need = [j for j, l in enumerate(LABELS) if l != "Alakasiz"]
        no_stem = miss & (pv[:, need].sum(1) == 0)
        equip_only = miss & (pv[:, need].sum(1) == 1) & (pv[:, LABELS.index("Arama Ekipmani")] == 1)
        res["rules"]["val_missed_rescue"] = {"missed": int(miss.sum()), "of": int(yv[:, RESCUE].sum()),
                                             "no_stem": int(no_stem.sum()), "equipment_only": int(equip_only.sum())}
    res["near_duplicates"] = near_duplicates()
    res["leakage"] = leakage_check()
    res["masking"] = masking_check()
    res["rescue_cost_ratio_in_app"] = COST_RATIO["Enkaz Kaldirma"]
    (RESULTS / "policy.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    figure(res)
    print(json.dumps({k: (v if k == "near_duplicates" else {kk: vv for kk, vv in v.items()
                                                            if kk in ("rescue_cost_sensitivity", "rescue_reach")})
                      for k, v in res.items() if isinstance(v, dict)}, indent=1))
