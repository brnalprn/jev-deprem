"""Disaster-day simulation: does the human hand-off queue also teach the model?

The 3,000 training messages labelled by the language model (Colab teacher) are the start-up data. The other 3,857
training messages arrive as a stream in rounds of 250. In every round the current model triages the round, and
volunteers can check only a fixed share of it (capacity). Checked messages get their human label (the gold label
stands in for the volunteer) and join the training data; the model is retrained before the next round. The test
split is only used to measure the model after each round.

Strategies:
  fixed      distilled model; volunteers check the least confident messages; the model is never retrained
  random     volunteers check random messages; the model is retrained with their labels
  uncertain  volunteers check the least confident messages; the model is retrained with them (the app's loop)
  cold       as `uncertain`, but without the language-model labels: the model starts empty
Start-up arms (all with the uncertain strategy):
  uncertain-llm300  only 300 language-model labels (what a laptop can label in about 2.3 hours at 27 s/message)
  uncertain-rules   the 3,000 start-up messages labelled by the keyword rules (rules.py) instead of the language model
  uncertain-llmrules  the language-model and keyword-rule labels of the 3,000 start-up messages combined; how they are
                    combined (mean or max) is chosen on the validation split (`python simulate.py combine W`)
Time-ordered stream (`python simulate.py time W`): the stream arrives in the order in which volunteers labelled the
messages in February 2023 (label_creation_time) instead of a random order, so the needs change over the stream
(rescue requests are about 60 % of the first rounds and under 40 % of the last ones).
As in the app, a message for which no need passes its threshold is never decided automatically: if the volunteers
cannot check it in that round it waits (backlog) and is counted separately from the automatic decisions.

Human labels can weigh more than the language model's labels (HUMAN_WEIGHT). The weight is chosen on the
validation split (`python simulate.py select`), never on the test split.

    python simulate.py select       # choose the human-label weight on the validation split
    python simulate.py run W [part parts]   # all strategies and start-up arms -> results/sim_runs/ (parallel parts)
    python simulate.py merge W      # collect the runs into results/simulation_wW.json, summary and figure
    python simulate.py noise W      # the same with volunteers who make mistakes -> results/simulation_noise.json
    python simulate.py preds W [part parts]   # re-run and keep test probabilities -> results/sim_preds/
    python simulate.py extra W [part parts]   # more stream orders at 10 % and cold with weight W -> results/sim_preds/
    python simulate.py figure W     # only redraw results/fig_simulasyon.png
    python simulate.py combine W    # choose how to combine language-model and keyword-rule start-up labels (validation)
    python simulate.py combineruns W [part parts]   # the combined start-up arm on the test split
    python simulate.py laptopruns W [part parts]    # the same with only 300 language-model labels (laptop)
    python simulate.py time W [part parts]   # the stream in the 2023 labelling order -> results/sim_preds/time-*
    python simulate.py timesummary  # -> results/simulation_time.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_union

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
from common import LABELS, RESULTS, load_splits  # noqa: E402
from policy import THRESHOLDS, confidence  # noqa: E402
from rules import predict_rules  # noqa: E402

ROUND = 250
SEEDS = (0, 1, 2)
CAPACITIES = (0.1, 0.2, 0.4)
STRATEGIES = ("fixed", "random", "uncertain", "cold")
ARMS = {"uncertain-llm300": ("uncertain", "llm300"), "uncertain-rules": ("uncertain", "rules")}  # start-up variants
COMBINE = ("mean", "max")  # ways to combine language-model and keyword-rule start-up labels
RUNS = RESULTS / "sim_runs"  # one JSON per run, so several processes can work in parallel
RESCUE, IRR = LABELS.index("Enkaz Kaldirma"), LABELS.index("Alakasiz")
WEIGHTS = (1, 3, 10, 30, 100)  # candidate weights of a human label relative to a language-model label


def load():
    S = load_splits()
    tr_x, tr_y = S["train"]
    te_x, te_y = S["test"]
    teacher = {}
    for line in open(RESULTS / "colab_teacher_nothink_train.jsonl", encoding="utf-8"):
        r = json.loads(line)
        teacher[int(r["key"].split(":")[1])] = r["p"]
    teach_rows = np.array(sorted(teacher))
    vec = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    )
    X = vec.fit_transform(tr_x)  # unlabelled text is free, as in the learning-curve experiment
    return dict(X=X.tocsr(), Xt=vec.transform(te_x), y=tr_y.astype(int), yt=te_y.astype(int),
                Xv=vec.transform(S["val"][0]), yv=S["val"][1].astype(int),
                teach_rows=teach_rows, P_teach=np.array([teacher[i] for i in teach_rows]),
                R_teach=predict_rules([tr_x[i] for i in teach_rows]).astype(float),  # keyword-rule labels
                teach300=np.sort(np.random.default_rng(300).choice(len(teach_rows), 300, replace=False)),
                stream_rows=np.setdiff1d(np.arange(len(tr_x)), teach_rows), time=S["train_time"])


def fit_label(Xl, pj, wr):
    """Soft labels: a message is a positive example with weight p and a negative one with weight 1 - p."""
    pos, neg = pj > 0, pj < 1
    if not pos.any() or not neg.any():
        return None
    Xs = sp.vstack([Xl[pos], Xl[neg]])
    y = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
    w = np.r_[pj[pos] * wr[pos], (1 - pj[neg]) * wr[neg]]
    return LogisticRegression(C=16.0, max_iter=3000).fit(Xs, y, sample_weight=w)


def fit(D, rows, P, wr=None):
    if len(rows) == 0:
        return [None] * len(LABELS)
    Xl = D["X"][rows]
    wr = np.ones(len(rows)) if wr is None else wr
    return Parallel(n_jobs=6, prefer="threads")(delayed(fit_label)(Xl, P[:, j], wr) for j in range(len(LABELS)))


def predict(models, Z):
    return np.stack([np.zeros(Z.shape[0]) if m is None else m.predict_proba(Z)[:, 1] for m in models], 1)


def decide_labels(p):
    pred = (p >= THRESHOLDS).astype(int)
    pred[(pred.sum(1) > 1) & (pred[:, IRR] == 1), IRR] = 0  # same rule as the app
    return pred


def test_scores(D, models, split="test"):
    Z, yt = (D["Xt"], D["yt"]) if split == "test" else (D["Xv"], D["yv"])
    pred = decide_labels(predict(models, Z))
    return {"macro_f1": float(f1_score(yt, pred, average="macro", zero_division=0)),
            "missed_rescue": int(((yt[:, RESCUE] == 1) & (pred[:, RESCUE] == 0)).sum()),
            "error_rate": float((pred != yt).any(1).mean())}


def start_data(D, start):
    """Labelled start-up data: (rows, soft labels)."""
    if start == "none":
        return np.array([], int), np.zeros((0, len(LABELS)))
    if start == "llm300":
        return D["teach_rows"][D["teach300"]], D["P_teach"][D["teach300"]]
    if start == "rules":
        return D["teach_rows"], D["R_teach"]
    if start == "llm300+rules":  # what a laptop can do: 300 language-model labels (~2.3 h) and rules for all 3,000
        P = D["R_teach"].copy()
        P[D["teach300"]] = (D["P_teach"][D["teach300"]] + D["R_teach"][D["teach300"]]) / 2
        return D["teach_rows"], P
    if start.startswith("llm+rules:"):
        how = start.split(":")[1]
        P = (D["P_teach"] + D["R_teach"]) / 2 if how == "mean" else np.maximum(D["P_teach"], D["R_teach"])
        return D["teach_rows"], P
    return D["teach_rows"], D["P_teach"]


def run(D, strategy, capacity, seed, weight=1, split="test", noise=0.0, keep=False, cold_weight=1.0, start=None,
        time_order=False):
    """noise: share of checked messages in which the volunteer gets one label wrong (one label flipped).
    keep: also return the model's test probabilities after every round (for the paired tests in paired_test.py).
    cold_weight: weight of the human labels in the `cold` strategy (1 in the main runs; a sensitivity run uses W).
    time_order: the stream comes in the order the messages were labelled in 2023 (the seed then only changes random picks)."""
    rng = np.random.default_rng(seed)
    rng_noise = np.random.default_rng(seed + 1000)  # separate stream, so the message order and picks do not change
    if time_order:
        order = D["stream_rows"][np.argsort(D["time"][D["stream_rows"]], kind="stable")]
    else:
        order = rng.permutation(D["stream_rows"])
    k = int(round(capacity * ROUND))
    cold = strategy == "cold"
    start = start or ("none" if cold else "llm")
    base_rows, base_P = start_data(D, start)
    human, human_y, kept = [], [], []
    models = fit(D, base_rows, base_P)
    if keep:
        kept.append(predict(models, D["Xt"]).astype(np.float32))
    curve = [dict(round=0, human_labels=0, auto=0, auto_wrong=0, auto_extra=0, auto_missing=0, auto_missed_rescue=0,
                  backlog=0, backlog_rescue=0, **test_scores(D, models, split))]
    for start in range(0, len(order), ROUND):
        batch = order[start:start + ROUND]
        p, y = predict(models, D["X"][batch]), D["y"][batch]
        pred = decide_labels(p)
        if strategy == "random":
            pick = rng.choice(len(batch), min(k, len(batch)), replace=False)
        else:  # least confident first; ties (an empty model) keep the random stream order
            pick = np.argsort(confidence(p), kind="stable")[:k]
        checked = np.zeros(len(batch), bool)
        checked[pick] = True
        auto = ~checked & pred.any(1)  # as in the app: no need found -> a person decides, never automatic
        wait = ~checked & ~pred.any(1)  # beyond the volunteers' capacity these messages wait
        human.extend(batch[pick])
        for yv in y[pick]:
            yv = yv.copy()
            if noise and rng_noise.random() < noise:
                j = rng_noise.integers(len(LABELS))
                yv[j] = 1 - yv[j]
            human_y.append(yv)
        if strategy != "fixed":
            rows = np.array(human)
            models = fit(D, np.r_[base_rows, rows], np.r_[base_P, np.array(human_y)],
                         np.r_[np.ones(len(base_rows)), np.full(len(rows), cold_weight if cold else weight)])
        curve.append(dict(round=len(curve), human_labels=len(human), auto=int(auto.sum()),
                          backlog=int(wait.sum()), backlog_rescue=int(y[wait, RESCUE].sum()),
                          auto_wrong=int((pred[auto] != y[auto]).any(1).sum()),
                          auto_extra=int(((pred[auto] == 1) & (y[auto] == 0)).any(1).sum()),
                          auto_missing=int(((pred[auto] == 0) & (y[auto] == 1)).any(1).sum()),
                          auto_missed_rescue=int(((y[auto, RESCUE] == 1) & (pred[auto, RESCUE] == 0)).sum()),
                          **test_scores(D, models, split)))
        if keep:
            kept.append(predict(models, D["Xt"]).astype(np.float32))
    n_auto = max(1, sum(c["auto"] for c in curve))
    result = dict(curve=curve, n_stream=len(order), n_auto=n_auto, n_rescue=int(D["y"][order, RESCUE].sum()),
                  round_rescue_share=[float(D["y"][order[i:i + ROUND], RESCUE].mean()) for i in range(0, len(order), ROUND)],
                  auto_error_rate=sum(c["auto_wrong"] for c in curve) / n_auto,
                  auto_extra_rate=sum(c["auto_extra"] for c in curve) / n_auto,
                  auto_missing_rate=sum(c["auto_missing"] for c in curve) / n_auto,
                  auto_missed_rescue=sum(c["auto_missed_rescue"] for c in curve),
                  n_backlog=sum(c["backlog"] for c in curve), backlog_rescue=sum(c["backlog_rescue"] for c in curve))
    if keep:
        result["probs"] = kept
    return result


def select(capacity=0.2):
    """Pick the human-label weight by the mean validation macro-F1 over all rounds (uncertain strategy)."""
    D, out_path = load(), RESULTS / "simulation_select.json"
    res = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for w in WEIGHTS:
        for seed in SEEDS:
            key = f"w{w}/{seed}"
            if key not in res:
                r = run(D, "uncertain", capacity, seed, weight=w, split="val")
                res[key] = [c["macro_f1"] for c in r["curve"]]
                out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
        mean = np.mean([np.mean(res[f"w{w}/{s}"]) for s in SEEDS])
        print(f"weight {w}: mean validation macro-F1 over rounds {mean:.3f}, "
              f"last round {np.mean([res[f'w{w}/{s}'][-1] for s in SEEDS]):.3f}", flush=True)
    best = max(WEIGHTS, key=lambda w: np.mean([np.mean(res[f"w{w}/{s}"]) for s in SEEDS]))
    res["chosen_weight"], res["strategy"], res["capacity"] = best, "uncertain", capacity
    out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("chosen weight:", best)


def noisy(weight, noise=0.2, capacity=0.2):
    """Robustness: volunteers get one label wrong in `noise` of the messages they check."""
    D, out_path = load(), RESULTS / "simulation_noise.json"
    res = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for strategy in ("uncertain", "random"):
        for seed in SEEDS:
            key = f"{strategy}/{capacity}/{seed}"
            if key not in res:
                res[key] = run(D, strategy, capacity, seed, weight, noise=noise)
                print(key, "final macro-F1", round(res[key]["curve"][-1]["macro_f1"], 3), flush=True)
                out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    res["noise"], res["weight"] = noise, weight
    out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")


def save_predictions(weight, part=0, parts=1):
    """Re-run the simulation and keep the test probabilities of every round (results/sim_preds/*.npz).
    Each run must reproduce the stored metrics exactly, so the saved predictions belong to the reported runs."""
    D, out = load(), RESULTS / "sim_preds"
    out.mkdir(exist_ok=True)
    ref = json.loads((RESULTS / f"simulation_w{weight}.json").read_text(encoding="utf-8"))
    ref_noise = json.loads((RESULTS / "simulation_noise.json").read_text(encoding="utf-8"))
    jobs = [(st, cap, seed, 0.0) for cap in CAPACITIES for st in STRATEGIES for seed in SEEDS]
    jobs += [(st, 0.2, seed, ref_noise["noise"]) for st in ("uncertain", "random") for seed in SEEDS]
    for strategy, capacity, seed, noise in jobs[part::parts]:
        name = f"{'noise_' if noise else ''}{strategy}_{capacity}_{seed}.npz"
        if (out / name).exists():
            continue
        r = run(D, strategy, capacity, seed, weight, noise=noise, keep=True)
        stored = (ref_noise if noise else ref)[f"{strategy}/{capacity}/{seed}"]
        assert [c["macro_f1"] for c in r["curve"]] == [c["macro_f1"] for c in stored["curve"]], f"{name} differs"
        np.savez_compressed(out / name, p=np.stack(r["probs"]))
        print(name, "saved, final macro-F1", round(r["curve"][-1]["macro_f1"], 3), flush=True)


def extra_runs(weight, part=0, parts=1):
    """Checks asked for by the review of the paired test:
    - seven more stream orders (seeds 3..9) for uncertain and random at 10 % capacity, where the order-to-order spread
      was as large as the message-sampling error;
    - the cold strategy with the same human-label weight as the others (so only the start-up data differs)."""
    D, out = load(), RESULTS / "sim_preds"
    out.mkdir(exist_ok=True)
    jobs = [(st, 0.1, seed, 1.0) for seed in range(3, 10) for st in ("uncertain", "random")]
    jobs += [("cold", cap, seed, float(weight)) for cap in CAPACITIES for seed in SEEDS]
    for strategy, capacity, seed, cw in jobs[part::parts]:
        tag = f"cold{weight}" if strategy == "cold" else strategy
        name = f"{tag}_{capacity}_{seed}"
        if (out / f"{name}.npz").exists():
            continue
        r = run(D, strategy, capacity, seed, weight, keep=True, cold_weight=cw)
        np.savez_compressed(out / f"{name}.npz", p=np.stack(r.pop("probs")))
        (out / f"{name}.json").write_text(json.dumps(r), encoding="utf-8")
        print(name, "saved, final macro-F1", round(r["curve"][-1]["macro_f1"], 3), flush=True)


def simulate(weight, part=0, parts=1):
    """Every strategy and start-up arm at every capacity and seed; one JSON per run in results/sim_runs/.
    The start-up arms also keep their test probabilities (results/sim_preds/) for paired_test.py."""
    t0 = time.time()
    D = load()
    RUNS.mkdir(exist_ok=True)
    (RESULTS / "sim_preds").mkdir(exist_ok=True)
    jobs = [(name, cap, seed) for cap in CAPACITIES for name in (*STRATEGIES, *ARMS) for seed in SEEDS]
    for name, capacity, seed in jobs[part::parts]:
        key = f"{name}/{capacity}/{seed}"
        path = RUNS / f"w{weight}_{name}_{capacity}_{seed}.json"
        if path.exists():
            continue
        strategy, start = ARMS.get(name, (name, None))
        r = run(D, strategy, capacity, seed, weight, keep=name in ARMS, start=start)
        if name in ARMS:
            save_arm(name, capacity, seed, r)
        path.write_text(json.dumps(r), encoding="utf-8")
        last = r["curve"][-1]
        print(f"{key:26s} final macro-F1 {last['macro_f1']:.3f}, stream: auto {r['n_auto']}, backlog {r['n_backlog']}, "
              f"auto missed rescue {r['auto_missed_rescue']}, rescue waiting {r['backlog_rescue']}  "
              f"[{(time.time() - t0) / 60:.1f} min]", flush=True)


def save_arm(name, capacity, seed, r):
    """Test probabilities of a start-up arm for paired_test.py (the name contains dots, so no with_suffix)."""
    stem = f"{name}_{capacity}_{seed}"
    np.savez_compressed(RESULTS / "sim_preds" / f"{stem}.npz", p=np.stack(r.pop("probs")))
    (RESULTS / "sim_preds" / f"{stem}.json").write_text(json.dumps(r), encoding="utf-8")


def arm_predictions(weight, part=0, parts=1):
    """Re-run the start-up arms only to keep their test probabilities; each must reproduce its stored run."""
    D = load()
    jobs = [(name, cap, seed) for cap in CAPACITIES for name in ARMS for seed in SEEDS]
    for name, capacity, seed in jobs[part::parts]:
        if (RESULTS / "sim_preds" / f"{name}_{capacity}_{seed}.npz").exists():
            continue
        strategy, start = ARMS[name]
        r = run(D, strategy, capacity, seed, weight, keep=True, start=start)
        stored = json.loads((RUNS / f"w{weight}_{name}_{capacity}_{seed}.json").read_text(encoding="utf-8"))
        assert [c["macro_f1"] for c in r["curve"]] == [c["macro_f1"] for c in stored["curve"]], f"{name} differs"
        save_arm(name, capacity, seed, r)
        print(name, capacity, seed, "saved", flush=True)


def combine_select(weight, capacity=0.2):
    """Choose how to combine the language-model and keyword-rule start-up labels, on the validation split only."""
    D, out_path = load(), RESULTS / "simulation_select.json"
    res = json.loads(out_path.read_text(encoding="utf-8"))
    for how in COMBINE:
        for seed in SEEDS:
            key = f"llmrules-{how}/{seed}"
            if key not in res:
                r = run(D, "uncertain", capacity, seed, weight, split="val", start=f"llm+rules:{how}")
                res[key] = [c["macro_f1"] for c in r["curve"]]
                out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(how, "mean validation macro-F1 over rounds",
              round(float(np.mean([np.mean(res[f"llmrules-{how}/{s}"]) for s in SEEDS])), 3), flush=True)
    res["chosen_combine"] = max(COMBINE, key=lambda h: np.mean([np.mean(res[f"llmrules-{h}/{s}"]) for s in SEEDS]))
    out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("chosen:", res["chosen_combine"])


def combine_runs(weight, part=0, parts=1, laptop=False):
    """The combined start-up arm on the test split, with test probabilities for paired_test.py.
    laptop=True: only 300 language-model labels (mean with the rules there) and rule labels for the other 2,700."""
    how = json.loads((RESULTS / "simulation_select.json").read_text(encoding="utf-8"))["chosen_combine"]
    name, start = ("uncertain-llm300rules", "llm300+rules") if laptop else ("uncertain-llmrules", f"llm+rules:{how}")
    D = load()
    RUNS.mkdir(exist_ok=True)
    jobs = [(cap, seed) for cap in CAPACITIES for seed in SEEDS]
    for capacity, seed in jobs[part::parts]:
        path = RUNS / f"w{weight}_{name}_{capacity}_{seed}.json"
        if path.exists():
            continue
        r = run(D, "uncertain", capacity, seed, weight, keep=True, start=start)
        save_arm(name, capacity, seed, r)
        path.write_text(json.dumps(r), encoding="utf-8")
        print(name, capacity, seed, "final macro-F1", round(r["curve"][-1]["macro_f1"], 3),
              "auto missed rescue", r["auto_missed_rescue"], "waiting", r["backlog_rescue"], flush=True)


TIME_JOBS = [(st, cap, seed) for cap in CAPACITIES for st, seeds in (("uncertain", (0,)), ("fixed", (0,)),
                                                                    ("random", SEEDS)) for seed in seeds]


def time_runs(weight, part=0, parts=1):
    """The stream in the 2023 labelling order. uncertain and fixed do not depend on the seed there (one run each);
    random is repeated with three seeds for its random picks."""
    D, out = load(), RESULTS / "sim_preds"
    out.mkdir(exist_ok=True)
    for strategy, capacity, seed in TIME_JOBS[part::parts]:
        name = f"time-{strategy}_{capacity}_{seed}"
        if (out / f"{name}.npz").exists():
            continue
        r = run(D, strategy, capacity, seed, weight, keep=True, time_order=True)
        np.savez_compressed(out / f"{name}.npz", p=np.stack(r.pop("probs")))
        (out / f"{name}.json").write_text(json.dumps(r), encoding="utf-8")
        print(name, "final macro-F1", round(r["curve"][-1]["macro_f1"], 3), "auto missed rescue",
              r["auto_missed_rescue"], "waiting", r["backlog_rescue"], flush=True)


def time_summary():
    """results/simulation_time.json: mean over seeds of every time-ordered strategy."""
    out = {}
    for strategy, capacity, _ in TIME_JOBS:
        key = f"{strategy}/{capacity}"
        if key in out:
            continue
        runs = [json.loads(f.read_text(encoding="utf-8"))
                for f in sorted((RESULTS / "sim_preds").glob(f"time-{strategy}_{capacity}_*.json"))]
        if not runs:
            continue
        f1 = np.array([[c["macro_f1"] for c in r["curve"]] for r in runs])
        out[key] = {"n_runs": len(runs), "macro_f1_start": float(f1[:, 0].mean()), "macro_f1_end": float(f1[:, -1].mean()),
                    "macro_f1_curve": f1.mean(0).tolist(),
                    "test_missed_rescue_end": float(np.mean([r["curve"][-1]["missed_rescue"] for r in runs])),
                    "stream_auto_error_rate": float(np.mean([r["auto_error_rate"] for r in runs])),
                    "stream_auto_missed_rescue": float(np.mean([r["auto_missed_rescue"] for r in runs])),
                    "stream_backlog_rescue": float(np.mean([r["backlog_rescue"] for r in runs])),
                    "round_rescue_share": runs[0]["round_rescue_share"]}
    (RESULTS / "simulation_time.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def merge(weight):
    """Collect results/sim_runs/ into results/simulation_wW.json."""
    res = {}
    for f in sorted(RUNS.glob(f"w{weight}_*.json")):
        name, cap, seed = f.stem.split("_", 1)[1].rsplit("_", 2)
        res[f"{name}/{cap}/{seed}"] = json.loads(f.read_text(encoding="utf-8"))
    (RESULTS / f"simulation_w{weight}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def summary(res):
    out = {}
    for capacity in CAPACITIES:
        for strategy in (*STRATEGIES, *ARMS, "uncertain-llmrules", "uncertain-llm300rules"):
            runs = [res[f"{strategy}/{capacity}/{s}"] for s in SEEDS if f"{strategy}/{capacity}/{s}" in res]
            if not runs:
                continue
            f1 = np.array([[c["macro_f1"] for c in r["curve"]] for r in runs])
            out[f"{strategy}/{capacity}"] = {
                "macro_f1_start": float(f1[:, 0].mean()), "macro_f1_end": float(f1[:, -1].mean()),
                "macro_f1_end_range": [float(f1[:, -1].min()), float(f1[:, -1].max())],
                "human_labels": runs[0]["curve"][-1]["human_labels"],
                "test_missed_rescue_end": float(np.mean([r["curve"][-1]["missed_rescue"] for r in runs])),
                "stream_auto_error_rate": float(np.mean([r["auto_error_rate"] for r in runs])),
                "stream_auto_extra_rate": float(np.mean([r.get("auto_extra_rate", np.nan) for r in runs])),
                "stream_auto_missing_rate": float(np.mean([r.get("auto_missing_rate", np.nan) for r in runs])),
                "stream_auto_missed_rescue": float(np.mean([r["auto_missed_rescue"] for r in runs])),
                "stream_auto_decisions": float(np.mean([r.get("n_auto", np.nan) for r in runs])),
                "stream_backlog": float(np.mean([r.get("n_backlog", np.nan) for r in runs])),
                "stream_backlog_rescue": float(np.mean([r.get("backlog_rescue", np.nan) for r in runs])),
                "stream_backlog_round1": float(np.mean([r["curve"][1].get("backlog", np.nan) for r in runs])),
                "stream_backlog_rescue_round1": float(np.mean([r["curve"][1].get("backlog_rescue", np.nan) for r in runs])),
                "stream_rescue": runs[0]["n_rescue"], "stream_messages": runs[0]["n_stream"],
            }
    return out


def figure(res, capacity=0.2):
    import matplotlib.pyplot as plt

    INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    look = {"uncertain": ("Belirsizleri düzelt; 3.000 dil modeli etiketiyle başla (ana koşu)", "#2a78d6", "-"),
            "random": ("Rastgele düzelt; 3.000 dil modeli etiketiyle başla", "#eb6834", "--"),
            "fixed": ("Güncelleme yok", MUTED, ":"),
            "uncertain-llm300": ("Belirsizleri düzelt; 300 dil modeli etiketiyle başla", "#7a5cc4", (0, (5, 1, 1, 1))),
            "uncertain-rules": ("Belirsizleri düzelt; anahtar kelime kuralıyla başla", "#b7791f", (0, (1, 1))),
            "uncertain-llmrules": ("Belirsizleri düzelt; dil modeli + kural etiketiyle başla", "#c0392b", (0, (6, 2))),
            "cold": ("Belirsizleri düzelt; etiketsiz başla", "#1baf7a", "-.")}
    full = json.loads((RESULTS / "policy.json").read_text(encoding="utf-8"))["tfidf_lr"]["cost_based"]
    from matplotlib.ticker import FuncFormatter
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax in axes:
        for axis in (ax.xaxis, ax.yaxis):  # Turkish decimal comma
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for strategy, (name, color, ls) in look.items():
        runs = [res[f"{strategy}/{capacity}/{s}"] for s in SEEDS if f"{strategy}/{capacity}/{s}" in res]
        if not runs:
            continue
        x = np.array([c["round"] for c in runs[0]["curve"]])
        f1 = np.array([[c["macro_f1"] for c in r["curve"]] for r in runs])
        cum = np.array([np.cumsum([c["auto_missed_rescue"] + c.get("backlog_rescue", 0) for c in r["curve"]])
                        for r in runs])
        for ax, v in ((axes[0], f1), (axes[1], cum)):
            ax.fill_between(x, v.min(0), v.max(0), color=color, alpha=0.15, linewidth=0)
            ax.plot(x, v.mean(0), color=color, linestyle=ls, linewidth=2, label=name)
    axes[0].axhline(full["macro_f1"], color=INK2, linewidth=1, linestyle="--")
    axes[0].annotate("6.857 insan etiketiyle eğitilmiş model", (0, full["macro_f1"]), xytext=(2, 4),
                     textcoords="offset points", color=INK2, fontsize=9)
    axes[0].set_ylim(0, 0.85)
    axes[0].set_xlabel("tur (her tur 250 yeni mesaj)")
    axes[0].set_ylabel("test kümesinde makro-F1")
    axes[0].set_title("Model gönüllü düzeltmeleriyle öğreniyor mu?", loc="left", color=INK, fontsize=11)
    axes[1].set_xlabel("tur (her tur 250 yeni mesaj)")
    axes[1].set_ylabel("otomatikte kaçan ya da kuyrukta bekleyen\nkurtarma talebi (birikimli)")
    axes[1].set_title("Zamanında ele alınamayan kurtarma talepleri", loc="left", color=INK, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.16))
    fig.suptitle(f"Afet günü simülasyonu: gönüllüler her turda mesajların %{int(capacity * 100)}'sini kontrol ediyor",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_simulasyon.png", dpi=160, bbox_inches="tight")


def time_figure(capacity=0.2):
    """Ek Belge E12: the stream in the 2023 labelling order. Left: share of rescue requests per round; right: macro-F1."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    T = json.loads((RESULTS / "simulation_time.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax in axes:
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    share = T[f"uncertain/{capacity}"]["round_rescue_share"]
    axes[0].bar(np.arange(1, len(share) + 1), np.array(share) * 100, color="#c0392b", width=0.7)
    axes[0].set_xlabel("tur (2023 etiketleme sırası)")
    axes[0].set_ylabel("turdaki kurtarma talebi payı (%)")
    axes[0].set_title("İhtiyaçlar zamanla değişiyor", loc="left", color=INK, fontsize=11)
    look = {"uncertain": ("Belirsizleri düzelt", "#2a78d6", "-"), "random": ("Rastgele düzelt (3 sıra ortalaması)", "#eb6834", "--"),
            "fixed": ("Güncelleme yok", MUTED, ":")}
    for strategy, (name, color, ls) in look.items():
        curve = T[f"{strategy}/{capacity}"]["macro_f1_curve"]
        axes[1].plot(np.arange(len(curve)), curve, color=color, linestyle=ls, linewidth=2, label=name)
    axes[1].set_ylim(0, 0.8)
    axes[1].set_xlabel("tur (her tur 250 yeni mesaj)")
    axes[1].set_ylabel("test kümesinde makro-F1")
    axes[1].set_title("Gerçek sırada da belirsizleri düzeltmek önde", loc="left", color=INK, fontsize=11)
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle(f"Mesajlar 2023'teki etiketleme sırasıyla akıyor (%{int(capacity * 100)} kapasite)", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_zaman_sirasi.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "select":
        select()
        sys.exit()
    weight = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    if cmd == "noise":
        noisy(weight)
        sys.exit()
    if cmd == "preds":
        save_predictions(weight, *map(int, sys.argv[3:5]))
        sys.exit()
    if cmd == "extra":
        extra_runs(weight, *map(int, sys.argv[3:5]))
        sys.exit()
    if cmd == "run":
        simulate(weight, *map(int, sys.argv[3:5]))
        sys.exit()
    if cmd == "combine":
        combine_select(weight)
        sys.exit()
    if cmd == "combineruns":
        combine_runs(weight, *map(int, sys.argv[3:5]))
        sys.exit()
    if cmd == "laptopruns":
        combine_runs(weight, *map(int, sys.argv[3:5]), laptop=True)
        sys.exit()
    if cmd == "time":
        time_runs(weight, *map(int, sys.argv[3:5]))
        sys.exit()
    if cmd == "timesummary":
        print(json.dumps(time_summary(), indent=1))
        time_figure()
        sys.exit()
    if cmd == "armpreds":
        arm_predictions(weight, *map(int, sys.argv[3:5]))
        sys.exit()
    if cmd == "merge":
        merge(weight)
    res = json.loads((RESULTS / f"simulation_w{weight}.json").read_text(encoding="utf-8"))
    summ = summary(res)
    summ["human_weight"] = weight
    (RESULTS / "simulation_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    figure(res)
