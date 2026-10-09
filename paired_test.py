"""Paired tests for the disaster-day simulation (simulate.py).

All strategies are scored on the same 2,028 test messages, so they are compared with a paired bootstrap: each of the
B resamples draws test messages with replacement and scores every run on that same resample; a comparison averages
the difference over the stream orders (seeds) inside each resample. This interval covers the uncertainty from the test
messages for the given stream orders. The uncertainty from the stream order itself is checked separately with a
one-sided paired t test over the seeds (each seed's observed difference is one observation).

Endpoints:
  final  - macro-F1 of the model after the last round (primary)
  aulc   - mean macro-F1 over rounds 1..16 (area under the learning curve: how fast the model learns)
Secondary, uncertain vs random only: micro-F1, exact-match error rate (a message with any wrong label counts as an
error), missed rescue requests on the test split and per-label F1.

The bootstrap "p" is the approximate one-sided value (count of resamples with difference <= 0, plus 1) / (B + 1).
The six H3 tests (final and aulc at three capacities) are Holm-corrected together.

    python paired_test.py   -> results/simulation_paired.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
from common import LABELS, RESULTS, load_splits  # noqa: E402
from simulate import CAPACITIES, RESCUE, SEEDS, decide_labels  # noqa: E402

B = 2000
PREDS = RESULTS / "sim_preds"
EXTRA_SEEDS = tuple(range(10))  # seeds 3..9 exist only for uncertain and random at 10 % capacity
Y = load_splits()["test"][1].astype(bool)
N = len(Y)
RNG = np.random.default_rng(20261003)
# row 0: every message once (the observed value); rows 1..B: bootstrap resamples as message counts
W = np.vstack([np.ones((1, N)), RNG.multinomial(N, np.full(N, 1.0 / N), size=B)]).astype(np.float64)


def counts(pred):
    pred = pred.astype(bool)
    return W @ (pred & Y), W @ (pred & ~Y), W @ (~pred & Y)


def f1_from(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def scores(pred):
    """Per weight row of W: macro-F1, micro-F1, exact-match error rate and missed rescue requests."""
    tp, fp, fn = counts(pred)
    macro = f1_from(tp, fp, fn).mean(axis=1)  # same definition as sklearn (zero_division=0)
    micro = f1_from(tp.sum(1), fp.sum(1), fn.sum(1))
    wrong = (pred.astype(bool) != Y).any(1)
    error = (W @ wrong) / W.sum(1)
    missed = W @ ((~pred[:, RESCUE].astype(bool)) & Y[:, RESCUE])
    return {"macro": macro, "micro": micro, "error": error, "missed_rescue": missed, "label_f1": f1_from(tp, fp, fn)[0]}


def load(name):
    p = np.load(PREDS / f"{name}.npz")["p"]
    per_round = [scores(decide_labels(p[r])) for r in range(len(p))]
    return {k: np.stack([s[k] for s in per_round]) for k in per_round[0]}  # (rounds, B + 1) or (rounds, labels)


def boot_summary(diff):
    """diff: (B + 1,) differences; row 0 is the observed value."""
    boot = diff[1:]
    return {"diff": float(diff[0]), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "p_one_sided": float((np.sum(boot <= 0) + 1) / (len(boot) + 1))}


def seed_test(per_seed):
    """One-sided paired t test over stream orders: is the mean difference > 0?"""
    per_seed = np.asarray(per_seed)
    t = stats.ttest_1samp(per_seed, 0.0, alternative="greater")
    return {"per_seed": per_seed.round(4).tolist(), "min": float(per_seed.min()), "max": float(per_seed.max()),
            "n_seeds": int(len(per_seed)), "t": float(t.statistic), "p_one_sided": float(t.pvalue)}


def compare(a, b, capacity, seeds=SEEDS, prefix="", secondary=False):
    """a - b at one capacity, averaged over seeds inside each resample."""
    out = {"seeds": list(seeds)}
    for kind, pick in (("final", lambda m: m[-1]), ("aulc", lambda m: m[1:].mean(0))):
        diffs = [pick(R[f"{prefix}{a}_{capacity}_{s}"]["macro"]) - pick(R[f"{prefix}{b}_{capacity}_{s}"]["macro"])
                 for s in seeds]
        out[kind] = boot_summary(np.mean(diffs, 0))
        out[kind]["seed_test"] = seed_test([d[0] for d in diffs])
    if secondary:
        sec = {}
        for metric in ("micro", "error", "missed_rescue"):
            for kind, pick in (("final", lambda m: m[-1]), ("aulc", lambda m: m[1:].mean(0))):
                d = np.mean([pick(R[f"{prefix}{a}_{capacity}_{s}"][metric]) - pick(R[f"{prefix}{b}_{capacity}_{s}"][metric])
                             for s in seeds], 0)
                sec[f"{metric}_{kind}"] = boot_summary(d)
        sec["label_f1_final"] = {lab: float(np.mean([R[f"{prefix}{a}_{capacity}_{s}"]["label_f1"][-1][j]
                                                     - R[f"{prefix}{b}_{capacity}_{s}"]["label_f1"][-1][j] for s in seeds]))
                                 for j, lab in enumerate(LABELS)}
        out["secondary"] = sec
    return out


def compare_time(capacity):
    """2023 labelling order: one uncertain run (it does not depend on the seed) against the mean of the random runs."""
    out = {}
    a = R[f"time-uncertain_{capacity}_0"]["macro"]
    bs = [R[f"time-random_{capacity}_{s}"]["macro"] for s in SEEDS]
    for kind, pick in (("final", lambda m: m[-1]), ("aulc", lambda m: m[1:].mean(0))):
        out[kind] = boot_summary(pick(a) - np.mean([pick(b) for b in bs], 0))
        out[kind]["per_random_seed"] = [float(pick(a)[0] - pick(b)[0]) for b in bs]
    return out


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj.tolist()


def stored_curve(name):
    """The macro-F1 curve recorded when the run was made, to check that the saved predictions belong to it."""
    if (PREDS / f"{name}.json").exists():
        return [c["macro_f1"] for c in json.loads((PREDS / f"{name}.json").read_text(encoding="utf-8"))["curve"]]
    noise = name.startswith("noise_")
    st, cap, seed = name.removeprefix("noise_").split("_")
    ref = json.loads((RESULTS / ("simulation_noise.json" if noise else "simulation_w30.json")).read_text(encoding="utf-8"))
    return [c["macro_f1"] for c in ref[f"{st}/{cap}/{seed}"]["curve"]]


if __name__ == "__main__":
    R = {}
    for f in sorted(PREDS.glob("*.npz")):
        R[f.stem] = load(f.stem)
        assert np.allclose(R[f.stem]["macro"][:, 0], stored_curve(f.stem), atol=1e-9), f"{f.stem}: differs from its run"
    print(f"{len(R)} runs loaded; recomputed macro-F1 matches every stored run", flush=True)

    out = {"B": B, "n_test": N, "labels": len(LABELS), "comparisons": {}}
    C = out["comparisons"]
    for cap in CAPACITIES:
        C[f"uncertain-random/{cap}"] = compare("uncertain", "random", cap, secondary=True)
        for a, b in (("uncertain", "fixed"), ("random", "fixed"), ("uncertain", "cold")):
            C[f"{a}-{b}/{cap}"] = compare(a, b, cap)
        if all(f"cold30_{cap}_{s}" in R for s in SEEDS):
            C[f"uncertain-cold30/{cap}"] = compare("uncertain", "cold30", cap)
        for arm in ("uncertain-llm300", "uncertain-rules", "uncertain-llmrules", "uncertain-llm300rules"):
            if all(f"{arm}_{cap}_{s}" in R for s in SEEDS):
                tag = arm.split("-")[1]
                C[f"llm3000-vs-{tag}/{cap}"] = compare("uncertain", arm, cap)
                C[f"{tag}-vs-none/{cap}"] = compare(arm, "cold", cap)
        if all(f"uncertain-llmrules_{cap}_{s}" in R and f"uncertain-rules_{cap}_{s}" in R for s in SEEDS):
            C[f"llmrules-vs-rules/{cap}"] = compare("uncertain-llmrules", "uncertain-rules", cap)
        if all(f"uncertain-llm300rules_{cap}_{s}" in R for s in SEEDS):
            C[f"llm300rules-vs-rules/{cap}"] = compare("uncertain-llm300rules", "uncertain-rules", cap)
            C[f"llm300rules-vs-llm300/{cap}"] = compare("uncertain-llm300rules", "uncertain-llm300", cap)
        if f"time-uncertain_{cap}_0" in R and all(f"time-random_{cap}_{s}" in R for s in SEEDS):
            C[f"time:uncertain-random/{cap}"] = compare_time(cap)
    if all(f"{st}_0.1_{s}" in R for st in ("uncertain", "random") for s in EXTRA_SEEDS):
        C["uncertain-random/0.1/10seeds"] = compare("uncertain", "random", 0.1, seeds=EXTRA_SEEDS, secondary=True)
    if all(f"noise_{st}_0.2_{s}" in R for st in ("uncertain", "random") for s in SEEDS):
        C["noise:uncertain-random/0.2"] = compare("uncertain", "random", 0.2, prefix="noise_")
    keys = [(f"uncertain-random/{cap}", kind) for cap in CAPACITIES for kind in ("final", "aulc")]
    for (k, kind), adj in zip(keys, holm([C[k][kind]["p_one_sided"] for k, kind in keys])):
        C[k][kind]["holm_p_6_tests"] = adj
    (RESULTS / "simulation_paired.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    for k, v in C.items():
        fi, au = v["final"], v["aulc"]
        seeds = (f"seeds {fi['seed_test']['min']:+.3f}..{fi['seed_test']['max']:+.3f} t-p={fi['seed_test']['p_one_sided']:.3f}"
                 if "seed_test" in fi else f"vs each random seed {[round(x, 3) for x in fi['per_random_seed']]}")
        print(f"{k:30s} final {fi['diff']:+.3f} [{fi['ci95'][0]:+.3f}, {fi['ci95'][1]:+.3f}] p<={fi['p_one_sided']:.4f} "
              f"{seeds} | aulc {au['diff']:+.3f} [{au['ci95'][0]:+.3f}, {au['ci95'][1]:+.3f}]")
    for k, v in C.items():
        if "secondary" in v:
            s = v["secondary"]
            print(k, {m: f"{s[m]['diff']:+.4f} [{s[m]['ci95'][0]:+.4f}, {s[m]['ci95'][1]:+.4f}]"
                      for m in ("micro_final", "error_final", "error_aulc", "missed_rescue_final")})
            print("   label F1 final:", {lab: round(d, 3) for lab, d in s["label_f1_final"].items()})
