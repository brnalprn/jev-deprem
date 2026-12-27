"""Does the silence radar point at places that need help, or only at places that write little?

Two experiments. Both use the radar's own rule (app/silence.py is not changed).

A. Synthetic, with a known truth. Every neighbourhood and village of the five quake provinces gets a need (how much help
   it would ask for) and an ability to write (phone, signal, time). Messages are drawn from population x need x ability.
   sigma sets how much need differs between neighbourhoods inside a district, tau how much ability differs. For every
   setting: of the places the radar calls silent, what share has above-median need, and how does that compare with a
   random pick among the places that are silent in searchable districts? A variant expects messages from a damage
   estimate instead of population: the estimate is the true need with log-scale noise s (0 would be a perfect estimate).

B. Real data. The radar on the 9,265 requests, with a share p of the neighbourhood names dropped at random (extraction
   misses). If extraction were perfect, the list of silent places would not change.

    python check_silence_experiment.py   -> results/silence_experiment.json
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
from common import RESULTS  # noqa: E402
import check_need  # noqa: E402
import check_silence  # noqa: E402
import location  # noqa: E402
import silence  # noqa: E402

OUT = RESULTS / "silence_experiment.json"
SCOPE = check_silence.SCOPE
REPS = 30
N_MSGS = 7000  # about the need requests of the five provinces (7,387 in the real data)
P_NAME = 0.84  # share of requests that carry a neighbourhood (83.7% of the real rescue requests)
SIG_BETWEEN = 0.5  # need also differs between districts; kept fixed
SIGMAS, TAUS = (0.0, 0.5, 1.0, 1.5), (0.0, 1.0)
PRIORS = {"nufus": None, "hasar_mukemmel_s0": 0.0, "hasar_s0.3": 0.3, "hasar_s1.0": 1.0}
P_MISS = (0.05, 0.10, 0.20, 0.30)


def universe():
    """(province, district, neighbourhood or village, people) for every place of the scope."""
    out = []
    for prov in SCOPE:
        for dist, _ in silence.DISTRICTS[prov]:
            for name, _, people in location.places_of(prov, dist):
                out.append((prov, dist, name, people))
    return out


def simulate(rng, U, sig_within, tau):
    """One replicate: radar input (one dict per message) and the true need of every place."""
    people = np.array([u[3] for u in U], float)
    dkey = {}
    d_of = np.array([dkey.setdefault((u[0], u[1]), len(dkey)) for u in U])
    district_term = SIG_BETWEEN * rng.standard_normal(len(dkey))[d_of]
    log_need = district_term + sig_within * rng.standard_normal(len(U))
    need = np.exp(log_need - np.median(log_need))  # median 1
    access = np.exp(tau * rng.standard_normal(len(U)))
    lam = people * need * access
    lam *= N_MSGS / lam.sum()
    counts = rng.poisson(lam)
    places = []
    for i in np.nonzero(counts)[0]:
        for _ in range(int(counts[i])):
            name = U[i][2] if rng.random() < P_NAME else None
            places.append({"province": U[i][0], "district": U[i][1], "neighbourhood": name})
    return places, need


def candidates(U, places, w):
    """The radar's rule with expected = district requests x (w of the place / w of its district).
    flagged: the places called silent. pool: every place with no request in a searchable district, the set a random
    scout would pick from. With w = population, flagged is exactly what silence.radar returns."""
    heard = {(p["province"], p["district"], p["neighbourhood"]) for p in places if p["district"] and p["neighbourhood"]}
    n_nb = Counter((p["province"], p["district"]) for p in places if p["district"] and p["neighbourhood"])
    wsum = Counter()
    for i, u in enumerate(U):
        wsum[u[0], u[1]] += w[i]
    flagged, pool = [], []
    for i, u in enumerate(U):
        k = (u[0], u[1])
        if n_nb[k] < silence.MIN_DISTRICT or (u[0], u[1], u[2]) in heard:
            continue
        pool.append(i)
        if n_nb[k] * w[i] / (wsum[k] or 1) >= silence.MIN_PLACE:
            flagged.append(i)
    return flagged, pool


def radar_keys(places):
    """Silent places as the production radar returns them, in its order."""
    rows = silence.radar(places, provinces=SCOPE, top=10 ** 6)["sessiz_mahalleler"]
    return [(x["il"], x["ilce"], x["mahalle"]) for x in rows]


def score(need, flagged, pool):
    high = need >= np.median(need)
    pool_high = high[pool].mean() if pool else float("nan")
    prec = high[flagged].mean() if flagged else float("nan")
    recall = high[flagged].sum() / high[pool].sum() if pool and high[pool].sum() else float("nan")
    return {"flagged": len(flagged), "precision": prec, "base": pool_high,
            "lift": prec / pool_high if pool_high and not math.isnan(prec) else float("nan"), "recall": recall}


def summarise(rows):
    out = {}
    for key in rows[0]:
        v = np.array([r[key] for r in rows], float)
        ok = v[~np.isnan(v)]
        out[key] = {"mean": float(ok.mean()) if len(ok) else None,
                    "p2.5": float(np.percentile(ok, 2.5)) if len(ok) else None,
                    "p97.5": float(np.percentile(ok, 97.5)) if len(ok) else None,
                    "n": int(len(ok))}
    return out


def synthetic(U):
    people = np.array([u[3] for u in U], float)
    rng = np.random.default_rng(2204)
    grid, checked = {}, 0
    for sig in SIGMAS:
        for tau in TAUS:
            rows = []
            for r in range(REPS):
                places, need = simulate(rng, U, sig, tau)
                flagged, pool = candidates(U, places, people)
                if r < 2:  # the reimplementation must give the production radar's list
                    mine = sorted((U[i][0], U[i][1], U[i][2]) for i in flagged)
                    theirs = sorted(radar_keys(places))
                    assert mine == theirs, f"candidates differ from radar at sigma={sig} tau={tau}"
                    checked += 1
                rows.append(score(need, flagged, pool))
            grid[f"sigma{sig}_tau{tau}"] = summarise(rows)
    print(f"radar rule checked against silence.radar in {checked} replicates")
    return grid


def prior_arms(U):
    people = np.array([u[3] for u in U], float)
    rng = np.random.default_rng(2205)
    rows = {(tau, arm): [] for tau in TAUS for arm in PRIORS}
    for r in range(REPS):
        for tau in TAUS:
            places, need = simulate(rng, U, 1.0, tau)
            eps = rng.standard_normal(len(U))
            for arm, s in PRIORS.items():
                if s is None:
                    w = people
                else:
                    w = people * need * np.exp(s * eps)
                flagged, pool = candidates(U, places, w)
                rows[tau, arm].append(score(need, flagged, pool))
    return {f"tau{tau}_{arm}": summarise(v) for (tau, arm), v in rows.items()}


def real(U_unused=None):
    df = check_need.load()
    requests = df[df["group"] == df.index].copy()
    found = [location.locate(t) for t in requests["text"]]
    requests["il"], requests["ilce"], requests["mah"] = ([f[k] for f in found] for k in ("province", "district", "neighbourhood"))
    need = requests[[labels != ["Alakasiz"] for labels in requests["labels"]]]
    # missing names come as NaN in the data frame; the radar counts only non-empty strings as names, so do the same here
    base_places = [{k: (v if isinstance(v, str) and v else None) for k, v in p.items()} for p in check_silence.places(need)]
    base_list = radar_keys(base_places)
    base = set(base_list)
    named = [i for i, p in enumerate(base_places) if p["neighbourhood"]]
    rng = np.random.RandomState(0)
    out = {"requests": len(base_places), "with_neighbourhood": len(named), "silent_base": len(base),
           "top20_base": base_list[:20], "miss": {}}
    for p_miss in P_MISS:
        new, lost, sizes, overlap20, jacc = [], [], [], [], []
        for _ in range(REPS):
            drop = set(rng.choice(named, size=int(p_miss * len(named)), replace=False).tolist())
            places = [dict(q, neighbourhood=None) if i in drop else q for i, q in enumerate(base_places)]
            keys = radar_keys(places)
            s = set(keys)
            new.append(len(s - base))
            lost.append(len(base - s))
            sizes.append(len(s))
            jacc.append(len(s & base) / len(s | base) if s | base else 1.0)
            overlap20.append(len(set(keys[:20]) & set(base_list[:20])) / 20)
        out["miss"][str(p_miss)] = {
            "silent_mean": float(np.mean(sizes)), "new_silent_mean": float(np.mean(new)),
            "new_silent_max": int(np.max(new)), "lost_mean": float(np.mean(lost)),
            "jaccard_mean": float(np.mean(jacc)), "top20_overlap_mean": float(np.mean(overlap20))}
    return out


def main():
    U = universe()
    print(f"places in scope: {len(U)}; population {sum(u[3] for u in U):,}")
    result = {
        "settings": {"reps": REPS, "messages": N_MSGS, "p_name": P_NAME, "sigma_between": SIG_BETWEEN,
                     "sigmas": SIGMAS, "taus": TAUS, "priors": {k: v for k, v in PRIORS.items()},
                     "p_miss": P_MISS, "places": len(U),
                     "note": "need is synthetic; high = need at or above the median of the places; "
                             "pool = places with no request in a searchable district (the radar's own condition)."},
        "synthetic_grid": synthetic(U),
        "synthetic_priors": prior_arms(U),
    }
    result["real_extraction_misses"] = real()
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\nA. Synthetic: silent places by need heterogeneity (sigma) and ability differences (tau)")
    print("setting                 flagged   precision (above-median need)   pool base   lift   recall")
    for key, v in result["synthetic_grid"].items():
        print(f"{key:22s} {v['flagged']['mean']:8.1f}   {v['precision']['mean']:.2f} [{v['precision']['p2.5']:.2f}, {v['precision']['p97.5']:.2f}]"
              f"          {v['base']['mean']:.2f}   {v['lift']['mean']:.2f}   {v['recall']['mean']:.2f}")
    print("\nA2. Synthetic, sigma=1.0: expectation from population vs from a damage estimate with noise s")
    for key, v in result["synthetic_priors"].items():
        print(f"{key:22s} flagged {v['flagged']['mean']:6.1f}   precision {v['precision']['mean']:.2f} "
              f"[{v['precision']['p2.5']:.2f}, {v['precision']['p97.5']:.2f}]   recall {v['recall']['mean']:.2f}")
    r = result["real_extraction_misses"]
    print(f"\nB. Real data: {r['with_neighbourhood']} requests with a neighbourhood; silent places at baseline: {r['silent_base']}")
    for p_miss, v in r["miss"].items():
        print(f"drop {float(p_miss) * 100:4.0f}% of names: silent {v['silent_mean']:6.1f}, "
              f"new silent {v['new_silent_mean']:5.1f} (max {v['new_silent_max']}), lost {v['lost_mean']:5.1f}, "
              f"Jaccard {v['jaccard_mean']:.2f}, top-20 overlap {v['top20_overlap_mean']:.2f}")
    print(f"\nwritten: {OUT.name}")


if __name__ == "__main__":
    main()
