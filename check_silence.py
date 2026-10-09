"""Who was heard, and who was not? The silence radar (app/silence.py) on the 10,140 messages.

Three questions, with the near-copies merged (one request counts once):
1. Do the rescue requests follow the damage? The share of the requests that come from each province, against its share of
   the collapsed buildings in the damage survey of the Ministry of Environment, Urbanisation and Climate Change.
2. Inside a province, how are the requests spread over the districts, against the population?
3. Is silence a property of the place or of the sample? Two random halves of the messages: of the places the radar lists
   as silent in one half (places whose district's rate predicts at least 3 messages), how many are silent in the other
   half? If the messages followed the population inside a district, the other half would have silenced such a place
   with probability exp(-expected), a few per cent; the observed share says how far the messages are from that.

The population is the 2025 list in app/veri, after people left the quake zone; the shares are indications, not counts.
The messages are a sample, collected by volunteers, so a province that is thin here may be thin in the sample only.

    python check_silence.py            writes results/silence.json and results/fig_sessizlik.png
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
import location  # noqa: E402
import silence  # noqa: E402

OUT, FIGURE = RESULTS / "silence.json", RESULTS / "fig_sessizlik.png"
# Share of the 30,809 collapsed buildings ("yıkık yapı") of the damage survey of the Ministry of Environment,
# Urbanisation and Climate Change (2023), as reported by Ağın Gözükızıl and Tezcan (2024, Eksen 5(1), 36-51). The four
# provinces hold about 93% of them; the rest is shared by the other provinces of the survey.
COLLAPSED = {"Hatay": 42.64, "Kahramanmaraş": 23.21, "Malatya": 15.89, "Adıyaman": 10.67}
SURVEYED = {"Adana", "Adıyaman", "Diyarbakır", "Elazığ", "Gaziantep", "Hatay", "Kahramanmaraş", "Kilis", "Malatya",
            "Osmaniye", "Şanlıurfa", "Batman", "Bingöl", "Kayseri", "Mardin", "Niğde", "Tunceli", "Erzurum", "Erzincan",
            "Van", "Sivas"}
SCOPE = ["Hatay", "Kahramanmaraş", "Adıyaman", "Malatya", "Gaziantep"]  # the provinces with a few hundred requests
SPLITS = 30


def places(frame):
    return [{"province": a, "district": b, "neighbourhood": c} for a, b, c in zip(frame["il"], frame["ilce"], frame["mah"])]


def heard(frame):
    return {(p["province"], p["district"], p["neighbourhood"]) for p in places(frame) if p["neighbourhood"]}


def main():
    df = check_need.load()
    requests = df[df["group"] == df.index].copy()
    found = [location.locate(t) for t in requests["text"]]
    requests["il"], requests["ilce"], requests["mah"] = ([f[k] for f in found] for k in ("province", "district", "neighbourhood"))
    rescue = requests[requests["rescue"]]
    need = requests[[labels != ["Alakasiz"] for labels in requests["labels"]]]

    # 1. provinces against collapsed buildings
    other = 100 - sum(COLLAPSED.values())
    weights = {**COLLAPSED, "diğer": other}
    key = lambda p: p if p in COLLAPSED else ("diğer" if p in SURVEYED else None)  # noqa: E731
    mapped = [{"province": key(p)} for p in rescue["il"] if isinstance(p, str)]
    balance = silence.balance(mapped, weights)

    # 2. districts of Hatay against population
    hatay = rescue[rescue["il"] == "Hatay"]
    in_dist = hatay["ilce"].dropna()
    counts, total = Counter(in_dist), len(in_dist)
    pop_total = sum(pop for _, pop in silence.DISTRICTS["Hatay"])
    districts = sorted(({"ilce": d, "talep": counts[d], "talep_payi": counts[d] / total, "nufus": pop, "nufus_payi": pop / pop_total}
                        for d, pop in silence.DISTRICTS["Hatay"]), key=lambda r: -r["talep"])

    # the radar itself, on every request with a need
    radar = silence.radar(places(need), provinces=SCOPE, top=20)
    in_rescue = silence.radar(places(rescue), provinces=SCOPE, top=0)
    detail = {}
    for prov in SCOPE:
        sub = need[need["il"] == prov]
        row = next(r for r in radar["iller"] if r["il"] == prov)
        rescue_row = next(r for r in in_rescue["iller"] if r["il"] == prov)
        detail[prov] = {k: row[k] for k in ("talep", "nufus", "mahalle_toplam", "mahalle_duyulan", "nufus_duyulan", "ilk5_pay")}
        detail[prov]["with_neighbourhood"] = float(sub["mah"].notna().mean())
        detail[prov]["rescue_top5_share"] = rescue_row["ilk5_pay"]
    antakya = [p for p in places_of_district("Hatay", "Antakya")]
    seen = {m for m in need[(need["il"] == "Hatay") & (need["ilce"] == "Antakya")]["mah"].dropna()}
    antakya_heard = [p for p in antakya if p[0] in seen]

    # 3. is silence stable? 30 random halves; the places are those of the districts that have at least 10 requests
    active = {(d["il"], d["ilce"]) for row in radar["iller"] for d in row["ilceler"] if d["talep"] >= silence.MIN_DISTRICT}
    universe = [(p, d, n) for p, d in sorted(active) for n, _, _ in location.places_of(p, d)]
    rng = np.random.RandomState(0)
    keep_silent, keep_heard, top20, listed_obs, listed_poisson, top20_poisson = [], [], [], [], [], []
    for _ in range(SPLITS):
        order = rng.permutation(len(need))
        a, b = need.iloc[order[:len(need) // 2]], need.iloc[order[len(need) // 2:]]
        seen_a, seen_b = heard(a), heard(b)
        keep_silent.append(np.mean([u not in seen_b for u in universe if u not in seen_a]))
        keep_heard.append(np.mean([u not in seen_b for u in universe if u in seen_a]))
        listed = silence.radar(places(a), provinces=SCOPE, top=10 ** 6)["sessiz_mahalleler"]
        silent_b = [(x["il"], x["ilce"], x["mahalle"]) not in seen_b for x in listed]
        listed_obs.append(np.mean(silent_b))
        listed_poisson.append(np.mean([math.exp(-x["beklenen"]) for x in listed]))
        top20.append(np.mean(silent_b[:20]))
        top20_poisson.append(np.mean([math.exp(-x["beklenen"]) for x in listed[:20]]))
    stability = {"splits": SPLITS, "places": len(universe), "silent_in_both": float(np.mean(keep_silent)),
                 "heard_in_a_silent_in_b": float(np.mean(keep_heard)),
                 "listed_still_silent": float(np.mean(listed_obs)), "listed_if_proportional": float(np.mean(listed_poisson)),
                 "top20_still_silent": float(np.mean(top20)), "top20_if_proportional": float(np.mean(top20_poisson))}
    by_min_place = threshold_check(need)
    top = radar["sessiz_mahalleler"][:20]
    scouting = {"places": len(top), "population": int(sum(x["nufus"] for x in top)),
                "expected_messages": round(float(sum(x["beklenen"] for x in top)), 1),
                "districts": sorted({x["ilce"] for x in top})}

    out = {
        "note": __doc__.split("\n\n")[1].replace("\n", " "),
        "requests": int(len(requests)), "rescue_requests": int(len(rescue)), "need_requests": int(len(need)),
        "located": {"province": float(rescue["il"].notna().mean()), "district": float(rescue["ilce"].notna().mean()),
                    "neighbourhood": float(rescue["mah"].notna().mean())},
        "population_source": "TurkiyeAPI 2025 data set (after people left the quake zone)",
        "balance": {"collapsed_source": "Ağın Gözükızıl & Tezcan (2024), from Ministry of Environment (2023) survey",
                    "rows": balance},
        "hatay_districts": districts,
        "hatay_antakya": {"share_of_hatay_requests": counts["Antakya"] / total,
                          "share_of_hatay_population": dict(silence.DISTRICTS["Hatay"])["Antakya"] / pop_total,
                          "places": len(antakya), "heard": len(antakya_heard),
                          "population_heard": sum(p[2] for p in antakya_heard) / sum(p[2] for p in antakya)},
        "provinces": detail, "under_heard_districts": radar["az_duyulan_ilceler"],
        "silent_places": radar["sessiz_mahalleler"], "stability": stability, "stability_by_min_place": by_min_place,
        "scouting_top20": scouting,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    figure(out)
    print(json.dumps({k: out[k] for k in ("requests", "rescue_requests", "located", "hatay_antakya", "stability",
                                           "stability_by_min_place", "scouting_top20")},
                     ensure_ascii=False, indent=1))
    print([(r["il"], round(r["talep_payi"] * 100, 1), round(r["agirlik_payi"] * 100, 1), r["oran"]) for r in balance])
    print({p: (d["mahalle_toplam"], d["mahalle_duyulan"], d["nufus_duyulan"], d["ilk5_pay"], d["rescue_top5_share"])
           for p, d in detail.items()})
    print([(r["il"], r["ilce"], r["talep"], r["beklenen"]) for r in radar["az_duyulan_ilceler"][:6]])
    print([(r["ilce"], r["mahalle"], r["nufus"], r["beklenen"]) for r in radar["sessiz_mahalleler"][:6]])


def places_of_district(province, district):
    return location.places_of(province, district)


def threshold_check(need, thresholds=(1, 2, 3, 5, 10)):
    """The half-split test of question 3 again with other values of MIN_PLACE, the number of messages a silent place has to be
    expected to send. The radar uses 3; the share of the listed places that stay silent in the other half should not hang on it."""
    keep = silence.MIN_PLACE
    out = {}
    try:
        for value in thresholds:
            silence.MIN_PLACE = value
            rng = np.random.RandomState(0)
            counts, observed, proportional = [], [], []
            for _ in range(SPLITS):
                order = rng.permutation(len(need))
                a, b = need.iloc[order[:len(need) // 2]], need.iloc[order[len(need) // 2:]]
                seen_b = heard(b)
                listed = silence.radar(places(a), provinces=SCOPE, top=10 ** 6)["sessiz_mahalleler"]
                counts.append(len(listed))
                if listed:
                    observed.append(np.mean([(x["il"], x["ilce"], x["mahalle"]) not in seen_b for x in listed]))
                    proportional.append(np.mean([math.exp(-x["beklenen"]) for x in listed]))
            out[str(value)] = {"listed_per_half": float(np.mean(counts)), "still_silent": float(np.mean(observed)),
                               "if_proportional": float(np.mean(proportional))}
    finally:
        silence.MIN_PLACE = keep
    return out


def figure(out):
    import matplotlib.pyplot as plt

    INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": INK2, "axes.edgecolor": AXIS,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    BLUE, GREY = "#2a78d6", "#a9a79f"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1, 1.05]})
    for ax in axes:
        ax.grid(True, axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)

    rows = out["balance"]["rows"]
    names = [r["il"] if r["il"] != "diğer" else "diğer iller" for r in rows][::-1]
    y = np.arange(len(rows))
    axes[0].barh(y + 0.19, [r["agirlik_payi"] * 100 for r in rows][::-1], height=0.36, color=GREY, label="yıkık yapıların payı")
    axes[0].barh(y - 0.19, [r["talep_payi"] * 100 for r in rows][::-1], height=0.36, color=BLUE, label="kurtarma taleplerinin payı")
    for yi, r in zip(y, rows[::-1]):
        axes[0].text(max(r["agirlik_payi"], r["talep_payi"]) * 100 + 1.2, yi, f"× {r['oran']:.2f}".replace(".", ","),
                     va="center", fontsize=9, color=INK2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names)
    axes[0].set_xlim(0, 75)
    axes[0].set_xlabel("pay (%)")
    axes[0].set_title("İllere göre: hasar ve ses", loc="left", color=INK, fontsize=11)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")

    d = out["hatay_districts"]
    top = d[:5]
    rest = d[5:]
    rows2 = top + [{"ilce": f"diğer {len(rest)} ilçe", "talep_payi": sum(r["talep_payi"] for r in rest),
                    "nufus_payi": sum(r["nufus_payi"] for r in rest)}]
    y2 = np.arange(len(rows2))
    axes[1].barh(y2 + 0.19, [r["nufus_payi"] * 100 for r in rows2][::-1], height=0.36, color=GREY, label="nüfus payı")
    axes[1].barh(y2 - 0.19, [r["talep_payi"] * 100 for r in rows2][::-1], height=0.36, color=BLUE, label="kurtarma talebi payı")
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels([r["ilce"] for r in rows2][::-1])
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Hatay'ın içinde pay (%)")
    axes[1].set_title("Hatay'ın ilçeleri: nüfus ve ses", loc="left", color=INK, fontsize=11)
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Mesajlar kimden geldi? (benzer kopyalar birleştirilmiş kurtarma talepleri)", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
