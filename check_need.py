"""How big was the need, and how long had people waited? What the 10,140 messages themselves say.

The messages are a sample of what was shared after the 6 February 2023 earthquakes (tens of millions of posts), labelled
by volunteers. Here they are read for the delays that the senders write down: "4 gündür enkaz altında", "ekip gelmedi",
"çalışmayı bırakmışlar". Near-copies (the same request shared again) count once. The figures describe what was written,
not what happened: a sender may round up, and a place nobody wrote from does not appear (see check_silence.py).

    python check_need.py            writes results/need_magnitude.json and prints reading samples
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
from common import DATA, LABELS, RESULTS, clean  # noqa: E402
from dedup import near_copy_groups  # noqa: E402
import gecikme  # noqa: E402
from gecikme import fold, life_signs, stamped_day, team_status, waited_hours  # noqa: E402
import location  # noqa: E402
import pandas as pd  # noqa: E402

OUT = RESULTS / "need_magnitude.json"
RESCUE = "Enkaz Kaldirma"
QUAKE_MS = 1675646255000  # 6 February 2023 01:17:35 UTC (04:17 local), the first earthquake (Pazarcık, Mw 7.8)
# One AI session (Claude) read 40 random requests for each cue (seed 2030, printed below) and marked the cues that do
# not say what the code takes them to say. This is not a human check; the student can repeat it on the same samples.
CHECK = {"reader": "one AI session (Claude), not a human", "seed": 2030, "n_per_cue": 40,
         "wrong": {"waited": 0, "gelmedi": 0, "yarida": 1, "yetersiz": 0, "alive": 0},
         "borderline": {"waited": 0, "gelmedi": 3, "yarida": 1, "yetersiz": 0, "alive": 1},
         "wrong_example": "'İlk gün ekip gitmiş' (the team went, it did not leave) was read as 'yarida'"}


def load():
    frames = []
    for split in ("train", "test"):
        df = pd.read_parquet(DATA / f"{split}.parquet")
        frames.append(pd.DataFrame({"text": [clean(t) for t in df["image_url"]], "labels": [list(x) for x in df["label"]],
                                    "split": split, "label_ms": df["label_creation_time"].to_numpy()}))
    df = pd.concat(frames, ignore_index=True)
    df["group"] = near_copy_groups(list(df["text"]))
    df["rescue"] = [RESCUE in x for x in df["labels"]]
    return df


def share(mask):
    return float(np.mean(mask)) if len(mask) else None


def with_cues(rescue):
    """The rescue requests with the delay cues read: waiting hours, team status, sign of life."""
    rescue = rescue.copy()
    rescue["wait"] = rescue["text"].map(waited_hours)
    rescue["team"] = rescue["text"].map(team_status)
    rescue["alive"] = rescue["text"].map(life_signs)
    return rescue


def main():
    df = load()
    leaders = df[df["group"] == df.index]  # one row per request
    rescue = with_cues(leaders[leaders["rescue"]])
    wait = rescue["wait"].dropna().to_numpy()
    lag_days = (leaders["label_ms"].to_numpy() - QUAKE_MS) / 86_400_000
    stamps = Counter(d for d in (stamped_day(t) for t in leaders["text"]) if d is not None)
    out = {
        "note": __doc__.split("\n\n")[1].replace("\n", " "),
        "messages": int(len(df)), "requests": int(len(leaders)), "rescue_messages": int(df["rescue"].sum()),
        "rescue_requests": int(len(rescue)),
        "labelled_after_quake_days": {"min": float(lag_days.min()), "median": float(np.median(lag_days)),
                                      "max": float(lag_days.max())},
        "day_stamps": {"n": int(sum(stamps.values())), "by_day": {str(k): v for k, v in sorted(stamps.items())},
                       "share_10_feb": stamps[10] / max(1, sum(stamps.values()))},
        "waited": {"n": int(len(wait)), "share": share(rescue["wait"].notna()),
                   "median_hours": float(np.median(wait)), "q1_hours": float(np.percentile(wait, 25)),
                   "q3_hours": float(np.percentile(wait, 75)), "max_hours": float(wait.max()),
                   "share_72h_or_more": float(np.mean(wait >= 72)),
                   "stated_in_days": float(np.mean(wait % 24 == 0))},
        "team": {k: int((rescue["team"] == k).sum()) for k in ("gelmedi", "yarida", "yetersiz")},
        "team_share": {k: float((rescue["team"] == k).mean()) for k in ("gelmedi", "yarida", "yetersiz")},
        "life_signs": {"n": int(rescue["alive"].sum()), "share": share(rescue["alive"])},
        "check": CHECK,
        "label_share": {"rescue": float(df["rescue"].mean()),
                        "rescue_and_equipment": float(np.mean([RESCUE in x and "Arama Ekipmani" in x
                                                               for x in df["labels"]]))},
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("messages", "requests", "rescue_messages", "rescue_requests", "waited", "team",
                                          "team_share", "life_signs", "label_share", "labelled_after_quake_days",
                                          "day_stamps")}, ensure_ascii=False, indent=1))

    for name, total, rows in reading_samples(rescue):
        print(f"=== {name} ({total})")
        for k, (i, wait, shown, text) in enumerate(rows):
            print(f"{k:2d}|{wait if wait is not None else ''}|{shown}")


def reading_samples(rescue, n=40, seed=2030):
    """n requests per cue, fixed seed, for a human (or an AI reader) to judge: [(cue, how many in all, rows)], a row being
    (index, waiting hours for the 'waited' cue else None, the words around the cue, the whole message)."""
    rng = np.random.RandomState(seed)
    out = []
    for name, sub, patterns in (("waited", rescue[rescue["wait"].notna()], (gecikme._DAYS, gecikme._HOURS)),
                                ("gelmedi", rescue[rescue["team"] == "gelmedi"], (gecikme._NEVER,)),
                                ("yarida", rescue[rescue["team"] == "yarida"], (gecikme._LEFT,)),
                                ("yetersiz", rescue[rescue["team"] == "yetersiz"], (gecikme._FEW,)),
                                ("alive", rescue[rescue["alive"]], (gecikme._ALIVE,))):
        picked = sub.iloc[rng.permutation(len(sub))[:n]]
        out.append((name, len(sub), [(i, row["wait"] if name == "waited" else None, window(row["text"], patterns),
                                      row["text"]) for i, row in picked.iterrows()]))
    return out


def window(text, patterns, before=50, after=40):
    """The words around the first match, to judge a cue without reading the whole message."""
    folded = fold(text)
    for rx in patterns:
        m = rx.search(folded)
        if m:
            return " ".join(text[max(0, m.start() - before):m.end() + after].split())
    return text[:90]


if __name__ == "__main__":
    main()
