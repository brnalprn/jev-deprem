"""Silence radar: which places has nobody written from?

Help messages come from people who have a phone, a signal and a minute to write. After the 2023 earthquakes most of the
messages in the data set come from one district (Antakya: 85% of Hatay's rescue requests) and almost none from some of
the worst hit provinces (Malatya: 1% of the rescue requests, 16% of the collapsed buildings). A request queue shows who
shouted; it cannot show who could not. The radar lists the places with no message, so that a scouting team can go and
look, and says how much of the population lives in places that have been heard.

It uses only what the app already has: the place found in every message (location.py) and the population of every
province, district, neighbourhood and village (app/veri). Silence is not proof of damage, and it is not proof of
safety: a place with no message is only a place with no information.

    from silence import radar
    radar([{"province": "Hatay", "district": "Antakya", "neighbourhood": "Cebrail Mahallesi"}, ...])
"""
from collections import Counter, defaultdict

from location import POPULATION, places_of

DISTRICTS = defaultdict(list)  # province -> [(district, people)]
for _key, _people in POPULATION.items():
    if isinstance(_key, tuple):
        DISTRICTS[_key[0]].append((_key[1], _people))

UNDER_HEARD = 0.25  # a district that sends less than this share of what its population suggests is under-heard
MIN_EXPECTED = 5  # ... when at least this many messages were expected from it
MIN_PLACE = 3  # a neighbourhood with no message is surprising when its district's rate predicts at least this many
MIN_PROVINCE, MIN_DISTRICT = 20, 10  # a province or district with fewer messages is too thin to compare places in


def radar(places, provinces=None, min_province=MIN_PROVINCE, min_district=MIN_DISTRICT, top=8):
    """places: one {"province", "district", "neighbourhood"} per request (near-copies merged; a key may be None).
    provinces: the provinces to look at; by default those with at least min_province requests.

    Returns the provinces (heard share of the population, concentration), the under-heard districts (observed against
    what the province's own rate predicts from the population) and the neighbourhoods and villages that are silent
    against what their district's rate predicts: in a district that sent 2,436 messages from 302,000 people, a village of
    22,000 with none is a surprise (expected 178), a village of 300 is not (expected 2.4). Only districts that sent at
    least min_district messages with a neighbourhood are searched, because only they are known to be affected."""
    by_prov, by_dist, heard = Counter(), Counter(), defaultdict(set)
    with_place, by_dist_nb = Counter(), Counter()
    for p in places:
        prov, dist, nb = (v if isinstance(v, str) and v else None
                          for v in (p.get("province"), p.get("district"), p.get("neighbourhood")))
        if not prov:
            continue
        by_prov[prov] += 1
        if dist:
            by_dist[prov, dist] += 1
        if dist and nb:
            heard[prov, dist].add(nb)
            with_place[prov, dist, nb] += 1
            by_dist_nb[prov, dist] += 1
    scope = list(provinces) if provinces else [p for p, n in by_prov.most_common() if n >= min_province]

    out_provinces, under, silent = [], [], []
    for prov in scope:
        districts = DISTRICTS[prov]
        total_pop = sum(pop for _, pop in districts) or 1
        n_dist = sum(by_dist[prov, d] for d, _ in districts)
        rows, places_n, heard_n, heard_pop, all_pop = [], 0, 0, 0, 0
        for d, pop in districts:
            observed = by_dist[prov, d]
            expected = n_dist * pop / total_pop
            row = {"il": prov, "ilce": d, "talep": observed, "nufus": pop, "beklenen": round(expected, 1),
                   "oran": round(observed / expected, 2) if expected else None}
            rows.append(row)
            if expected >= MIN_EXPECTED and observed < UNDER_HEARD * expected:
                under.append(row)
            all_places = places_of(prov, d)
            places_n += len(all_places)
            all_pop += sum(n for _, _, n in all_places)
            seen = heard[prov, d]
            heard_n += sum(1 for name, _, _ in all_places if name in seen)
            heard_pop += sum(n for name, _, n in all_places if name in seen)
            n_nb, d_pop = by_dist_nb[prov, d], sum(n for _, _, n in all_places) or 1
            if n_nb >= min_district:
                for name, kind, n in all_places:
                    if name not in seen and n_nb * n / d_pop >= MIN_PLACE:
                        silent.append({"il": prov, "ilce": d, "mahalle": name, "tur": kind, "nufus": n,
                                       "beklenen": round(n_nb * n / d_pop, 1)})
        in_prov = Counter({(k[1], k[2]): v for k, v in with_place.items() if k[0] == prov})
        known = sum(in_prov.values())
        out_provinces.append({
            "il": prov, "talep": by_prov[prov], "nufus": POPULATION[prov], "mahalle_toplam": places_n,
            "mahalle_duyulan": heard_n, "nufus_duyulan": round(heard_pop / all_pop, 3) if all_pop else None,
            "ilk5_pay": round(sum(v for _, v in in_prov.most_common(5)) / known, 3) if known else None,
            "ilceler": sorted(rows, key=lambda r: -r["talep"])})
    under.sort(key=lambda r: r["talep"] - r["beklenen"])  # the largest shortfall first
    silent.sort(key=lambda r: -r["beklenen"])
    return {"toplam": sum(by_prov.values()), "mahalle_bulunan": sum(with_place.values()),
            "iller": out_provinces, "az_duyulan_ilceler": under[:top], "sessiz_mahalleler": silent[:top]}


def balance(places, weights):
    """How the requests are spread over the provinces, against a weight for each (for example the share of collapsed
    buildings). Returns [{"il", "talep_payi", "agirlik_payi", "oran"}], largest weight first. weights: {province: any
    positive number}; the requests of a province without a weight are left out of the shares."""
    count = Counter(p["province"] for p in places if p.get("province") in weights)
    n, total_w = sum(count.values()) or 1, sum(weights.values())
    return sorted(({"il": prov, "talep_payi": round(count[prov] / n, 4), "agirlik_payi": round(w / total_w, 4),
                    "oran": round((count[prov] / n) / (w / total_w), 2)} for prov, w in weights.items()),
                  key=lambda r: -r["agirlik_payi"])


# An invented spread of help calls for the demo (?demo): a few central neighbourhoods write a lot, the rest of the
# district and the other districts write little, and one province hardly writes at all. No message is involved.
_DEMO = (("Hatay", 260, (("Antakya", 0.84, ("Odabaşı", "Cebrail", "Akevler", "Ekinci", "Ürgenpaşa", "Cumhuriyet", "Emek",
                                         "Kışlasaray", "General Şükrü Kanatlı")),
                         ("İskenderun", 0.06, ("Mustafa Kemal", "Çay")), ("Defne", 0.06, ("Armutlu", "Harbiye")),
                         ("Samandağ", 0.03, ("Atatürk",)), ("Kırıkhan", 0.01, ("Mimar Sinan",)))),
         ("Kahramanmaraş", 120, (("Onikişubat", 0.6, ("Hayrullah", "Mercimektepe", "Yunus Emre", "Şazi Bey")),
                                 ("Dulkadiroğlu", 0.4, ("İsmet Paşa", "Kurtuluş")))),
         ("Adıyaman", 70, (("Merkez", 1.0, ("Bahçelievler", "Sümerevler", "Alitaşı", "Turgut Reis")),)),
         ("Malatya", 3, (("Battalgazi", 1.0, ("Zafer",)),)))


def demo_places(seed=7):
    """Invented places for the demo, in the form radar() takes."""
    import random
    rng, out = random.Random(seed), []
    for province, n, districts in _DEMO:
        for district, share, names in districts:
            weights = [0.6 ** i for i in range(len(names))]  # the first neighbourhood writes the most
            for _ in range(round(n * share)):
                out.append({"province": province, "district": district,
                            "neighbourhood": rng.choices(names, weights)[0] + " Mahallesi"})
    return out

