"""Where is the request? Province, district, neighbourhood and an address hint for dispatch, with a gazetteer and no model.

The gazetteer covers all of Turkey: 81 provinces, 973 districts, 32,254 neighbourhoods and 18,183 villages (app/veri,
TurkiyeAPI 2025 data set, MIT licence; its sources are TÜİK, PTT and HGM). A few rules keep wrong matches rare:

- a province or district name must start a word, and only common Turkish suffixes may follow (Antakya'da, Hataylı)
- district names that are also everyday words (Kale "castle", Olur "okay", Araç "vehicle", Termal "thermal") and names
  of three letters or fewer (Of, Çal, Tut) count only next to their province ("Malatya Kale") or before "ilçesi"
- district names that are also first names or surnames (Defne, Ceyhan, Fatih) need their province or a locative
  suffix (Defne'de); province names that are also words or names (Ağrı "pain", Ordu "army", Aydın) need a capital
  letter, an apostrophe or "ili"
- a district name shared by several provinces, or used by many neighbourhoods (Karşıyaka), needs its province
- a neighbourhood or village is read from the words before "mahallesi", "mah.", "mh." or "köyü" and looked up inside
  the district or province found; a neighbourhood that exists in one district only also gives that district
- when a name is still ambiguous, the provinces of the disaster area (FOCUS) are preferred

    from location import locate
    locate("Antakya Cumhuriyet mahallesinde 4 katlı bina çöktü")
    -> {"province": "Hatay", "district": "Antakya", "neighbourhood": "Cumhuriyet Mahallesi",
        "address": "Cumhuriyet mahallesinde"}
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).parent / "veri"
# the 11 provinces of the 6 February 2023 earthquakes; ties between equally likely places go to them
FOCUS = {"Kahramanmaraş", "Hatay", "Gaziantep", "Malatya", "Adıyaman", "Osmaniye", "Diyarbakır", "Şanlıurfa", "Adana",
         "Kilis", "Elazığ"}
DISTRICT_ALIASES = {"Onikişubat": ["oniki şubat"]}
PROVINCE_ALIASES = {"Kahramanmaraş": ["maraş", "kmaraş"], "Şanlıurfa": ["urfa"], "Gaziantep": ["antep", "gantep"],
                    "Afyonkarahisar": ["afyon"]}  # not "İçel" (old name of Mersin): it is also a surname
# folded names; see the module docstring
AMBIGUOUS_PROVINCES = {"agri", "ordu", "tokat", "van", "batman", "kars", "mus", "aydin", "karaman"}
COMMON_WORDS = {
    "merkez", "kale", "bahce", "maden", "pazar", "kemer", "kiraz", "saray", "ulus", "cubuk", "bala", "akdeniz", "termal",
    "olur", "arac", "araban", "kose", "ulas", "orta", "genc", "sogut", "susuz", "guney", "ciftlik", "konak", "hamur",
    "bulanik", "kangal", "egil", "karpuzlu", "elmali", "cinar", "yenice", "ortakoy", "uzunkopru", "koprukoy", "hocalar",
    "akincilar", "kumlu", "kumluca", "cifteler", "bayat", "dinar", "yumurtalik", "adalar", "avcilar", "menemen", "tire",
    "cesme", "dikili", "bayindir", "karaburun", "tuzla", "evren", "gunyuzu", "pinarbasi", "yazihan", "derecik", "sarayonu",
    "bodrum", "persembe", "carsamba", "19 mayis",
}
PERSON_NAMES = {
    "fatih", "kartal", "ceyhan", "seyhan", "selim", "gulnar", "ilgaz", "defne", "korkut", "bozkurt", "karatas", "kozan",
    "aladag", "imamoglu", "turkoglu", "selcuk", "menderes", "kemalpasa", "erdemli", "osmangazi", "yunusemre", "akyurt",
    "yildirim",
}
MANY_NEIGHBOURHOODS = 30  # a district name used by this many neighbourhoods or villages is read as a neighbourhood

_W = r"[\wçğıöşüÇĞİÖŞÜ]"
ADDRESS_WORDS = "|".join([
    r"(?:mahalle|sokak|sokağ|cadde|bulvar|apartman|sitesi|blok|köy)" + _W + "*",  # full words with suffixes
    r"(?:mah|mh|sok|sk|cad|cd|apt|ap)\.?(?!" + _W + ")",  # abbreviations, not the start of a longer word
    r"no ?: ?\d+",
])
_KEY = re.compile(r"(?<!" + _W + ")(?:" + ADDRESS_WORDS + ")", re.IGNORECASE)
_BEFORE = re.compile(r"(?:" + _W + r"[\w.'çğıöşüÇĞİÖŞÜ]*\s+){1,2}$")  # the name in front, e.g. "Cumhuriyet" mahallesi
_AFTER = re.compile(r"[\s.,:/-]*\d+[a-zA-Z]?(?:\s*/\s*\d+)?")  # a number right after the last key word (sokak 12)
_TOKEN = re.compile(r"[^\W_]+")
_WORD = re.compile(r"[^\W\d_]+|\d+")  # letters and digits apart: "No:70Elbistan" -> "70", "Elbistan"
_APOSTROPHES = ("'", "’", "`", "´")
LONG_NAME = 7  # a name this long may run into the next word, as in "KAHRAMANMARAŞAFAD" (lines joined without a space)
_RUN_ON = ("mahalle", "sokak", "sokag", "cadde", "bulvar", "apartman", "sitesi", "blok")  # any name may: HATAYAPARTMANDA

# folded suffixes that may follow a place name: case endings, -li "from", -dir "is", -dayız "we are in"
_CASE = {"", "a", "e", "i", "u", "in", "un", "da", "de", "ta", "te", "dan", "den", "tan", "ten", "la", "le", "daki",
         "deki", "taki", "teki", "dir", "dur", "tir", "tur"}
SUFFIXES = (_CASE | {"y" + s for s in ("a", "e", "i", "u", "la", "le")}
            | {"n" + s for s in ("in", "un", "da", "de", "dan", "den", "daki", "deki")}
            | {li + p for li in ("li", "lu") for p in ("", "ler", "lar")}
            | {s + p for s in ("da", "de", "ta", "te") for p in ("yim", "yiz", "yum", "yuz")})
ABLATIVE = {"dan", "den", "tan", "ten", "ndan", "nden"}
LOCATIVE = {s for s in SUFFIXES if s.lstrip("n")[:2] in ("da", "de", "ta", "te") and s.lstrip("n") not in ABLATIVE}


def _lower(text):
    return text.replace("I", "ı").replace("İ", "i").lower()


def _fold(text):
    """Lower case the Turkish way and drop diacritics, so 'ANTAKYA', 'antakya' and 'Antakyada' all match."""
    return _lower(text).translate(str.maketrans("çğıöşüâîû", "cgiosuaiu"))


def _key(name):
    """'100.Yıl' -> '100 yil', 'Gözecik (Merkez Bucağı)' -> 'gozecik'"""
    return " ".join(_TOKEN.findall(_fold(name.split("(")[0])))


_ORDER = {c: i for i, c in enumerate("abcçdefgğhıijklmnoöprsştuüvyz")}


def _tr_order(name):
    return [_ORDER.get(c, 100 + ord(c)) for c in _lower(name)]


def _load(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


_PROV_ROWS = _load("provinces")
_PROV = {p["id"]: p["name"] for p in _PROV_ROWS}
_DIST_ROWS = _load("districts")
_DIST = {d["id"]: (d["name"], _PROV[d["provinceId"]]) for d in _DIST_ROWS}
POPULATION = {p["name"]: p["population"] for p in _PROV_ROWS}  # province -> people
POPULATION.update({(_PROV[d["provinceId"]], d["name"]): d["population"] for d in _DIST_ROWS})  # (province, district) -> people
DISTRICTS = {p: sorted((d for d, dp in _DIST.values() if dp == p), key=_tr_order)
             for p in sorted(_PROV.values(), key=_tr_order)}  # province -> its districts, in Turkish order


def _index(pairs):
    """{first word: [(other words, value)]} from (folded name, value) pairs"""
    out = defaultdict(list)
    for name, value in pairs:
        words = name.split()
        out[words[0]].append((tuple(words[1:]), value))
    return out


_PROV_INDEX = _index([(_key(p), p) for p in _PROV.values()]
                     + [(_key(a), p) for p, aliases in PROVINCE_ALIASES.items() for a in aliases])
_by_name = defaultdict(list)
for _d, _p in _DIST.values():
    _by_name[_key(_d)].append((_d, _p))
    for _a in DISTRICT_ALIASES.get(_d, []):
        _by_name[_key(_a)].append((_d, _p))
_DIST_INDEX = _index(_by_name.items())

# neighbourhoods and villages: folded name -> [(display name, province, district, "mahalle" or "koy", postal code, people)]
_NB = defaultdict(list)
for _kind, _file in (("mahalle", "neighborhoods"), ("koy", "villages")):
    for _n in _load(_file):
        _d, _p = _DIST[_n["districtId"]]
        _NB[_key(_n["name"])].append((_n["name"] + (" Mahallesi" if _kind == "mahalle" else " Köyü"), _p, _d, _kind,
                                      _n.get("postalCode") or "", _n.get("population") or 0))
_NB_COUNT = Counter({name: len(rows) for name, rows in _NB.items()})
_NB_IN = defaultdict(list)  # (province, district) -> [(folded name, row)]
for _name, _rows in _NB.items():
    for _r in _rows:
        _NB_IN[_r[1], _r[2]].append((_name, _r))
_POSTAL = {(r[1], r[2], r[0]): r[4] for _rows in _NB.values() for r in _rows}


def places_of(province, district):
    """The neighbourhoods and villages of a district as (display name, kind, people), largest first. Two places of one
    district with the same name (244 of 50,437) cannot be told apart in a message, so they count as one."""
    people = defaultdict(int)
    for _, r in _NB_IN[province, district]:
        people[r[0], r[3]] += r[5]
    return sorted(((name, kind, n) for (name, kind), n in people.items()), key=lambda t: -t[2])


def neighbourhoods(province, district):
    """The neighbourhoods and villages of a district, as locate() writes them, in Turkish order."""
    return sorted((name for p, d, name in _POSTAL if p == province and d == district), key=_tr_order)


def postal_code(province, district, neighbourhood):
    """PTT postal code of a neighbourhood or village. One code covers a group of neighbouring quarters (in Antakya,
    31030 is Akevler, Cebrail, Ekinci, Odabaşı and six others), so a shared code means "close by"."""
    return _POSTAL.get((province, district, neighbourhood), "")


_NB_JOINED = defaultdict(list)  # "İsmet Paşa" and "İsmetpaşa", "Sümerevler" and "Sümer evler" are written both ways
for _name, _rows in _NB.items():
    _NB_JOINED[_name.replace(" ", "")] += _rows
# names that may be read without "mahallesi" next to them: rare (at most 10 places) and not too short
RARE_NEIGHBOURHOOD = 10
_NB_BARE = {name: rows for name, rows in _NB_JOINED.items() if len(name) >= 5 and len(rows) <= RARE_NEIGHBOURHOOD}


def _known(word):
    """Is the word a province or district name, or does it start with one followed by a suffix?"""
    w = [_fold(word)]
    return bool(_scan(w, [""], _PROV_INDEX, run_on=False) or _scan(w, [""], _DIST_INDEX, run_on=False))


def _tokens(text):
    """Word spans. Many messages lost their line breaks, so words are also cut where the case changes:
    'AntakyaLütfen' -> 'Antakya', 'Lütfen'; 'HATAYCumhuriyet' -> 'HATAY', 'Cumhuriyet'; 'MARAŞses' -> 'MARAŞ', 'ses'."""
    spans = []
    for m in _WORD.finditer(text):
        w, start = m.group(0), 0
        for k in range(1, len(w)):
            if w[k - 1].islower() and w[k].isupper():
                cut = k
            elif k >= 2 and w[k - 2].isupper() and w[k - 1].isupper() and w[k].islower():
                # does the last capital end the first word (MARAŞses, APARTMANIhatay) or start the next (HATAYCumhuriyet)?
                nxt = re.match(r"[^\W\d_][^\W\d_A-ZÇĞİÖŞÜ]*", w[k - 1:]).group(0)
                cut = k if _known(w[start:k]) or not _known(nxt) and _known(nxt[1:]) else k - 1
            else:
                continue
            if cut > start:
                spans.append((m.start() + start, m.start() + cut))
                start = cut
        spans.append((m.start() + start, m.end()))
    return spans


def _kind(word):
    """'mahalle' or 'koy' for the words that end a neighbourhood or village name, 'street' for other address words"""
    low = _lower(word)  # "mahallede" (in the neighbourhood) and "köyün" (of the village) do not follow a name
    if low.startswith(("mahallesi", "mahalesi", "mahhallesi", "mahellesi", "mahlesi")) or low in (
            "mahalle", "mah", "mh", "mhl", "mahl"):
        return "mahalle"
    if low.startswith("köyü") and low != "köyün" or low == "köy":
        return "koy"
    if low.startswith(("sokak", "sokağ", "cadde", "bulvar", "apartman", "sitesi", "blok")) or low in (
            "sok", "sk", "cad", "cd", "blv", "bulv", "apt", "ap", "site", "yolu", "yolunda", "yolundaki"):  # "Kadirli yolu" is a road
        return "street"
    return None


def _scan(words, gaps, index, caps=None, shortest=LONG_NAME, run_on=True):
    """Every place name of index that starts a word: dicts with token span, value, folded name and suffix. In a word
    written in capitals (caps), a name at least `shortest` letters long may also end it: LAZIMKAHRAMANMARAŞ."""
    hits = []
    for i, w in enumerate(words):
        before = len(hits)
        for k in range(len(w), 1, -1):
            found = None
            for rest, value in index.get(w[:k], ()):
                last, tail = i + len(rest), w[k:]
                if rest:  # several words: the first ones exact, the last one may carry a suffix
                    if k < len(w) or last >= len(words) or tuple(words[i + 1:last]) != rest[:-1] \
                            or not words[last].startswith(rest[-1]):
                        continue
                    tail = words[last][len(rest[-1]):]
                if tail in SUFFIXES or (run_on and not rest and (k >= LONG_NAME or tail.startswith(_RUN_ON))):
                    found = {"i": i, "j": last, "value": value, "name": " ".join((w[:k],) + rest), "suffix": tail,
                             "apostrophe": False}
                    break
            if found:
                j = found["j"]
                if not found["suffix"] and j + 1 < len(words) and gaps[j] in _APOSTROPHES:  # Hatay'da
                    found["apostrophe"] = True
                    found["suffix"] = words[j + 1] if words[j + 1] in SUFFIXES else ""
                hits.append(found)
                break
        if len(hits) == before and caps and caps[i]:
            tail = next((w[k:] for k in range(1, len(w) - shortest + 1) if any(not r for r, _ in index.get(w[k:], ()))), None)
            if tail:
                value = next(v for r, v in index[tail] if not r)
                hits.append({"i": i, "j": i, "value": value, "name": tail, "suffix": "", "apostrophe": False, "inside": True})
    return hits


def _bare(words):
    """(start, end, rows) for rare neighbourhood names in the words, longest first at each start; the last word may
    carry a suffix (Akevlerde)"""
    out = []
    for a in range(len(words)):
        for n in range(min(4, len(words) - a), 0, -1):
            joined = "".join(words[a:a + n])
            last = words[a + n - 1]
            rows = _NB_BARE.get(joined) or next((_NB_BARE[joined[:-len(x)]] for x in SUFFIXES
                                                 if x and len(x) < len(last) and joined.endswith(x)
                                                 and joined[:-len(x)] in _NB_BARE), None)
            if rows:
                out.append((a, a + n, rows))
                break
    return out


def locate(text, focus=FOCUS):
    """Province, district, neighbourhood and an address hint found in the message; None where nothing is found."""
    t = text.replace("\u0307", "")  # a decomposed dotted capital I would split the word
    spans = _tokens(t)
    originals = [t[a:b] for a, b in spans]
    words = [_fold(w) for w in originals]
    gaps = [t[spans[i][1]:spans[i + 1][0]].strip() for i in range(len(spans) - 1)] + [""]
    kinds = [_kind(w) for w in originals]
    caps = [len(w) > 1 and w.isupper() for w in originals]

    # 1. the words before an address word name a neighbourhood, village or street, not a province or district
    used, phrases = set(), []
    for j, kind in enumerate(kinds):
        if kind == "street" and j and not kinds[j - 1]:
            used.add(j - 1)  # "Malatya caddesi", "Defne sokak", "Yeşilyurt apartmanı"
        if kind not in ("mahalle", "koy"):
            continue
        for n in range(min(4, j), 0, -1):
            span = range(j - n, j)
            if any(kinds[k] for k in span):
                continue
            name = " ".join(words[k] for k in span)
            exact, joined = _NB.get(name, []), _NB_JOINED.get(name.replace(" ", ""), [])
            if joined:  # "köyü" prefers villages, "mahallesi" neighbourhoods; the exact spelling before the other one
                phrases.append((name, [r for r in exact if r[3] == kind] or exact,
                                [r for r in joined if r[3] == kind] or joined))
                used.update(span)
                break

    def follows(h, *starts):
        return h["j"] + 1 < len(words) and words[h["j"] + 1].startswith(starts)

    def places(skip):
        """2. province names and 3. district names outside the skipped words"""
        provinces = []
        for h in _scan(words, gaps, _PROV_INDEX, caps, 5):
            w = originals[h["i"]]
            if h["i"] in skip or h["name"] in AMBIGUOUS_PROVINCES and not (
                    (w[:1].isupper() and w[1:2].islower()) or h["apostrophe"] or follows(h, "il", "merkez")):
                continue
            provinces.append(h)
        mentioned = {h["value"] for h in provinces}
        districts = []  # (token, district, province)
        for h in _scan(words, gaps, _DIST_INDEX, caps):
            if h["i"] in skip:
                continue
            rows, name = h["value"], h["name"]
            own = [r for r in rows if r[1] in mentioned]
            if h.get("inside") and not own:  # BAŞAKŞEHİR is not Akşehir: a name inside a word needs more support
                rows = [r for r in rows if r[1] in focus]
            if name in COMMON_WORDS or len(name) <= 3:
                near = {p["value"] for p in provinces if abs(p["i"] - h["i"]) <= 2}
                choice = [r for r in own if r[1] in near or follows(h, "ilce")]
            elif own:
                choice = own
            elif name in PERSON_NAMES and h["suffix"] not in LOCATIVE:
                choice = []
            else:
                in_focus = [r for r in rows if r[1] in focus]
                if len(in_focus) == 1:
                    choice = in_focus
                elif len(rows) == 1 and _NB_COUNT[name] < MANY_NEIGHBOURHOODS:
                    choice = rows
                else:
                    choice = []
            if not choice:  # "Defne Armutlu mahallesi": a neighbourhood of the district is named too, so it is a place
                near_nb = {(r[1], r[2]) for _, _, nb in phrases for r in nb}
                choice = [r for r in h["value"] if (r[1], r[0]) in near_nb]
                choice = choice if len(choice) == 1 else []
            if choice:
                districts.append((h["i"],) + choice[0])
        return provinces, districts

    # hashtags (#hatay #antakya #kahramanmaraş) are often added to every message, so they count only when the text
    # itself names no place
    hashtags = {i for i, (a, _) in enumerate(spans) if a and t[a - 1] == "#"}
    provinces, districts = places(used | hashtags)
    if not provinces and not districts:
        provinces, districts = places(used)

    # 4. the province with the most support: a district in it that is named together with it, then the disaster area,
    # then any district in it, then a rare neighbourhood name in it, then not only named as an origin
    # ("İstanbul'dan"), then the earliest mention
    first = {}
    for i, p in [(h["i"], h["value"]) for h in provinces] + [(i, p) for i, _, p in districts]:
        first[p] = min(first.get(p, i), i)
    rare = [rows for _, _, rows in phrases if len({r[1] for r in rows}) <= 3]

    def rank(p):
        named = any(h["value"] == p for h in provinces)
        has_district = any(dp == p for _, _, dp in districts)
        return (named and has_district, p in focus, has_district, any(r[1] == p for rows in rare for r in rows),
                any(h["value"] == p and h["suffix"] not in ABLATIVE for h in provinces), -first[p])
    province = max(first, key=rank) if first else None
    district = next((d for _, d, p in districts if p == province), None)
    if province and not district and "Merkez" in DISTRICTS[province] and any(
            h["value"] == province and follows(h, "merkez") for h in provinces):
        district = "Merkez"

    # 5. the neighbourhood or village, inside the province and district when they are known. People often give the
    # city instead of the district ("Antakya" for Defne), so a name found in one other district of the province moves
    # the district there.
    def pick(name, rows):
        if not province:
            in_focus = [r for r in rows if r[1] in focus]
            return rows if len(rows) == 1 else in_focus if len(in_focus) == 1 else []
        inside = [r for r in rows if r[1] == province]
        here = [r for r in inside if r[2] == district]
        if district and not here:  # "Şükrü Kanatlı" for General Şükrü Kanatlı, a name of the district itself
            here = [r for n, r in _NB_IN[province, district] if n.endswith(" " + name)][:1]
        return here or (inside if not district or len({r[2] for r in inside}) == 1 else [])

    neighbourhood = None
    found = list(phrases)
    if province:  # names without "mahallesi" count when they stand next to an address word or a place name
        anchors = ({k for k, kind in enumerate(kinds) if kind == "street"} | {h["i"] for h in provinces}
                   | {i for i, _, _ in districts})
        names = {k for h in provinces for k in range(h["i"], h["j"] + 1)} | {i for i, _, _ in districts} | used
        for a, b, rows in _bare(words):
            if not names & set(range(a, b)) and any(a - 2 <= x < b + 2 and not a <= x < b for x in anchors):
                found.append((" ".join(words[a:b]), [], rows))
    for name, exact, joined in found:
        sel = pick(name, exact) or pick(name, joined)
        if sel:
            neighbourhood = sel[0][0]
            if len({(r[1], r[2]) for r in sel}) == 1:  # one district has it, so the district is known too
                province, district = sel[0][1], sel[0][2]
            break

    address = None
    keys = list(_KEY.finditer(text))
    if keys:  # from the first key word, through every key word that follows within 40 characters
        start, end = keys[0].start(), keys[0].end()
        for k in keys[1:]:
            if k.start() - end > 40:
                break
            end = k.end()
        last = keys[0] if end == keys[0].end() else next(k for k in keys if k.end() == end)
        numbered = last.group(0).lower().startswith(("sok", "sk", "cad", "cd", "bulvar", "apt", "ap", "blok"))
        tail = _AFTER.match(text, end) if numbered else None
        end = tail.end() if tail else end
        head = _BEFORE.search(text[max(0, start - 40):start])
        start = start - len(head.group(0)) if head else start
        address = re.sub(r"\s+", " ", text[start:end]).strip(" ,.;:-")[:100]
    return {"province": province, "district": district, "neighbourhood": neighbourhood, "address": address}


if __name__ == "__main__":
    for t in ("Antakya Cumhuriyet mahallesinde 4 katlı bina çöktü enkaz altından ses geliyor",
              "ENKAZ ALTINDAKİ ANNEMDEN 2 GÜNDÜR HABER YOK ELBİSTAN GÜL APARTMANI",
              "Maraş merkez çadır kentte 30 aile var", "Hatay İskenderun Mustafa Kemal mah. 5. sokak no: 12",
              "İstanbul'dan yazıyorum, annem Hatay'da Ekinci mahallesinde enkaz altında",
              "Malatya Kale ilçesi Bahçe köyü su yok", "bahçede çadır kurduk termal kamera lazım",
              "Van Erciş Yeni mahalle 3 kişi enkaz altında", "ordu yardıma geldi mi", "Defne'de su yok",
              "Defne Yılmaz enkaz altında", "Odabaşı mahallesi yıkılan bina", "Allah yardımcımız olsun"):
        print(locate(t), "|", t)
