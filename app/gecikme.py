"""Delay cues in a help message: how long the people have waited, and what has happened to the rescue teams.

Rules on folded text, no model. Used for the short notes on the coordinator's cards and by check_need.py, which counts
the cues over the whole data set. A cue is only read when the wording is plain ("4 gündür", "91 saattir", "ekip
gelmedi", "çalışmayı bırakmışlar"); a message that says "saatlerdir" or "günlerdir" gives no number.

    from gecikme import waited_hours, team_status, life_signs
    waited_hours("Antakya 4 gündür enkaz altındalar")          -> 96
    team_status("ses geliyor ama ekip yok")                    -> "gelmedi"
    team_status("ekipler ses yok deyip gitmişler")             -> "yarida"
"""
import re

_WORDS = {"bir": 1, "iki": 2, "uc": 3, "dort": 4, "bes": 5, "alti": 6, "yedi": 7, "sekiz": 8, "dokuz": 9, "on": 10}
_NUM = r"(\d{1,3}|bir|iki|uc|dort|bes|alti|yedi|sekiz|dokuz|on)"
_START = r"(?<![\d.,/:])"  # not the end of a longer number, a time (16:40) or a date (10.02)
_DAYS = re.compile(_START + _NUM + r"\s*gun(?:dur|duru|den beri|u gecti| gecti| oldu|u asti)\b")
_HOURS = re.compile(_START + r"(\d{1,3})\s*saat(?:tir|dir|ten beri|den beri|i gecti| gecti| oldu|i asti| sonra)\b")
MAX_DAYS, MAX_HOURS, MIN_HOURS_AFTER = 15, 400, 48  # "6 saat sonra" is often the future ("6 saat sonra tır çıkıyor")

_WHO = r"(?:ekip(?:ler)?|afad|akut|kurtarma|yardim|kimse|ulasan|giden|gelen|gorevli|jandarma)"
_NOT_COME = (r"(?:hala\s*|hic\s*|henuz\s*|hicbir\s*)?(?:yok|yokmus|gelmedi|gelmemis|gelmiyor|ulasmadi|ulasmamis|ulasamadi|"
             r"ulasamiyor|gitmedi|gitmemis|girmedi|girmemis|olmadi|bulunmuyor|yetismedi)")
_NEVER = re.compile(r"\b" + _WHO + r"\s*(?:de |da )?" + _NOT_COME + r"\b|hic(?:bir)?\s*(?:ekip|yardim|kurtarma)")
_LEFT = re.compile(
    r"(?:ekip(?:ler)?|calisma(?:lar)?|arama|kurtarma)\s*(?:\w+\s*){0,3}"
    r"(?:biraktilar|birakmis(?:lar)?|durdurmus(?:lar)?|durdurdu(?:lar)?|durdu|durduruldu|gitmis(?:ler)?|"
    r"gitti(?:ler)?|terk\s*(?:etmis|etti|ediyor|etmeye|edip|ederek)\w*|geri\s*dondu\w*|yarida\s*birak\w*)"
    r"|yarida\s*birak\w*")
_FEW = re.compile(
    r"(?:ekip(?:ler)?|personel|kurtarma|makine|vinc)\s*(?:\w+\s*){0,2}(?:yetersiz|yetmiyor|yeterli degil|cok az|az sayida)"
    r"|yeterli?\s*(?:\w+\s*)?(?:ekip|sayida|personel|vinc|makine)\w*\s*(?:yok|degil)"
    r"|yeterince\s*(?:\w+\s*)?(?:ekip|vinc|makine)\w*\s*(?:yok|degil|gelmedi)")
_ALIVE = re.compile(
    r"\bses\s*(?:var|geliyor|geliyormus|geldi|alindi|alinmis|veriyor|veriyormus|duyuluyor|duyuldu|duyulmus)\b"
    r"|\b(?:sesi|sesini|sesleri|sesler)\s*(?:geliyor|geliyormus|geldi|var|duyuluyor|duyuldu|duyuyoruz|duyulmus)\b"
    r"|\bisi\s*(?:var|alindi|alinmis|tespit|goruntu\w*|sinyal\w*)\b|\bcanli\b|\byasiyor\w*|\bnefes\w*|kalp\s*atis\w*"
    r"|tikirti\w*|duvara\s*vur\w*|\bnabiz\w*|yasam\s*(?:belirti|sinyal)\w*|\bhayatta\b")
_NOT_ALIVE = re.compile(
    r"(?:ses|isi|nefes|nabiz|yasam\s*belirti\w*|yasam\s*sinyal\w*|canli)\s*(?:\w+\s*){0,1}"
    r"(?:yok|gelmiyor|gelmedi|alinmiyor|alinamadi|kesildi|duyulmuyor|degil)|\b(?:yasam\s*belirti\w*|ses)\s*yok")


_STAMPS = (re.compile(_START + r"(0?[6-9]|1[0-4])\s*[./]\s*0?2\s*[./]\s*(?:20)?23(?!\d)"),  # 10.02.2023
           re.compile(_START + r"(0?[6-9]|1[0-4])\s*subat\b"),  # 10 Şubat
           re.compile(r"\[(\d{1,2})/2\s+\d{1,2}:\d{2}\]"))  # [10/2 19:23], as a chat export writes it


def fold(text):
    """Lower case the Turkish way and drop diacritics."""
    return text.replace("I", "ı").replace("İ", "i").lower().translate(str.maketrans("çğıöşüâîû", "cgiosuaiu"))


def waited_hours(text):
    """The longest waiting time the message states, in hours, or None. 'Waiting' is the time the people have been under
    the rubble or without help: '4 gündür' -> 96, '91 saattir' -> 91."""
    f = fold(text)
    found = []
    for m in _DAYS.finditer(f):
        n = int(m.group(1)) if m.group(1).isdigit() else _WORDS[m.group(1)]
        if 1 <= n <= MAX_DAYS:
            found.append(n * 24)
    for m in _HOURS.finditer(f):
        n = int(m.group(1))
        if 1 <= n <= MAX_HOURS and not (m.group(0).endswith("sonra") and n < MIN_HOURS_AFTER):
            found.append(n)
    return max(found) if found else None


def stamped_day(text):
    """The day of February 2023 (6-14) the message itself writes down ('10.02.2023', '10 Şubat'), or None."""
    f = fold(text)
    for rx in _STAMPS:
        m = rx.search(f)
        if m and 6 <= int(m.group(1)) <= 14:
            return int(m.group(1))
    return None


def team_status(text):
    """What the message says about the rescue teams: 'yarida' (a team came and stopped or left), 'gelmedi' (no team or
    help has come), 'yetersiz' (too few teams or machines), or None. The first that applies, in this order; 'ekip
    yetersiz' is not read as 'gelmedi' even though 'ekip yok' is part of 'yeterli ekip yok'."""
    f = fold(text)
    if _LEFT.search(f):
        return "yarida"
    never, few = _NEVER.search(f), _FEW.search(f)
    if never and not (few and few.start() <= never.start() < few.end()):
        return "gelmedi"
    if few:
        return "yetersiz"
    return None


def life_signs(text):
    """True when the message reports a sign of life (a voice, heat, breathing, a pulse, a phone call) and does not
    say that there is none. The claim is the sender's; nobody has checked it."""
    f = fold(text)
    return bool(_ALIVE.search(f)) and not _NOT_ALIVE.search(f)


TEAM_NOTES = {"gelmedi": "ekip gelmemiş", "yarida": "çalışma yarıda kalmış", "yetersiz": "ekip yetersiz"}


def note(text):
    """A short line for a card, e.g. '96 saattir bekliyor · ekip gelmemiş'; empty when there is nothing to say."""
    parts = []
    h = waited_hours(text)
    if h:
        parts.append(f"{h // 24} gündür bekliyor" if h % 24 == 0 and h >= 48 else f"{h} saattir bekliyor")
    status = team_status(text)
    if status:
        parts.append(TEAM_NOTES[status])
    return " · ".join(parts)


if __name__ == "__main__":
    for t in ("Antakya 4 gündür enkaz altındalar, ekip yok", "ARKADAŞIMIZ 91 SAATTİR ENKAZ ALTINDA VE HALA EKİP GİTMEDİ",
              "ekipler ses gelmiyor diye çalışmayı durdurmuş", "6 saat sonra tır yola çıkacak", "saat 16:40'ta ses geldi",
              "yaşam belirtisi yok diye ekip bırakıp gitmiş", "ses var, ekip yetersiz", "Allah yardımcımız olsun"):
        print(repr(note(t)), life_signs(t), "|", t)
