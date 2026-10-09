"""Team dispatch: which field team should take which request. The app only SUGGESTS; the coordinator confirms.

Teams (ekipler.json) are registered by the coordinator: name, province, district, neighbourhood, skills, how many
tasks they can hold at once. A request becomes a task when its needs are known (decided automatically or checked by a
volunteer). Tasks are suggested in priority order (rescue first): among the free teams that have the skill the task's
most urgent need calls for, the closest one with the fewest open tasks is suggested. There are no maps or coordinates
offline, so "closest" is a ladder (DISTANCES): the same neighbourhood, then the same postal area (PTT gives one code to
a group of neighbouring quarters), then the same district, then the same province.

Task life cycle: oneri (suggested) -> atandi (confirmed by the coordinator) -> yolda (team on its way)
-> tamamlandi (done); destek (team asks for help) and iptal (cancelled) are also possible.

Scouting tasks ("kesif") come from the silence radar (silence.py), not from a message: a place nobody has written from.
They need the skill "kesif", rank after every task that comes from a request, and so only take a team that has nothing
more urgent to do. The team looks at the place and reports; "destek" (a team asks for help) means there is need there.
"""
import json
import random
import threading
import time
from pathlib import Path

from location import postal_code
from policy import NAMES, PRIORITY

HERE = Path(__file__).resolve().parent
TEAMS, TASKS = HERE / "ekipler.json", HERE / "gorevler.json"
SKILLS = {"arama-kurtarma": "Arama-kurtarma", "ekipman": "İş makinesi / ekipman", "saglik": "Sağlık",
          "lojistik": "Lojistik (su, gıda, barınma)", "arac": "Araç / taşıma", "kesif": "Keşif / durum tespiti"}
SKILL_FOR = {"Enkaz Kaldirma": "arama-kurtarma", "Arama Ekipmani": "ekipman", "Saglik": "saglik",
             "Su": "lojistik", "Yemek": "lojistik", "Barınma": "lojistik", "Isinma": "lojistik", "Giysi": "lojistik",
             "Elektrik Kaynagi": "lojistik", "Lojistik": "arac"}
OPEN = ("oneri", "atandi", "yolda", "destek")  # states that hold a team
DISTANCES = ["aynı mahalle", "yakın mahalle (aynı posta kodu)", "aynı ilçe", "aynı il", "konum belirsiz", "başka il"]
_lock = threading.Lock()


def _load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _save(path, rows):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def teams():
    return _load(TEAMS)


def tasks():
    return _load(TASKS)


def add_team(name, province, district, skills, capacity=1, neighbourhood=""):
    """Register a team; it gets a 4-digit code that its members type on the field page."""
    with _lock:
        rows = teams()
        used = {t["kod"] for t in rows}
        code = next(c for c in (f"{random.randint(1000, 9999)}" for _ in range(1000)) if c not in used)
        team = {"id": max([t["id"] for t in rows], default=0) + 1, "ad": name.strip()[:60], "il": province or "",
                "ilce": district or "",
                "mahalle": (neighbourhood or "") if district else "", "beceriler": [s for s in skills if s in SKILLS], "kapasite": max(1, int(capacity)),
                "kod": code, "konum_notu": ""}
        rows.append(team)
        _save(TEAMS, rows)
        return team


def remove_team(team_id):
    with _lock:
        _save(TEAMS, [t for t in teams() if t["id"] != team_id])
        rows = tasks()
        for task in rows:  # its open tasks go back to the queue
            if task.get("ekip") == team_id and task["durum"] in OPEN:
                task.update(ekip=None, durum="bekliyor")
        _save(TASKS, rows)


def need_skill(labels):
    """The skill of the most urgent need in a message (PRIORITY order), or None for a message with no need."""
    for label in PRIORITY:
        if label in labels and label in SKILL_FOR:
            return SKILL_FOR[label]
    return None


def _distance(team, task):
    """An index into DISTANCES: 0 same neighbourhood, 1 same postal area, 2 same district, 3 same province (or the
    district of one side unknown), 4 province unknown, 5 another province."""
    if task.get("il") and team["il"] and task["il"] != team["il"]:
        return 5
    if not task.get("il") or not team["il"]:
        return 4
    if not (task.get("ilce") and team["ilce"] and task["ilce"] == team["ilce"]):
        return 3
    here, there = task.get("mahalle") or "", team.get("mahalle") or ""
    if here and there:
        if here == there:
            return 0
        code = postal_code(task["il"], task["ilce"], here)
        if code and code == postal_code(team["il"], team["ilce"], there):
            return 1
    return 2


def _load_of(team_id, rows):
    return sum(1 for t in rows if t.get("ekip") == team_id and t["durum"] in OPEN)


def suggest(requests):
    """requests: [{text, labels, confidence, place}] with known needs. Creates tasks for the new ones (same text is
    not tasked twice) and suggests a team for every task still waiting. Returns all tasks."""
    with _lock:
        rows, crew = tasks(), teams()
        known = {t["mesaj"] for t in rows}
        for r in requests:
            skill = need_skill(r["labels"])
            if skill is None or r["text"] in known:
                continue
            place = r.get("place") or {}
            rows.append({"id": max([t["id"] for t in rows], default=0) + 1, "mesaj": r["text"],
                         "ihtiyaclar": [NAMES[label] for label in PRIORITY if label in r["labels"] and label in SKILL_FOR],
                         "oncelik": min(PRIORITY.index(label) for label in r["labels"] if label in SKILL_FOR),
                         "guven": round(float(r.get("confidence", 0)), 2), "beceri": skill,
                         "il": place.get("province") or "", "ilce": place.get("district") or "",
                         "mahalle": place.get("neighbourhood") or "", "adres": place.get("address") or "",
                         "not": r.get("note") or "", "ekip": None, "durum": "bekliyor",
                         "zaman": {"olusturuldu": time.strftime("%H:%M")}})
            known.add(r["text"])
        by_id = {m["id"]: m for m in crew}
        for task in rows:  # keep the distance of held tasks current (a team may have moved or been edited)
            if task["durum"] in OPEN and task.get("ekip") in by_id:
                task["uzaklik"] = _distance(by_id[task["ekip"]], task)
        waiting = sorted((t for t in rows if t["durum"] == "bekliyor"), key=lambda t: (t["oncelik"], -t["guven"], t["id"]))
        for task in waiting:
            free = [m for m in crew if task["beceri"] in m["beceriler"] and _load_of(m["id"], rows) < m["kapasite"]
                    and m["id"] not in task.get("reddedilen", [])]  # a team the coordinator turned down is not offered again
            if not free:
                task["neden"] = "uygun boş ekip yok"
                task.pop("uzaklik", None)
                continue
            best = min(free, key=lambda m: (_distance(m, task), _load_of(m["id"], rows), m["id"]))
            task.update(ekip=best["id"], durum="oneri", uzaklik=_distance(best, task))
            task.pop("neden", None)
        _save(TASKS, rows)
        return rows


def add_scouting(places):
    """places: [{"il", "ilce", "mahalle", "nufus", "beklenen"}] from the silence radar. One scouting task for each place
    that has none yet (a cancelled one does not count). Returns the tasks created."""
    with _lock:
        rows = tasks()
        have = {(t.get("il"), t.get("ilce"), t.get("mahalle")) for t in rows if t.get("tur") == "kesif" and t["durum"] != "iptal"}
        created = []
        for p in places:
            key = (p.get("il") or "", p.get("ilce") or "", p.get("mahalle") or "")
            if not key[0] or key in have:
                continue
            have.add(key)
            where = ", ".join(x for x in reversed(key) if x)
            expected = f" (bölgenin mesaj hızına göre yaklaşık {round(p['beklenen'])} mesaj beklenirdi)" if p.get("beklenen") else ""
            task = {"id": max([t["id"] for t in rows], default=0) + 1, "tur": "kesif",
                    "mesaj": f"{where}: yaklaşık {int(p.get('nufus') or 0)} kişilik yerden mesaj gelmedi{expected}. "
                             "Durumu yerinde görüp bildirin; yardım gerekiyorsa \"Ek ekip lazım\" deyin.",
                    "ihtiyaclar": ["Keşif (durum tespiti)"], "oncelik": len(PRIORITY), "guven": 0, "beceri": "kesif",
                    "il": key[0], "ilce": key[1], "mahalle": key[2], "adres": "", "nufus": int(p.get("nufus") or 0),
                    "ekip": None, "durum": "bekliyor", "zaman": {"olusturuldu": time.strftime("%H:%M")}}
            rows.append(task)
            created.append(task)
        _save(TASKS, rows)
        return created


def set_state(task_id, state, team_code=None):
    """Coordinator (no code) may confirm, cancel or release a task; a team (with its code) may report on its own task."""
    allowed_coordinator = {"atandi", "iptal", "bekliyor", "tamamlandi"}
    allowed_team = {"yolda", "tamamlandi", "destek"}
    with _lock:
        rows, crew = tasks(), teams()
        task = next((t for t in rows if t["id"] == task_id), None)
        if task is None:
            return None
        if team_code is not None:
            team = next((m for m in crew if m["kod"] == team_code), None)
            if team is None or task.get("ekip") != team["id"] or state not in allowed_team:
                return None
        elif state not in allowed_coordinator:
            return None
        if state == "bekliyor":
            if task.get("ekip") is not None:
                task.setdefault("reddedilen", []).append(task["ekip"])
            task["ekip"] = None
            task.pop("uzaklik", None)
        task["durum"] = state
        task.setdefault("zaman", {})[state] = time.strftime("%H:%M")
        _save(TASKS, rows)
        return task


def team_view(team_code):
    """What a field team sees: its own open tasks, most urgent first."""
    team = next((m for m in teams() if m["kod"] == team_code), None)
    if team is None:
        return None
    mine = [t for t in tasks() if t.get("ekip") == team["id"] and t["durum"] in ("atandi", "yolda", "destek")]
    return {"ekip": {k: team.get(k, "") for k in ("ad", "il", "ilce", "mahalle", "beceriler")},
            "gorevler": sorted(mine, key=lambda t: (t["oncelik"], t["id"]))}
