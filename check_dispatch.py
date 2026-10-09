"""Check the team suggestion (app/dispatch.py) on an invented scenario, in temporary files; the app's own team and task
files are not touched.

    python check_dispatch.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import dispatch  # noqa: E402
from location import locate  # noqa: E402

RESCUE = ["Enkaz Kaldirma"]


def request(text, labels=RESCUE):
    return {"text": text, "labels": labels, "confidence": 0.9, "place": locate(text)}


def main():
    tmp = Path(tempfile.mkdtemp())
    dispatch.TEAMS, dispatch.TASKS = tmp / "ekipler.json", tmp / "gorevler.json"
    a = dispatch.add_team("A", "Hatay", "Antakya", ["arama-kurtarma"], 1, "Kışlasaray Mahallesi")  # postal code 31070
    b = dispatch.add_team("B", "Hatay", "Antakya", ["arama-kurtarma"], 1, "Odabaşı Mahallesi")  # 31030
    c = dispatch.add_team("C", "Hatay", "Antakya", ["arama-kurtarma"], 1, "Akevler Mahallesi")  # 31030
    d = dispatch.add_team("D", "Hatay", "Defne", ["arama-kurtarma", "saglik"], 2)

    rows = dispatch.suggest([request("Antakya Akevler mahallesi 432. sokak enkaz altında ses var")])
    assert (rows[0]["ekip"], dispatch.DISTANCES[rows[0]["uzaklik"]]) == (c["id"], "aynı mahalle"), rows[0]
    rows = dispatch.suggest([request("Antakya Cebrail mahallesi bina çöktü enkaz var")])  # C is busy now
    assert (rows[1]["ekip"], rows[1]["uzaklik"]) == (b["id"], 1), rows[1]  # Cebrail shares 31030 with Odabaşı
    rows = dispatch.suggest([request("Antakya Kuyulu mahallesi enkaz altında insanlar var")])
    assert (rows[2]["ekip"], rows[2]["uzaklik"]) == (a["id"], 1), rows[2]  # Kuyulu shares 31070 with Kışlasaray
    rows = dispatch.suggest([request("Antakya Ekinci mahallesi enkaz var")])  # every Antakya team is busy
    assert (rows[3]["ekip"], dispatch.DISTANCES[rows[3]["uzaklik"]]) == (d["id"], "aynı il"), rows[3]
    rows = dispatch.suggest([request("Antakya Emek mahallesi enkaz var")])  # D holds two tasks at most
    assert rows[4]["ekip"] == d["id"]
    rows = dispatch.suggest([request("Antakya Esenlik mahallesi enkaz var")])
    assert rows[5]["ekip"] is None and rows[5]["neden"] == "uygun boş ekip yok", rows[5]

    # the coordinator turns down a suggestion: that team is not offered again for the task (no other team is free, so
    # the task waits), and the freed team goes to the task that was waiting
    dispatch.set_state(rows[0]["id"], "bekliyor")
    rows = dispatch.suggest([])
    assert rows[0]["ekip"] is None and c["id"] in rows[0]["reddedilen"], rows[0]
    assert rows[5]["ekip"] == c["id"], rows[5]
    # a team may report only on its own task, and only with team states
    assert dispatch.set_state(rows[1]["id"], "yolda", team_code=a["kod"]) is None
    assert dispatch.set_state(rows[1]["id"], "yolda", team_code=b["kod"])["durum"] == "yolda"
    assert dispatch.set_state(rows[1]["id"], "atandi", team_code=b["kod"]) is None
    # a team that finishes its task becomes free for the waiting one
    dispatch.set_state(rows[1]["id"], "tamamlandi", team_code=b["kod"])
    rows = dispatch.suggest([])
    assert (rows[0]["ekip"], rows[0]["uzaklik"]) == (b["id"], 1), rows[0]  # Akevler and Odabaşı share 31030
    # scouting tasks (places nobody wrote from) rank after every task that comes from a request
    tmp2 = Path(tempfile.mkdtemp())
    dispatch.TEAMS, dispatch.TASKS = tmp2 / "ekipler.json", tmp2 / "gorevler.json"
    x = dispatch.add_team("X", "Hatay", "Antakya", ["arama-kurtarma", "kesif"], 1, "Odabaşı Mahallesi")
    place = {"il": "Hatay", "ilce": "Antakya", "mahalle": "Serinyol Mahallesi", "nufus": 21982, "beklenen": 156.7}
    made = dispatch.add_scouting([place])
    assert len(made) == 1 and made[0]["beceri"] == "kesif" and made[0]["tur"] == "kesif", made
    assert dispatch.add_scouting([place]) == []  # the same place gets no second task
    rows = dispatch.suggest([request("Antakya Cebrail mahallesi enkaz altında ses var")])
    rescue = next(t for t in rows if t.get("tur") != "kesif")
    scout = next(t for t in rows if t.get("tur") == "kesif")
    assert rescue["ekip"] == x["id"] and scout["ekip"] is None, (rescue, scout)  # the only team takes the request first
    dispatch.set_state(rescue["id"], "tamamlandi")
    rows = dispatch.suggest([])
    scout = next(t for t in rows if t.get("tur") == "kesif")
    assert scout["ekip"] == x["id"] and dispatch.DISTANCES[scout["uzaklik"]] == "aynı ilçe", scout
    dispatch.set_state(scout["id"], "iptal")
    assert len(dispatch.add_scouting([place])) == 1  # a cancelled scouting task does not block a new one
    print("ok: same neighbourhood, same postal area, same province, capacity, refusal, team codes, freed team, scouting")


if __name__ == "__main__":
    main()
