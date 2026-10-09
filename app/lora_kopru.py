"""LoRa bridge: field radios <-> the triage app on this laptop, without internet or GSM.

A LoRa radio (for example an ESP32 board with a LoRa chip running the open Meshtastic firmware) is plugged into this
laptop by USB. The bridge
  - puts every text the radio receives into the app's inbox (the same inbox as the local-network form), except
  - status messages from field teams: "DURUM <team code> <task no> <yolda|tamamlandi|destek>", which update the task;
  - sends every task the coordinator confirms ("atandi") once over the radio as a short message (LoRa carries only about
    200 bytes, so long addresses are cut).
The app (python app/server.py) must be running on this laptop. Messages on a Meshtastic channel are encrypted with the
channel key; still, send only what a team needs.

    python app/lora_kopru.py --meshtastic COM5     # a Meshtastic radio on COM5 (pip install meshtastic)
    python app/lora_kopru.py --seri COM5           # a radio that prints each received text as one line (pip install pyserial)
    python app/lora_kopru.py --deneme              # no radio: type lines here as if they came over the air

Not tested with real radios yet: range and delivery must be measured in the field (tubitak/ogrenci_calismalari/5_lora_menzil_deneyi.md).
"""
import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

APP = "http://127.0.0.1:8765"
SENT = Path(__file__).resolve().parent / "lora_gonderilen.json"  # tasks already sent over the radio
MAX_BYTES = 200


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(APP + path, data=data, headers={"Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=10).read())
    except urllib.error.HTTPError as e:
        return {"ok": False, "http": e.code}


def fit(text, limit=MAX_BYTES):
    """Cut a message to what one LoRa packet carries (Turkish letters take two bytes in UTF-8)."""
    out = text.encode("utf-8")[:limit]
    return out.decode("utf-8", errors="ignore")


def handle_incoming(text, rssi=None):
    """A text that arrived over the radio: a team's status report or a new request."""
    words = text.strip().split()
    if len(words) == 4 and words[0].upper() == "DURUM" and words[2].isdigit():
        r = call("/api/ekip/durum", {"kod": words[1], "id": int(words[2]), "durum": words[3].lower()})
        return f"durum {'güncellendi' if r.get('durum') else 'reddedildi'}: görev {words[2]} -> {words[3]}"
    note = f"[LoRa{'' if rssi is None else f', {rssi} dBm'}] "
    r = call("/api/gelen", {"mesaj": note + text.strip()})
    return "talep gelen kutusuna eklendi" if r.get("ok") else f"talep eklenemedi: {r}"


def task_message(task, teams):
    team = next((t for t in teams if t["id"] == task.get("ekip")), None)
    hint, nb = task.get("adres") or "", task.get("mahalle") or ""
    named = nb and nb.split()[0].lower() in hint.lower()  # the address hint often names the neighbourhood already
    where = ", ".join(x for x in (hint, "" if named else nb, task.get("ilce"), task.get("il")) if x) or "adres yok"
    who = team["ad"] if team else "ekip"  # never the team's code: anyone on the channel could report with it
    return fit(f"GOREV {task['id']} {who}: {', '.join(task['ihtiyaclar'])} | {where}")


def new_confirmed_tasks():
    sent = set(json.loads(SENT.read_text(encoding="utf-8"))) if SENT.exists() else set()
    tasks = call("/api/gorevler").get("gorevler", [])
    teams = call("/api/ekipler").get("ekipler", [])
    fresh = [t for t in tasks if t["durum"] == "atandi" and t["id"] not in sent]
    return [(t["id"], task_message(t, teams)) for t in fresh], sent


def mark_sent(sent, task_id):
    sent.add(task_id)
    SENT.write_text(json.dumps(sorted(sent)), encoding="utf-8")


def outgoing_loop(send, every=15):
    while True:
        try:
            messages, sent = new_confirmed_tasks()
            for task_id, text in messages:
                send(text)
                mark_sent(sent, task_id)
                print(f"-> telsiz: {text}", flush=True)
        except OSError as e:
            print(f"uygulamaya ulaşılamadı: {e}", flush=True)
        time.sleep(every)


def run_meshtastic(port):
    try:
        from pubsub import pub
        import meshtastic.serial_interface
    except ImportError:
        sys.exit("Meshtastic kütüphanesi yok: pip install meshtastic")

    def on_receive(packet, interface):  # noqa: ARG001 (signature required by meshtastic)
        text = packet.get("decoded", {}).get("text")
        if text:
            print(f"<- telsiz: {text}  ({handle_incoming(text, packet.get('rxRssi'))})", flush=True)

    pub.subscribe(on_receive, "meshtastic.receive.text")
    radio = meshtastic.serial_interface.SerialInterface(devPath=port)
    outgoing_loop(lambda text: radio.sendText(text))


def run_serial(port, baud):
    try:
        import serial
    except ImportError:
        sys.exit("pyserial yok: pip install pyserial")
    link = serial.Serial(port, baud, timeout=1)
    threading.Thread(target=outgoing_loop, args=(lambda text: link.write((text + "\n").encode("utf-8")),),
                     daemon=True).start()
    while True:
        line = link.readline().decode("utf-8", errors="ignore").strip()
        if line:
            print(f"<- telsiz: {line}  ({handle_incoming(line)})", flush=True)


def run_test():
    """No radio: each typed line is treated as received over the air; outgoing messages are printed."""
    threading.Thread(target=outgoing_loop, args=(lambda text: None,), kwargs={"every": 3}, daemon=True).start()
    print("Deneme modu: telsizden gelmiş gibi bir satır yazın (çıkmak için Ctrl+C).", flush=True)
    for line in sys.stdin:
        if line.strip():
            print(f"<- telsiz: {line.strip()}  ({handle_incoming(line)})", flush=True)
    time.sleep(4)  # let the outgoing loop print once more


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--meshtastic", metavar="PORT")
    g.add_argument("--seri", metavar="PORT")
    g.add_argument("--deneme", action="store_true")
    a.add_argument("--baud", type=int, default=115200)
    args = a.parse_args()
    if args.meshtastic:
        run_meshtastic(args.meshtastic)
    elif args.seri:
        run_serial(args.seri, args.baud)
    else:
        run_test()
