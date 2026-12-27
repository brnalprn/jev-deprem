"""Build the public demo of the app into web_demo/site (deployed to Vercel).

usage: python web_demo/build.py            then: cd web_demo/site && vercel deploy --prod

site/public  the app's own pages (app/static); demo.js keeps teams and tasks inside the visitor's browser
site/api     one stateless function (api/index.py) that classifies messages with the app's fast model

Not published: the data set, the app's runtime files, the BERTurk model (too large) and the request form (gonder.html),
which somebody in need could take for a real one. The model file is only inside the function, not downloadable.
"""
import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT, SITE = HERE.parent, HERE / "site"
OUT = SITE / "public"
sys.path.insert(0, str(ROOT / "app"))
import server  # noqa: E402  (nothing is started or written)
from common import mask_strict  # noqa: E402
from location import _POSTAL, _tr_order, DISTRICTS, postal_code  # noqa: E402

BANNER = """<div style="padding:9px 16px;text-align:center;font-size:13px;line-height:1.45;background:#1d1d1f;color:#fff">
<b>Tanıtım demosu, gerçek yardım hattı değildir.</b> Acil durumda 112'yi arayın. Ekipler uydurmadır.
<button id="demo-reset" style="font:inherit;color:#fff;background:none;border:0;text-decoration:underline;cursor:pointer;padding:0 4px">Demoyu sıfırla</button></div>
"""


QUICK = """      <div class="glass card-box">
        <h2>Bir mesaj yazın <small>model hemen sınıflandırır</small></h2>
        <form class="tform" id="quick">
          <div class="row"><input type="text" id="quick-text" maxlength="1000" autocomplete="off" aria-label="Mesaj" placeholder="Örn. Antakya'da çadırdayız, su bitti">
            <button class="btn primary" id="quick-send" type="submit" style="flex:0 0 auto">Gönder</button></div>
        </form>
        <div id="quick-out" aria-live="polite" style="margin-top:10px" hidden></div>
        <p class="hint">Mesaj sınıflandırılmak için sunucuya gider, kaydedilmez. Gerçek ad, telefon ya da adres yazmayın.</p>
      </div>
"""


def swap(html, pairs):
    for old, new in pairs:
        assert html.count(old) == 1, f"{html.count(old)} matches in the page for: {old}"
        html = html.replace(old, new)
    return html


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def main():
    client = server.app.test_client()
    info = client.get("/api/info").get_json()
    info.update(field_urls=[], team_urls=[], last_retrain=None, examples=[mask_strict(m) for m in info["examples"]])
    info["models"] = [m for m in info["models"] if m["name"] == "tfidf"]

    teams = json.loads((ROOT / "app" / "ekipler.json").read_text(encoding="utf-8"))
    for n, t in enumerate(teams, 1):
        t["kod"] = f"{1000 + n}"  # not the codes used on the coordinator's computer
        t["postal"] = postal_code(t["il"], t["ilce"], t["mahalle"])
    d = server.dispatch
    data = {"info": info, "teams": teams, "skills": d.SKILLS, "skillFor": d.SKILL_FOR,
            "distances": d.DISTANCES, "districts": DISTRICTS}

    (OUT / "veri").mkdir(parents=True, exist_ok=True)
    (OUT / "data.js").write_text(f"window.DEMO_DATA={dump(data)};\n", encoding="utf-8")
    by_place = {}
    for (prov, dist, name), code in _POSTAL.items():
        by_place.setdefault((prov, dist), []).append([name, code])
    for n, (prov, districts) in enumerate(DISTRICTS.items()):
        rows = {x: sorted(by_place.get((prov, x), []), key=lambda r: _tr_order(r[0])) for x in districts}
        (OUT / "veri" / f"{n}.json").write_text(dump(rows), encoding="utf-8")
    shutil.copy(ROOT / "app" / "veri" / "LICENSE", OUT / "veri" / "LICENSE.txt")
    shutil.copy(HERE / "demo.js", OUT / "demo.js")
    for f in ("common.py", "app/policy.py", "app/dedup.py", "app/gecikme.py", "app/location.py", "app/silence.py",
              "app/model_tfidf.joblib", *(f"app/veri/{n}.json" for n in ("provinces", "districts", "neighborhoods", "villages"))):
        (SITE / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, SITE / f)
    (SITE / "api").mkdir(exist_ok=True)
    (SITE / "results").mkdir(exist_ok=True)  # common.py creates this folder, which is impossible on Vercel's read-only disk
    (SITE / "results" / "bos.txt").write_text("", encoding="utf-8")
    shutil.copy(HERE / "api" / "index.py", SITE / "api" / "index.py")
    (SITE / "requirements.txt").write_text("".join(f"{p}=={version(p)}\n" for p in ("flask", "joblib", "numpy", "scikit-learn", "scipy")), encoding="utf-8")

    scripts = '<script src="/data.js"></script>\n<script src="/demo.js"></script>\n<script>\nconst $ ='
    board = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    board = swap(board, [
        ("<body>\n", "<body>\n" + BANNER),
        ("<script>\nconst $ =", scripts),
        ('<span class="pill green">Çevrim dışı</span>', '<span class="pill amber">Web demosu</span>'),
        # every visit starts empty, on the first tab
        ('try { start = localStorage.getItem("sekme") || start; } catch {}', ""),
        # a new message must not undo the statuses and corrections of the earlier ones
        ("  LAST = res.results;\n  LASTRES = res;\n  STATUS = {};", """  const kept = LAST.map((r) => r.text), old = LAST, oldStatus = STATUS;
  LAST = res.results;
  LASTRES = res;
  STATUS = {};
  LAST.forEach((r, i) => {
    if (kept[i] !== r.text) return;
    if (oldStatus[i]) STATUS[i] = oldStatus[i];
    if (old[i].corrected) { r.corrected = old[i].corrected; r.saved_after_s = old[i].saved_after_s; }
  });"""),
        ('${r.labels.includes(l.key) ? "checked" : ""}', '${(r.corrected || r.labels).includes(l.key) ? "checked" : ""}'),
        ('data-save="${i}">Onayla ve kaydet</button>', 'data-save="${i}" ${r.corrected ? "disabled" : ""}>${r.corrected ? "Kaydedildi" : "Onayla ve kaydet"}</button>'),
        ('      <div class="glass card-box">\n        <h2>Gelen mesajlar', QUICK + '      <div class="glass card-box">\n        <h2>Gelen mesajlar'),
        ('<label class="btn" for="file">Dosyadan yükle</label>', ""),
        ('<button class="btn" id="retrain">', '<button class="btn" id="retrain" disabled>'),
        ('<p class="hint" id="retrain-status"></p>', '<p class="hint" id="retrain-status">Model güncelleme yalnızca bilgisayarda çalışan asıl uygulamada var.</p>'),
        ('<p class="hint" id="team-url" style="margin:0 0 12px"></p>', '<p class="hint" id="team-url" style="margin:0 0 12px">'
         'Bir öneriyi onaylayın, sonra <a href="/ekip" target="_blank" style="color:inherit"><b>saha ekibi sayfasını</b></a> açıp o ekibin kodunu girin.</p>'),
    ])
    (OUT / "index.html").write_text(board, encoding="utf-8")
    team = (ROOT / "app" / "static" / "ekip.html").read_text(encoding="utf-8")
    team = swap(team, [
        ("<body>\n", "<body>\n" + BANNER),
        ("<script>\nconst $ =", scripts),
        ("İnternetsiz · yerel ağ", "Web demosu"),
        ("Kodu koordinatör verir. Görevler yalnızca koordinasyon bilgisayarındadır.",
         "Kodlar Ekipler sekmesinde yazar (ör. 1001). Görevler, aynı tarayıcıda onayladıklarınızdır."),
    ])
    (OUT / "ekip.html").write_text(team, encoding="utf-8")
    (SITE / "vercel.json").write_text(json.dumps({
        "framework": None, "cleanUrls": True, "outputDirectory": "public",
        "functions": {"api/index.py": {"maxDuration": 30, "excludeFiles": "public/**"}},
        "rewrites": [{"source": "/api/(.*)", "destination": "/api/index"}],
        "headers": [{"source": "/(.*)", "headers": [
            {"key": "Content-Security-Policy", "value": "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; frame-ancestors 'none'; form-action 'self'"},
            {"key": "X-Content-Type-Options", "value": "nosniff"}, {"key": "Referrer-Policy", "value": "no-referrer"}]}]}, indent=1), encoding="utf-8")
    print("built", SITE)


if __name__ == "__main__":
    main()
