// The demo's stand-in for the coordinator's side of app/server.py: teams and tasks are kept in this browser (rules follow
// app/dispatch.py). Only classification and the silence radar go to the server (api/index.py), which stores nothing.
(() => {
  const D = window.DEMO_DATA, KEY = "demo-durum", realFetch = window.fetch.bind(window);
  const OPEN = ["oneri", "atandi", "yolda", "destek"], PRIORITY = D.info.priority;
  const NAMES = Object.fromEntries(D.info.labels.map((l) => [l.key, l.name]));
  const fresh = () => ({ teams: structuredClone(D.teams), tasks: [] });
  let memory = null;  // used when the browser blocks localStorage
  function load() {
    try { const s = JSON.parse(localStorage.getItem(KEY)); if (s && s.teams && s.tasks) return s; } catch {}
    return memory || fresh();
  }
  function save(s) { memory = s; try { localStorage.setItem(KEY, JSON.stringify(s)); } catch {} }
  const clock = () => new Date().toTimeString().slice(0, 5);
  const nextId = (rows) => Math.max(0, ...rows.map((r) => r.id)) + 1;
  const loadOf = (id, tasks) => tasks.filter((t) => t.ekip === id && OPEN.includes(t.durum)).length;

  // dispatch._distance: an index into the distance labels
  function distance(team, task) {
    if (task.il && team.il && task.il !== team.il) return 5;
    if (!task.il || !team.il) return 4;
    if (!(task.ilce && team.ilce && task.ilce === team.ilce)) return 3;
    if (task.mahalle && team.mahalle) {
      if (task.mahalle === team.mahalle) return 0;
      if (task.postal && task.postal === team.postal) return 1;
    }
    return 2;
  }
  function suggest(s, requests) {
    const have = new Set(s.tasks.map((t) => t.mesaj));
    for (const r of requests) {
      const needs = PRIORITY.filter((k) => r.labels.includes(k) && D.skillFor[k]), p = r.place || {};
      if (!needs.length || have.has(r.text)) continue;
      have.add(r.text);
      s.tasks.push({ id: nextId(s.tasks), mesaj: r.text, ihtiyaclar: needs.map((k) => NAMES[k]), oncelik: PRIORITY.indexOf(needs[0]),
        guven: r.confidence || 0, beceri: D.skillFor[needs[0]], il: p.province || "", ilce: p.district || "", mahalle: p.neighbourhood || "",
        adres: p.address || "", postal: p.postal || "", not: r.note || "", ekip: null, durum: "bekliyor", zaman: { olusturuldu: clock() } });
    }
    const waiting = s.tasks.filter((t) => t.durum === "bekliyor").sort((a, b) => a.oncelik - b.oncelik || b.guven - a.guven || a.id - b.id);
    for (const t of waiting) {
      const free = s.teams.filter((m) => m.beceriler.includes(t.beceri) && loadOf(m.id, s.tasks) < m.kapasite && !(t.reddedilen || []).includes(m.id));
      if (!free.length) { t.neden = "uygun boş ekip yok"; delete t.uzaklik; continue; }
      const best = free.sort((a, b) => distance(a, t) - distance(b, t) || loadOf(a.id, s.tasks) - loadOf(b.id, s.tasks) || a.id - b.id)[0];
      Object.assign(t, { ekip: best.id, durum: "oneri", uzaklik: distance(best, t) });
      delete t.neden;
    }
  }

  function setState(s, id, durum, team) {
    const t = s.tasks.find((x) => x.id === id);
    const allowed = team ? ["yolda", "tamamlandi", "destek"] : ["atandi", "iptal", "bekliyor", "tamamlandi"];
    if (!t || !allowed.includes(durum) || (team && t.ekip !== team.id)) return null;
    if (durum === "bekliyor") {
      if (t.ekip !== null) (t.reddedilen ||= []).push(t.ekip);
      t.ekip = null;
      delete t.uzaklik;
    }
    t.durum = durum;
    t.zaman[durum] = clock();
    return t;
  }

  async function scout(s, places) {
    const key = (t) => [t.il, t.ilce, t.mahalle].join("|");
    const have = new Set(s.tasks.filter((t) => t.tur === "kesif" && t.durum !== "iptal").map(key));
    let n = 0;
    for (const p of places) {
      if (have.has(key(p))) continue;
      have.add(key(p));
      const row = (await placeList(p.il, p.ilce)).find(([name]) => name === p.mahalle) || [];
      s.tasks.push({ id: nextId(s.tasks), tur: "kesif", mesaj: `${[p.mahalle, p.ilce, p.il].filter(Boolean).join(", ")}: yaklaşık ${p.nufus} kişilik yerden mesaj gelmedi` +
        ` (bölgenin mesaj hızına göre yaklaşık ${Math.round(p.beklenen)} mesaj beklenirdi). Durumu yerinde görüp bildirin; yardım gerekiyorsa "Ek ekip lazım" deyin.`,
        ihtiyaclar: ["Keşif (durum tespiti)"], oncelik: PRIORITY.length, guven: 0, beceri: "kesif", il: p.il, ilce: p.ilce, mahalle: p.mahalle,
        adres: "", postal: row[1] || "", ekip: null, durum: "bekliyor", zaman: { olusturuldu: clock() } });
      n += 1;
    }
    return n;
  }

  const provinces = Object.keys(D.districts);
  async function placeList(il, ilce) {
    const n = provinces.indexOf(il);
    return n < 0 ? [] : (await (await realFetch(`/veri/${n}.json`)).json())[ilce] || [];
  }

  async function answer(path, query, b, post) {
    const s = load(), team = b.kod !== undefined ? s.teams.find((m) => m.kod === String(b.kod).trim()) : null;
    switch (path) {
      case "/api/info": return D.info;
      case "/api/correct": return { ok: true };
      case "/api/gelen": return { total: 0, messages: [] };
      case "/api/mahalleler": return (await placeList(query.get("il"), query.get("ilce"))).map(([name]) => name);
      case "/api/ekipler":
        if (!post) return { ekipler: s.teams.map((m) => ({ ...m, acik: loadOf(m.id, s.tasks) })), beceriler: D.skills, iller: D.districts, uzakliklar: D.distances };
        if (!(b.ad || "").trim()) return null;
        {
          const postal = b.mahalle ? ((await placeList(b.il, b.ilce)).find(([name]) => name === b.mahalle) || [])[1] : "";
          let kod;
          do kod = String(1000 + Math.floor(Math.random() * 9000)); while (s.teams.some((m) => m.kod === kod));
          s.teams.push({ id: nextId([...s.teams, ...s.tasks.map((t) => ({ id: t.ekip || 0 }))]), ad: b.ad.trim().slice(0, 60), il: b.il || "", ilce: b.ilce || "", mahalle: b.mahalle || "",
            postal: postal || "", beceriler: b.beceriler || [], kapasite: Math.max(1, Math.trunc(b.kapasite) || 1), kod });
          save(s);
          return { ok: true };
        }
      case "/api/ekipler/sil":
        s.teams = s.teams.filter((m) => m.id !== b.id);
        s.tasks.forEach((t) => { if (t.ekip === b.id && OPEN.includes(t.durum)) Object.assign(t, { ekip: null, durum: "bekliyor" }); });
        save(s);
        return { ok: true };
      case "/api/gorevler": return { gorevler: s.tasks };
      case "/api/gorevler/oner": suggest(s, b.talepler || []); save(s); return { gorevler: s.tasks };
      case "/api/gorevler/kesif": { const eklenen = await scout(s, b.yerler || []); suggest(s, []); save(s); return { eklenen, gorevler: s.tasks }; }
      case "/api/gorevler/durum": { const t = setState(s, b.id, b.durum); save(s); return t; }
      case "/api/ekip/gorevler":
        return team ? { ekip: team, gorevler: s.tasks.filter((t) => t.ekip === team.id && ["atandi", "yolda", "destek"].includes(t.durum)).sort((x, y) => x.oncelik - y.oncelik || x.id - y.id) } : null;
      case "/api/ekip/durum": { const t = team && setState(s, b.id, b.durum, team); if (t) save(s); return t; }
    }
    return null;
  }

  window.fetch = async (url, options = {}) => {
    const u = new URL(url, location.href);
    if (["/api/triage", "/api/sessizlik"].includes(u.pathname)) {
      const r = await realFetch(url, options);
      if (!r.ok) throw new Error(`sunucu ${r.status}`);
      return r;
    }
    if (!u.pathname.startsWith("/api/")) return realFetch(url, options);
    const out = await answer(u.pathname, u.searchParams, options.body ? JSON.parse(options.body) : {}, options.method === "POST");
    return new Response(JSON.stringify(out || { ok: false }), { status: out ? 200 : 404, headers: { "Content-Type": "application/json" } });
  };
  const reset = () => { memory = null; try { localStorage.removeItem(KEY); localStorage.removeItem("sekme"); } catch {} };
  document.getElementById("demo-reset").addEventListener("click", () => { reset(); location.href = location.pathname; });

  // ---- the board only: every visit starts empty, and messages are added one by one
  if (!document.getElementById("quick")) return;
  reset();
  realFetch("/api/hazir").catch(() => {});  // wakes the function before the first message
  addEventListener("DOMContentLoaded", () => {
    const text = $("quick-text"), send = $("quick-send"), out = $("quick-out");
    $("quick").addEventListener("submit", async (e) => {
      e.preventDefault();
      const message = text.value.trim(), before = $("input").value.trim();
      if (!message || send.disabled) return;
      send.disabled = true;
      out.hidden = false;
      out.textContent = "Sınıflandırılıyor…";
      $("input").value = (before ? before + "\n" : "") + message;
      try {
        await run(false);
        const r = LAST[LAST.length - 1], p = r.place || {}, where = [p.neighbourhood, p.district, p.province].filter(Boolean).join(", ");
        const merged = r.group !== LAST.length - 1;
        out.innerHTML = `<p class="msg">${esc(r.text)}</p><div class="chips">${chips(r)}</div>
          <p class="hint">${where ? `Konum: <b>${esc(where)}</b> · ` : "Konum bulunamadı · "}güven %${pct(r.confidence)}${r.note ? ` · ${esc(r.note)}` : ""}<br>
          ${merged ? "Benzer bir mesajla birleştirildi." : r.route === "insan" ? "Model emin değil: <b>Kontrol</b> sekmesine eklendi." : "<b>Sıralama</b> sekmesine eklendi."}</p>`;
        text.value = "";
      } catch {
        $("input").value = before;
        out.textContent = "Sınıflandırılamadı. Bağlantıyı kontrol edip yeniden deneyin.";
      }
      send.disabled = $("run").disabled = false;
      text.focus();
    });
    addEventListener("unhandledrejection", () => { $("run").disabled = false; });
  });
})();
