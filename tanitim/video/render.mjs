// Renders index.html frame by frame in headless Edge (CDP) and pipes the frames to ffmpeg.
//   node render.mjs                      -> full 3-minute video, video track only (1920x1080, 24 fps)
//   node render.mjs --stills=144,276     -> PNG stills of those frames, for checking
//   node render.mjs --out=some.mp4       -> other output file
import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { join } from "node:path";

const ROOT = "C:/Users/alprn/OneDrive/Desktop/jev-deprem/tanitim/video";
const SCRATCH = "C:/Users/alprn/AppData/Local/Temp/claude/C--Users-alprn-OneDrive-Desktop/24aeed72-8d76-4074-9e3c-1f689070aefe/scratchpad";
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const FFMPEG = "C:/Users/alprn/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-9.0-full_build/bin/ffmpeg.exe";
const arg = (name) => process.argv.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3);
const FPS = 24, SECONDS = Number(arg("seconds") ?? 180), TOTAL = SECONDS * FPS;
const PAGE = arg("page") ?? "index.html";
const STILLS = arg("stills") ? arg("stills").split(",").map(Number) : null;
const OUT = arg("out") ?? join(SCRATCH, "video_1080.mp4");
const port = 9333 + Math.floor(Math.random() * 500);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${port}`, "--hide-scrollbars", "--mute-audio",
  "--force-color-profile=srgb", "--window-size=1920,1080", `--user-data-dir=${process.env.TEMP}/edge-video-${port}`, "about:blank"],
  { stdio: "ignore" });

let targets;
for (let i = 0; i < 60; i++) {
  try { targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); if (targets.length) break; } catch {}
  await sleep(250);
}
const page = targets.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));
let id = 0;
const pending = new Map();
ws.addEventListener("message", (e) => {
  const m = JSON.parse(e.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
});
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const n = ++id;
  pending.set(n, (m) => (m.error ? reject(new Error(`${method}: ${m.error.message}`)) : resolve(m.result)));
  ws.send(JSON.stringify({ id: n, method, params }));
});

await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: `file:///${ROOT}/${PAGE}` });
for (let i = 0; ; i++) {
  if (i > 150) throw new Error("page did not become ready");
  try {
    const r = await send("Runtime.evaluate", { expression: 'typeof render === "function" && window.READY', awaitPromise: true, returnByValue: true });
    if (r.result.value === true) break;
  } catch {}
  await sleep(200);
}

const frames = STILLS ?? Array.from({ length: TOTAL }, (_, i) => i);
let ff = null;
if (!STILLS) {
  ff = spawn(FFMPEG, ["-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(FPS), "-c:v", "mjpeg", "-i", "-",
    "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-r", String(FPS), "-movflags", "+faststart", OUT],
    { stdio: ["pipe", "inherit", "inherit"] });
}
const t0 = Date.now();
for (const f of frames) {
  await send("Runtime.evaluate", { expression: `render(${f})` });
  const shot = await send("Page.captureScreenshot", STILLS ? { format: "png" } : { format: "jpeg", quality: 93 });
  const buf = Buffer.from(shot.data, "base64");
  if (STILLS) writeFileSync(join(SCRATCH, `still_${String(f).padStart(5, "0")}.png`), buf);
  else if (!ff.stdin.write(buf)) await new Promise((r) => ff.stdin.once("drain", r));
  if (!STILLS && f % (FPS * 15) === 0) console.log(`frame ${f}/${TOTAL}, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}
if (ff) {
  ff.stdin.end();
  await new Promise((r) => ff.on("close", r));
}
ws.close();
edge.kill();
console.log("done", STILLS ? `${STILLS.length} stills` : OUT);
process.exit(0);
