import { Engine, area, meanEmbedding, dot } from "./engine.js";

const $ = (id) => document.getElementById(id);
const IMG = /\.(jpe?g|png|webp|bmp|gif|avif)$/i;
const PAGE = 40;

// ------------------------------------------------------------ state
const S = { engine: null, refs: [], files: [], faceMap: new Map(), ref: null, matches: [], view: [], shown: 0,
            filter: "All", busy: false, cancel: false, thr: 0.40, gen: 0 };

// ------------------------------------------------------------ persistence (IndexedDB)
const db = new Promise((res) => {
  const r = indexedDB.open("prosopixai", 1);
  r.onupgradeneeded = () => r.result.createObjectStore("faces", { keyPath: "key" });
  r.onsuccess = () => res(r.result);
  r.onerror = () => res(null);
});
async function idb(mode, fn) {
  const d = await db; if (!d) return null;
  return new Promise((res) => { const tx = d.transaction("faces", mode); const out = fn(tx.objectStore("faces")); tx.oncomplete = () => res(out && out.result); tx.onerror = () => res(null); });
}
const getRec = (key) => idb("readonly", (s) => s.get(key));
const putRec = (rec) => idb("readwrite", (s) => s.put(rec));
const keyOf = (f) => `${f.rel}|${f.file.size}|${f.file.lastModified}`;
const toEmbs = (rec) => Array.from({ length: rec.count }, (_, i) => new Float32Array(rec.buf, i * 2048, 512));

// ------------------------------------------------------------ ui helpers
const fmt = (n) => n.toLocaleString("en-US");
const dur = (s) => (s < 90 ? `${Math.round(s)}s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);
function log(msg) { const p = $("paneLog"); p.textContent += `${new Date().toLocaleTimeString()}  ${msg}\n`; p.scrollTop = p.scrollHeight; }
function status(msg, tone = "") { const el = $("status"); el.textContent = msg; el.className = tone; }
function setBusy(b) {
  S.busy = b;
  $("indexBtn").disabled = b || !S.engine; $("findBtn").disabled = b || !S.engine; $("stopBtn").disabled = !b;
  $("exportBtn").disabled = b || !S.view.length;
}
function progress(frac) { $("barFill").style.width = `${Math.max(0, Math.min(1, frac)) * 100}%`; }
function stats() {
  let faces = 0, photos = 0;
  for (const f of S.files) { const r = S.faceMap.get(keyOf(f)); if (r) { photos++; faces += r.count; } }
  $("stPhotos").textContent = photos ? fmt(photos) : "—"; $("stFaces").textContent = photos ? fmt(faces) : "—";
}

// ------------------------------------------------------------ images
async function decode(file, maxSize) {
  const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
  const k = Math.min(1, maxSize / Math.max(bmp.width, bmp.height));
  const w = Math.max(1, Math.round(bmp.width * k)), h = Math.max(1, Math.round(bmp.height * k));
  const c = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h) : Object.assign(document.createElement("canvas"), { width: w, height: h });
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bmp, 0, 0, w, h); bmp.close();
  const d = ctx.getImageData(0, 0, w, h);
  return { data: d.data, width: w, height: h };
}
const maxSize = () => Number($("maxSize").value);

// ------------------------------------------------------------ model
async function boot() {
  try {
    ort.env.wasm.wasmPaths = new URL("vendor/", location.href).href; ort.env.wasm.numThreads = 1;
    S.engine = new Engine(ort);
    const p = await S.engine.load("models/");
    $("gpuDot").className = `dot ${p === "webgpu" ? "good" : "warn"}`;
    $("gpuText").textContent = p === "webgpu" ? "GPU ready (WebGPU)" : "CPU mode · slower";
    log(`Model ready on ${p}`);
  } catch (e) {
    $("gpuDot").className = "dot"; $("gpuText").textContent = "Model failed to load";
    status("Could not start the face model. Try a recent Chrome, Edge or Firefox", "bad"); log(String(e));
  }
  setBusy(false);
}

// ------------------------------------------------------------ inputs
$("refInput").addEventListener("change", (e) => {
  S.refs = Array.from(e.target.files).filter((f) => f.type.startsWith("image/")).slice(0, 5);
  const row = $("refRow"); row.replaceChildren();
  if (!S.refs.length) row.innerHTML = '<div class="refempty sm muted"><span>No photos chosen</span></div>';
  const shown = S.refs.length <= 4 ? S.refs : S.refs.slice(0, 3);
  for (const f of shown) { const d = document.createElement("div"); d.className = "ref"; const i = new Image(); i.alt = ""; i.src = URL.createObjectURL(f); d.append(i); row.append(d); }
  if (S.refs.length > 4) { const d = document.createElement("div"); d.className = "ref more mono"; d.textContent = `+${S.refs.length - 3}`; row.append(d); }
  const n = S.refs.length;
  $("refCaption").textContent = `${n} photo${n === 1 ? "" : "s"} selected` + (n === 1 ? " · more photos improve accuracy" : "");
  document.querySelector("#refRow").closest("section").querySelector(".num").classList.toggle("done", n > 0);
});

$("archiveInput").addEventListener("change", async (e) => {
  S.files = Array.from(e.target.files).filter((f) => IMG.test(f.name)).map((file) => ({ file, rel: file.webkitRelativePath || file.name }));
  const top = S.files[0] ? S.files[0].rel.split("/")[0] : "";
  $("archiveLabel").textContent = S.files.length ? `${top} · ${fmt(S.files.length)} photos` : "No supported photos in that folder";
  document.querySelector("#archiveInput").closest("section").querySelector(".num").classList.toggle("done", S.files.length > 0);
  S.faceMap.clear(); S.matches = []; S.view = []; render();
  let hit = 0;
  for (const f of S.files) { const r = await getRec(keyOf(f)); if (r) { S.faceMap.set(keyOf(f), r); hit++; } }
  stats();
  if (hit) status(`${fmt(hit)} of ${fmt(S.files.length)} photos already indexed on this device`, "");
  else if (S.files.length) status(`${fmt(S.files.length)} photos ready to index`, "");
});

// ------------------------------------------------------------ index
async function buildIndex() {
  if (!S.files.length) { status("Choose a photo archive folder first", "warn"); return null; }
  const todo = S.files.filter((f) => !S.faceMap.has(keyOf(f)));
  if (!todo.length) { status("Index up to date · nothing new to scan", "good"); return { cancelled: false }; }
  S.cancel = false; setBusy(true); const t0 = performance.now(); let done = 0, faces = 0, errors = 0;
  let next = decode(todo[0].file, maxSize()).catch(() => null);
  for (let i = 0; i < todo.length; i++) {
    if (S.cancel) break;
    const item = todo[i], img = await next;
    next = i + 1 < todo.length ? decode(todo[i + 1].file, maxSize()).catch(() => null) : null;
    let rec;
    if (!img) { errors++; rec = { key: keyOf(item), count: 0, buf: new ArrayBuffer(0) }; }
    else {
      const found = await S.engine.analyze(img);
      const buf = new Float32Array(found.length * 512); found.forEach((f, k) => buf.set(f.emb, k * 512));
      rec = { key: keyOf(item), count: found.length, buf: buf.buffer }; faces += found.length;
    }
    S.faceMap.set(rec.key, rec); putRec(rec); done++;
    const rate = done / ((performance.now() - t0) / 1000);
    progress(done / todo.length); status(`Indexing ${fmt(done)} / ${fmt(todo.length)} photos · ${rate.toFixed(1)} photos/s`);
    $("eta").textContent = `${dur((todo.length - done) / rate)} left`;
    if (done % 25 === 0) stats();
  }
  stats(); $("eta").textContent = ""; setBusy(false); progress(0);
  const took = dur((performance.now() - t0) / 1000);
  log(`Indexed ${done} photos, ${faces} faces, ${errors} unreadable in ${took}`);
  if (S.cancel) status(`Stopped after ${fmt(done)} new photos · progress is saved, resume any time`, "warn");
  else status(`Index up to date · ${fmt(done)} new in ${took}` + (errors ? ` · ${errors} unreadable` : ""), "good");
  return { cancelled: S.cancel };
}

// ------------------------------------------------------------ search
async function find() {
  if (!S.refs.length) { status("Choose at least one reference photo first", "warn"); return; }
  if (!S.files.length) { status("Choose a photo archive folder first", "warn"); return; }
  S.cancel = false; setBusy(true); status("Reading reference photos…");
  const vecs = [], problems = [];
  for (const f of S.refs) {
    try {
      const faces = await S.engine.analyze(await decode(f, 1600));
      if (!faces.length) { problems.push(`${f.name}: no face detected`); continue; }
      vecs.push(faces.reduce((a, b) => (area(b) > area(a) ? b : a)).emb);
    } catch (e) { problems.push(`${f.name}: ${e.message || "could not read"}`); }
  }
  problems.forEach((p) => log(p));
  if (!vecs.length) { setBusy(false); status("No face found in the reference photos. Try a clearer, front-facing photo", "bad"); return; }
  S.ref = meanEmbedding(vecs); setBusy(false);
  const res = await buildIndex(); if (!res || res.cancelled) return;
  score();
  status(S.matches.length ? `Found ${fmt(S.view.length)} matching photos · adjust strictness, then export` : "No matches at this strictness · try moving the slider left", S.matches.length ? "good" : "warn");
}

function score() {
  const all = [];
  for (const f of S.files) {
    const r = S.faceMap.get(keyOf(f)); if (!r || !r.count) continue;
    let best = -1; for (const e of toEmbs(r)) best = Math.max(best, dot(e, S.ref));
    all.push({ f, score: best, count: r.count });
  }
  all.sort((a, b) => b.score - a.score); S.all = all; refilter();
}
function refilter() {
  S.matches = (S.all || []).filter((m) => m.score >= S.thr);
  const solo = S.matches.filter((m) => m.count === 1).length;
  $("stMatches").textContent = S.all ? fmt(S.matches.length) : "—";
  $("stMatchesCap").textContent = S.all ? `${fmt(solo)} solo · ${fmt(S.matches.length - solo)} group` : "Matches";
  applyFilter();
}
function applyFilter() {
  S.view = S.matches.filter((m) => S.filter === "All" || (S.filter === "Solo") === (m.count === 1));
  $("exportBtn").textContent = S.view.length ? `Export ${fmt(S.view.length)}` : "Export";
  $("exportBtn").disabled = S.busy || !S.view.length; render();
}

// ------------------------------------------------------------ results grid
async function thumb(file, host, gen) {
  try {
    const b = await createImageBitmap(file, { resizeWidth: 320, resizeQuality: "medium", imageOrientation: "from-image" });
    if (gen !== S.gen) return b.close();
    const c = document.createElement("canvas"); c.width = b.width; c.height = b.height; c.getContext("2d").drawImage(b, 0, 0); b.close(); host.append(c);
  } catch { host.textContent = "No preview"; host.classList.add("sm", "muted"); }
}
function render() {
  const grid = $("grid"); S.gen++; grid.replaceChildren(); S.shown = 0;
  $("empty").hidden = S.view.length > 0;
  if (!S.view.length && S.all) { $("emptyTitle").textContent = "No photos at this strictness"; $("emptyText").textContent = "Move the slider left to include more"; }
  else if (!S.view.length) { $("emptyTitle").textContent = "No matches yet"; $("emptyText").textContent = "Choose a reference photo and an archive folder, build the index, then click Find person"; }
  more();
}
function more() {
  const grid = $("grid"), end = Math.min(S.view.length, S.shown + PAGE);
  for (let i = S.shown; i < end; i++) {
    const m = S.view[i], card = document.createElement("button"); card.className = "cardp"; card.title = m.f.rel;
    card.innerHTML = '<div class="thumb"></div><span class="name"></span><span class="meta"><span class="mono"></span><span class="muted"></span></span>';
    card.querySelector(".name").textContent = m.f.file.name;
    const [sc, kind] = card.querySelectorAll(".meta span"); sc.textContent = m.score.toFixed(2); kind.textContent = m.count === 1 ? "Solo" : "Group";
    card.addEventListener("click", () => window.open(URL.createObjectURL(m.f.file), "_blank"));
    grid.append(card); thumb(m.f.file, card.querySelector(".thumb"), S.gen);
  }
  S.shown = end; $("moreBtn").hidden = S.shown >= S.view.length;
  $("moreBtn").textContent = `Show more (${fmt(S.view.length - S.shown)} remaining)`;
}
$("moreBtn").addEventListener("click", more);

// ------------------------------------------------------------ strictness + filter
function hint(v) { return v < 0.33 ? "Loose · more matches, more false hits" : v <= 0.5 ? "Balanced · recommended" : "Strict · fewer false hits, may miss some"; }
$("thr").addEventListener("input", (e) => {
  S.thr = Number(e.target.value); $("thrVal").textContent = S.thr.toFixed(2); $("thrHint").textContent = hint(S.thr);
  if (S.all) refilter();
});
$("thrHint").textContent = hint(S.thr);
$("filter").addEventListener("click", (e) => {
  if (e.target.tagName !== "BUTTON") return;
  for (const b of $("filter").children) b.classList.toggle("on", b === e.target);
  S.filter = e.target.textContent; if (S.all) applyFilter();
});

// ------------------------------------------------------------ export
const uniq = (used, name) => { let n = name, i = 2; while (used.has(n)) { const d = name.lastIndexOf("."); n = d > 0 ? `${name.slice(0, d)}_${i++}${name.slice(d)}` : `${name}_${i++}`; } used.add(n); return n; };
async function exportAll() {
  const list = S.view.slice(); if (!list.length) return;
  const rows = ["file,score,category,faces,source_path"];
  S.cancel = false; let dir = null;
  if (window.showDirectoryPicker) {
    try { dir = await window.showDirectoryPicker({ mode: "readwrite" }); } catch (e) { if (e.name === "AbortError") return; }
  }
  setBusy(true); const used = { Solo: new Set(), Group: new Set() }; const zip = dir ? null : new JSZip(); let n = 0;
  const sub = dir ? { Solo: await dir.getDirectoryHandle("Solo", { create: true }), Group: await dir.getDirectoryHandle("Group", { create: true }) } : null;
  for (const m of list) {
    if (S.cancel) break;
    const cat = m.count === 1 ? "Solo" : "Group", name = uniq(used[cat], m.f.file.name);
    if (dir) { const h = await sub[cat].getFileHandle(name, { create: true }); const w = await h.createWritable(); await w.write(m.f.file); await w.close(); }
    else zip.file(`${cat}/${name}`, m.f.file);
    rows.push([name, m.score.toFixed(4), cat, m.count, `"${m.f.rel.replace(/"/g, '""')}"`].join(",")); n++;
    progress(n / list.length); status(`Exporting ${fmt(n)} / ${fmt(list.length)}`);
  }
  const csv = rows.join("\n");
  if (dir) { const h = await dir.getFileHandle("search_report.csv", { create: true }); const w = await h.createWritable(); await w.write(csv); await w.close(); }
  else {
    zip.file("search_report.csv", csv); status("Packing zip…");
    const blob = await zip.generateAsync({ type: "blob", compression: "STORE" });
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "ProsopixAI-results.zip" }); a.click();
  }
  setBusy(false); progress(0);
  status(`${S.cancel ? "Stopped" : "Exported"} · ${fmt(n)} photos copied · originals untouched`, S.cancel ? "warn" : "good"); log(`Exported ${n} photos`);
}

// ------------------------------------------------------------ chrome
$("indexBtn").addEventListener("click", () => buildIndex());
$("findBtn").addEventListener("click", find);
$("exportBtn").addEventListener("click", exportAll);
$("stopBtn").addEventListener("click", () => { S.cancel = true; status("Stopping…"); });
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("on", x === t));
  $("paneMatches").hidden = t.dataset.tab !== "matches"; $("paneLog").hidden = t.dataset.tab !== "log";
}));
function theme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light"; $("themeSwitch").checked = dark;
  const m = document.querySelector(".mark"); m.src = dark ? m.dataset.dark : m.dataset.light;
}
theme(matchMedia("(prefers-color-scheme: dark)").matches);
$("themeSwitch").addEventListener("change", (e) => theme(e.target.checked));
setBusy(true); boot();
