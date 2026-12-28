// Deep-Sky Anomaly & Blink Workbench. Reads the static files the scheduled pipeline publishes under
// data/deepsky/ (zero database reads for visitors); review state is kept in this browser and, for signed-in
// reviewers, in Firestore deep_sky_candidates/{id}.review.
import { CONFIG } from "../config.js";
import { dataUrl, fmtAge } from "./data.js";
import { buildAdes, buildMpc, pmReport, sexa, bestMag } from "./deepsky-report.js";
import { download } from "./reviews.js";
import * as fb from "./firebase.js";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const REVIEW_KEY = "ons-deepsky-reviews-v1";
const PREF_KEY = "ons-deepsky-prefs-v1";

export const REVIEW = [
  { id: "unreviewed", label: "Unreviewed" },
  { id: "followup", label: "High-Priority Follow-Up" },
  { id: "submitted", label: "Submitted to MPC / Backyard Worlds" },
  { id: "known", label: "Known Body" },
  { id: "artifact", label: "Artifact" },
];
const REGIME = { slow: "Slow / Outer-System", fast: "Fast / Near-Earth", stationary: "Stationary Transient" };
const CLASS = {
  UNCATALOGED_CANDIDATE: ["Uncataloged", "strong"], KNOWN_SOLAR_SYSTEM_BODY: ["Known solar-system body", "known"],
  KNOWN_HIGH_PM_STAR: ["Known high-PM star", "known"], KNOWN_VARIABLE: ["Known variable", "known"], ARTIFACT_SUSPECT: ["Artifact suspect", "artifact"],
};
const ARCH = { NEOWISE: "NEOWISE", ZTF: "ZTF", PS1: "Pan-STARRS", LEGACY: "Legacy" };

const st = {
  status: null, registry: [], tiles: [], sel: null, cell: 0, row: 0, playing: null, img: null,
  ov: { cross: true, det: true, vec: true }, local: readJson(REVIEW_KEY), prefs: readJson(PREF_KEY), remote: {},
};

function readJson(k) { try { return JSON.parse(localStorage.getItem(k) || "{}"); } catch { return {}; } }
function writeJson(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } }
function toast(msg, ms = 2600) { const t = $("#toast"); t.textContent = msg; t.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), ms); }

async function getJson(rel, fresh = true) {
  const res = await fetch(dataUrl(rel), { cache: fresh ? "no-cache" : "default" });
  if (!res.ok) throw new Error(`${rel}: HTTP ${res.status}`);
  return res.json();
}

// ---------------------------------------------------------------- review state
function reviewOf(c) {
  const l = st.local[c.id] || st.remote[c.id];
  if (l && l.status) return l.status;
  const r = (c.review || {}).status;
  if (r && r !== "unreviewed") return r;
  if (c.held) return "held";
  if (c.class.startsWith("KNOWN")) return "known";
  if (c.class === "ARTIFACT_SUSPECT") return "artifact";
  return "unreviewed";
}

async function setReview(c, status) {
  st.local[c.id] = { status, at: new Date().toISOString() };
  writeJson(REVIEW_KEY, st.local);
  if (fb.firebaseEnabled() && fb.canReview()) {
    try { await fb.saveDeepSkyReview(c, status, ""); toast("Saved for the team"); } catch (e) { toast(`Saved in this browser (${e.message})`); }
  } else toast("Saved in this browser");
  renderList();
  renderDetail();
}

// ---------------------------------------------------------------- telemetry
function cronNext(expr) {
  const [mi, hr] = String(expr || "").split(/\s+/);
  const now = new Date();
  const minute = Number(mi);
  if (!Number.isFinite(minute)) return null;
  const hours = hr === "*" ? [...Array(24).keys()] : hr?.startsWith("*/") ? [...Array(24).keys()].filter((h) => h % Number(hr.slice(2)) === 0)
    : String(hr).split(",").map(Number);
  for (let add = 0; add < 2; add++) for (const h of hours) {
    const d = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + add, h, minute));
    if (d > now) return d;
  }
  return null;
}

function renderTelemetry() {
  const s = st.status;
  const h = $("#health");
  if (!s) {
    h.dataset.level = "warn"; $("#healthText").textContent = "Waiting for first scan";
    $("#tmArea").textContent = "0 sq°"; return;
  }
  const c = s.cursor || {};
  const area = Number(c.area_sq_deg || 0);
  $("#tmArea").textContent = `${area < 10 ? area.toFixed(2) : area.toFixed(1)} sq°`;
  $("#tmArea").title = `${(area / 41253 * 100).toPrecision(2)} % of the sky`;
  $("#tmFill").style.width = `${Math.max(0.4, Math.min(100, area / 41253 * 100))}%`;
  $("#tmTiles").textContent = `${(c.tiles_done || 0).toLocaleString()}${s.sky_total_tiles ? ` / ${(s.sky_total_tiles / 1e6).toFixed(2)} M` : ""}`;
  if (c.ra_deg != null) {
    const { ra, dec } = sexa(c.ra_deg, c.dec_deg);
    $("#tmBrick").innerHTML = `<span class="mono">${esc(c.current_tile_id)}</span><small class="mono"> ${ra.slice(0, 8)} ${dec.slice(0, 9)}</small>`;
  } else $("#tmBrick").textContent = "—";
  $("#tmEpochs").textContent = (c.epoch_windows_checked || 0).toLocaleString();
  $("#tmArchives").innerHTML = (s.archives || []).map((a) => `<span class="tag">${esc(ARCH[a] || a)}</span>`).join(" ");
  const lastRun = c.last_run_at ? (Date.now() - Date.parse(c.last_run_at)) / 60000 : Infinity;
  if (lastRun > 24 * 60) { h.dataset.level = "down"; $("#healthText").textContent = "Scanner stalled"; }
  else if (lastRun > 8 * 60) { h.dataset.level = "warn"; $("#healthText").textContent = "Scan overdue"; }
  else { h.dataset.level = "ok"; $("#healthText").textContent = `Scanning · last ${fmtAge(lastRun)} ago`; }
  h.title = `Last run ${c.last_run_at || "never"} · cursor ${s.cursor_backend} · ${s.data_mb} MB published`;
}

function tickCountdown() {
  const s = st.status;
  const next = s?.schedule?.next_run ? new Date(s.schedule.next_run) : null;
  const target = next && next > new Date() ? next : cronNext(s?.schedule?.cron || "41 */3 * * *");
  if (!target) return;
  const sec = Math.max(0, Math.round((target - Date.now()) / 1000));
  const hh = Math.floor(sec / 3600), mm = Math.floor((sec % 3600) / 60), ss = sec % 60;
  $("#tmNext").textContent = `${hh ? hh + "h " : ""}${String(mm).padStart(2, "0")}m ${String(ss).padStart(2, "0")}s`;
  $("#tmNext").title = `${target.toISOString().slice(0, 16).replace("T", " ")} UT (GitHub may start scheduled runs a few minutes late)`;
}

// ---------------------------------------------------------------- list
function filtered() {
  const a = $("#fArchive").value, r = $("#fRegime").value, rv = $("#fReview").value, min = Number($("#fScore").value);
  return st.registry.filter((c) => {
    if (a && c.archive !== a) return false;
    if (r && c.regime !== r) return false;
    if (c.score < min) return false;
    const s = reviewOf(c);
    if (rv === "open") return s === "unreviewed" || s === "followup";
    return !rv || s === rv;
  }).sort((x, y) => (x.class === "UNCATALOGED_CANDIDATE") === (y.class === "UNCATALOGED_CANDIDATE") ? y.score - x.score
    : x.class === "UNCATALOGED_CANDIDATE" ? -1 : 1);
}

function motionText(c) {
  const m = c.motion || {};
  if (c.regime === "stationary") return "stationary";
  return `${m.rate} ${String(m.unit || "").replace("arcsec", "″")} PA ${m.pa}°`;
}

function renderList() {
  const items = filtered(), LAB = { held: "Waiting for proof" };
  $("#dsCount").textContent = items.length || "";
  const box = $("#dsList");
  if (!st.registry.length) {
    box.innerHTML = `<div class="empty">No candidates published yet.<br><small>The scanner runs every 3 hours; the first tiles appear after its first run.</small></div>`;
    return;
  }
  if (!items.length) {
    box.innerHTML = `<div class="empty">Nothing matches these filters.<br><small>${st.registry.length} candidate(s) in the registry, mostly known objects.${st.status?.held ? ` ${st.status.held} unproven lead(s) are under “Waiting for proof”.` : ""}</small><br><button class="chip" id="showAll" style="margin-top:8px">Show all statuses</button></div>`;
    $("#showAll").onclick = () => { $("#fReview").value = ""; st.prefs["#fReview"] = ""; writeJson(PREF_KEY, st.prefs); renderList(); const f = filtered()[0]; if (f && !st.sel) select(f.id); };
    return;
  }
  box.innerHTML = items.slice(0, 300).map((c) => {
    const [cl, cls] = CLASS[c.class] || [c.class, ""];
    const col = c.class === "UNCATALOGED_CANDIDATE" ? (c.score >= 70 ? "var(--amber)" : "var(--blue)") : c.class.startsWith("KNOWN") ? "var(--green)" : "var(--red)";
    const rv = reviewOf(c);
    const mag = bestMag(c.epochs[0]);
    return `<button class="cand ${st.sel?.id === c.id ? "sel" : ""}" data-id="${esc(c.id)}">
      <div class="score" style="--v:${c.score};--c:${col}"><span>${Math.round(c.score)}</span></div>
      <div><div class="l1"><span class="tag">${esc(ARCH[c.archive] || c.archive)}</span><span class="tag ${cls}">${esc(cl)}</span>
        <span class="tag">${esc(REGIME[c.regime] || c.regime)}</span>${rv !== "unreviewed" ? `<span class="tag ${rv === "artifact" ? "artifact" : rv === "known" ? "known" : "probable"}">${esc(LAB[rv] || (REVIEW.find((r) => r.id === rv) || {}).label)}</span>` : ""}</div>
        <div class="l2">${esc(motionText(c))} · ${c.epochs.length} epochs · ${esc(mag.mag != null ? `${mag.band} ${mag.mag}` : c.bands.join("+"))}${c.match ? ` · ${esc(c.match.designation)}` : ""}</div>
        <div class="id">${esc(c.id)} · ${esc(c.tile?.id || "")}</div></div></button>`;
  }).join("");
}

// ---------------------------------------------------------------- blink viewer
const cv = () => $("#dsCanvas");

function select(id) {
  const c = st.registry.find((x) => x.id === id);
  if (!c) return;
  st.sel = c; st.cell = 0; stopPlay();
  history.replaceState(null, "", `#${encodeURIComponent(id)}`);
  $$("#dsList .cand").forEach((b) => b.classList.toggle("sel", b.dataset.id === id));
  st.img = null; st.lost = false;
  if (c.strip?.file || c.strip?.url) {
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.onload = () => { if (st.sel === c) { st.img = im; draw(); renderCells(); } };
    im.onerror = () => { if (st.sel !== c) return; st.lost = true; stopPlay(); draw(); $("#dsNote").hidden = false; $("#dsNote").textContent = c.held ? "This spot has no pictures: an older version of the scanner deleted them. They are being drawn again, a few with every scan. Its measurements are below." : "Blink strip could not be loaded."; };
    im.src = c.strip.url || dataUrl(`deepsky/${c.strip.file}`);
  }
  $("#dsScrub").max = Math.max(0, (c.strip?.n || 1) - 1);
  $("#dsScrub").value = 0;
  $("#dsNote").hidden = true;
  renderDetail();
  draw();
  if (c.strip?.n > 1) startPlay();
}

function cellRect(i, row) {
  const s = st.sel.strip;
  return [i * (s.cell + s.gap), row * (s.cell + s.gap), s.cell, s.cell];
}

function draw() {
  const c = st.sel, canvas = cv();
  const W = Math.min(560, $("#dsStage").clientWidth || 480);
  canvas.width = W; canvas.height = W;
  $("#dsStage").style.height = `${W}px`;
  const g = canvas.getContext("2d");
  g.fillStyle = "#05070b"; g.fillRect(0, 0, W, W);
  if (!c) { $("#dsStamp").textContent = "Select a candidate"; return; }
  const s = c.strip;
  if (!s || !st.img) { $("#dsStamp").textContent = s && !st.lost ? "Loading…" : "No pictures"; return; }
  const k = W / s.cell;
  g.imageSmoothingEnabled = false;
  g.drawImage(st.img, ...cellRect(st.cell, st.row), 0, 0, W, W);
  const cell = s.cells[st.cell];
  // WCS crosshair: the same sky position (first detection) in every epoch
  if (st.ov.cross && s.crosshair) {
    const [x, y] = s.crosshair.map((v) => v * k);
    g.strokeStyle = "rgba(138,180,255,.75)"; g.lineWidth = 1;
    g.beginPath(); g.moveTo(x - 22, y); g.lineTo(x - 7, y); g.moveTo(x + 7, y); g.lineTo(x + 22, y);
    g.moveTo(x, y - 22); g.lineTo(x, y - 7); g.moveTo(x, y + 7); g.lineTo(x, y + 22); g.stroke();
  }
  if (st.ov.det && cell?.det) {
    const [x, y] = cell.det.map((v) => v * k);
    g.strokeStyle = "#ffb347"; g.lineWidth = 1.5; g.beginPath(); g.arc(x, y, Math.max(9, 3 * s.scale * k), 0, 2 * Math.PI); g.stroke();
  }
  const dets = s.cells.map((x) => x.det).filter(Boolean);
  if (st.ov.vec && dets.length >= 2 && c.regime !== "stationary") {
    const [x0, y0] = dets[0].map((v) => v * k), [x1, y1] = dets[dets.length - 1].map((v) => v * k);
    g.strokeStyle = "#ff5fa2"; g.fillStyle = "#ff5fa2"; g.lineWidth = 2;
    g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
    const a = Math.atan2(y1 - y0, x1 - x0);
    g.beginPath(); g.moveTo(x1, y1); g.lineTo(x1 - 10 * Math.cos(a - 0.4), y1 - 10 * Math.sin(a - 0.4));
    g.lineTo(x1 - 10 * Math.cos(a + 0.4), y1 - 10 * Math.sin(a + 0.4)); g.closePath(); g.fill();
  }
  // compass + scale
  const arc = s.grid.pixscale / s.scale;            // arcsec per strip pixel
  const bar = 10 / arc * k;                         // 10" bar
  g.fillStyle = "rgba(232,238,248,.85)"; g.font = "11px ui-monospace, monospace";
  g.fillRect(W - 14 - bar, W - 16, bar, 2); g.fillText('10″', W - 14 - bar, W - 22);
  const by = W - 14;                                // compass, bottom-left: north up, east left
  g.fillText("N", 26, by - 24); g.fillText("E", 6, by + 4);
  g.strokeStyle = "rgba(232,238,248,.6)"; g.beginPath(); g.moveTo(30, by); g.lineTo(30, by - 20); g.moveTo(30, by); g.lineTo(14, by); g.stroke();
  const e = c.epochs.find((x) => Math.abs(x.mjd - cell.mjd) < 1e-3) || null;
  $("#dsStamp").textContent = `${st.cell + 1}/${s.n} · ${cell.iso.slice(0, 16).replace("T", " ")} UT · ${cell.band}`;
  const hud = $("#dsHud");
  if (e) {
    hud.hidden = false;
    const mags = Object.entries(e.mags || {}).map(([b, m]) => (b.endsWith("_limit") ? `${b.replace("_limit", "")} >${m}` : `${b} ${m}`)).join("  ");
    hud.textContent = `S/N ${e.snr}\n${mags || "—"}`;
  } else hud.hidden = true;
  $$("#dsCells .cellb").forEach((b, i) => b.classList.toggle("on", i === st.cell));
  $("#dsScrub").value = st.cell;
}

function renderCells() {
  const c = st.sel, box = $("#dsCells");
  if (!c?.strip || !st.img) { box.innerHTML = ""; return; }
  const s = c.strip, src = st.img.src;
  const t = 64, k = t / s.cell;
  const W = st.img.naturalWidth * k, H = st.img.naturalHeight * k;
  box.innerHTML = s.cells.map((cell, i) => `<button class="cellb" data-i="${i}" title="${esc(cell.iso)} ${esc(cell.band)}"
      style="background-image:url('${esc(src)}');background-size:${W}px ${H}px;background-position:-${i * (s.cell + s.gap) * k}px -${st.row * (s.cell + s.gap) * k}px">
      ${cell.det ? "<i></i>" : ""}<span>${esc(cell.iso.slice(0, 10))}</span></button>`).join("");
  draw();
}

function step(d) { if (!st.sel?.strip) return; const n = st.sel.strip.n; st.cell = (st.cell + d + n) % n; draw(); }
function startPlay() {
  stopPlay();
  const fps = Number($("#dsFps").value);
  st.playing = setInterval(() => step(1), 1000 / fps);
  $("#dsPlay").classList.add("on");
}
function stopPlay() { if (st.playing) clearInterval(st.playing); st.playing = null; $("#dsPlay").classList.remove("on"); }

/** Strip pixel -> sky (TAN inverse on the pipeline's common grid). */
function skyAt(px, py) {
  const s = st.sel.strip, g = s.grid;
  const [x0, y0, size] = s.crop;
  const gx = x0 - 0.5 + px / s.scale, gy = y0 + size - 0.5 - py / s.scale;
  const c0 = (g.n - 1) / 2, sc = g.pixscale / 3600 * Math.PI / 180;
  const xi = -(gx - c0) * sc, eta = (gy - c0) * sc;
  const d0 = g.dec0 * Math.PI / 180;
  const den = Math.cos(d0) - eta * Math.sin(d0);
  const ra = g.ra0 + Math.atan2(xi, den) * 180 / Math.PI;
  const dec = Math.atan2(Math.sin(d0) + eta * Math.cos(d0), Math.hypot(xi, den)) * 180 / Math.PI;
  return [((ra % 360) + 360) % 360, dec];
}

// ---------------------------------------------------------------- detail
function bars(br) {
  const max = { signal: 25, points: 20, path_fit: 20, psf_consistency: 15, environment: 10, physics: 10 };
  const lab = { signal: "Signal", points: "Epochs", path_fit: "Path fit", psf_consistency: "PSF & flux", environment: "Clean field", physics: "Physics" };
  return `<div class="bars">${Object.entries(br || {}).map(([k, v]) => `<span class="t">${lab[k] || k}</span><span class="b"><i style="width:${(v / (max[k] || 25)) * 100}%"></i></span><span class="v">${v}</span>`).join("")}</div>`;
}

function links(c) {
  const e = c.epochs[0];
  const ra = e.ra.toFixed(5), dec = e.dec.toFixed(5);
  const L = [
    [`https://www.legacysurvey.org/viewer?ra=${ra}&dec=${dec}&layer=${c.archive === "NEOWISE" ? "unwise-neo7" : "ls-dr10"}&zoom=15&mark=${ra},${dec}`, "Legacy viewer"],
    [`https://simbad.cds.unistra.fr/simbad/sim-coo?Coord=${ra}%20${dec}&Radius=20&Radius.unit=arcsec`, "SIMBAD"],
    [`https://irsa.ipac.caltech.edu/applications/finderchart/?locstr=${ra}+${dec}`, "IRSA Finder Chart"],
  ];
  if (c.archive === "NEOWISE" || c.regime === "slow") L.push([`http://byw.tools/wiseview#ra=${ra}&dec=${dec}&size=176&band=3&speed=164&minbright=-50&maxbright=500&window=1.5&diff=0&linear=1&zoom=9&border=0&gaia=1&invert=1`, "WiseView"]);
  if (c.regime === "fast" || c.regime === "stationary") L.push(["https://minorplanetcenter.net/cgi-bin/checkmp.cgi", "MPC MPChecker"]);
  return L.map(([u, t]) => `<a class="chip" href="${esc(u)}" target="_blank" rel="noopener">${esc(t)} ↗</a>`).join(" ");
}

function renderDetail() {
  const c = st.sel, box = $("#dsDetail");
  if (!c) {
    box.innerHTML = `<div class="card"><h3>Blink workbench</h3><p class="muted">Pick a candidate on the right. Epochs auto-blink on a common WCS grid; the blue crosshair marks the same sky position in every epoch, amber circles the detection, pink shows the measured motion.</p></div>`;
    return;
  }
  const e0 = c.epochs[0], m = c.motion || {};
  const { ra, dec } = sexa(e0.ra, e0.dec);
  const [cl] = CLASS[c.class] || [c.class];
  const rv = reviewOf(c);
  const mpcOk = c.regime !== "slow" || (m.unit || "").endsWith("/h");
  const desig = st.prefs.desigPrefix ? `${st.prefs.desigPrefix}${c.id.slice(-4).toUpperCase()}`.slice(0, 7) : `ONS${c.id.slice(-4).toUpperCase()}`;
  box.innerHTML = `<div class="card detail">
    <div class="card-h"><h2>${esc(c.id)}</h2><span class="grow"></span><span class="tag ${(CLASS[c.class] || [])[1] || ""}">${esc(cl)}</span><span class="tag">${esc(REGIME[c.regime] || c.regime)}</span></div>
    ${c.match ? `<div class="callout">${esc(c.match.catalog)}: <b>${esc(c.match.designation)}</b>${c.match.sep_arcsec != null ? ` at ${c.match.sep_arcsec}″` : ""}${c.match.sbdb?.orbit_class ? ` · ${esc(c.match.sbdb.orbit_class)}${c.match.sbdb.H ? `, H ${esc(c.match.sbdb.H)}` : ""}` : ""}${c.match.catalog_pm ? ` · catalogue μ ${c.match.catalog_pm.join(", ")} ″/yr` : ""}</div>` : ""}
    ${c.held ? `<div class="callout warn"><b>Unproven, do not report.</b> ${esc(c.held)}. It comes back as a lead only if a new scan finds the missing proof.</div>` : ""}
    ${c.flags?.length ? `<div class="callout warn">${c.flags.map(esc).join(" · ")}</div>` : ""}
    <dl class="kv">
      <div><dt>RA (${esc(e0.iso.slice(0, 10))})</dt><dd>${esc(ra)}</dd></div>
      <div><dt>Dec</dt><dd>${esc(dec)}</dd></div>
      <div><dt>Score</dt><dd>${c.score} / 100</dd></div>
      <div><dt>μ_RA*</dt><dd>${m.mu_ra ?? "—"} ${esc(String(m.unit || "").replace("arcsec", "″"))}</dd></div>
      <div><dt>μ_Dec</dt><dd>${m.mu_dec ?? "—"}</dd></div>
      <div><dt>Rate · PA</dt><dd>${m.rate ?? 0} · ${m.pa ?? "—"}°</dd></div>
      <div><dt>Colour</dt><dd>${c.colour ? Object.entries(c.colour).map(([k, v]) => `${esc(k)} ${v}`).join(" ") : "—"}</dd></div>
      <div><dt>Epochs</dt><dd>${c.epochs.length} · ${esc(c.archive)} ${esc(c.obs_code)}</dd></div>
      <div><dt>Ecliptic β</dt><dd>${c.ecliptic_lat}°</dd></div>
    </dl>
    ${bars(c.breakdown)}
    <h3>Exclusion log (catalogues, JPL Horizons / SB-Ident)</h3>
    <ol class="check">${(c.vetting_log || []).map((l) => `<li>${esc(l)}</li>`).join("") || "<li>No checks recorded</li>"}</ol>
    <h3 style="margin-top:12px">Astrometry</h3>
    <table class="t"><tr><th>UTC</th><th>RA</th><th>Dec</th><th>±″</th><th>S/N</th><th>mag</th></tr>
      ${c.epochs.map((e) => { const s = sexa(e.ra, e.dec); const b = bestMag(e); return `<tr><td>${esc(e.iso.slice(0, 19).replace("T", " "))}</td><td>${s.ra}</td><td>${s.dec}</td><td>${e.sigma_arcsec}</td><td>${e.snr}</td><td>${b.mag != null ? `${esc(b.band)} ${b.mag}` : "—"}</td></tr>`; }).join("")}
    </table>
    <div class="row" style="margin-top:10px">${links(c)}</div>
    <h3 style="margin-top:14px">Review status</h3>
    <div class="verdict ds-verdict">${REVIEW.map((r) => `<button data-rv="${r.id}" class="${rv === r.id ? "on" : ""}">${esc(r.label)}</button>`).join("")}</div>
  </div>
  <div class="card"${c.held ? " hidden" : ""}>
    <div class="card-h"><h3>${mpcOk ? "MPC 80-column / ADES report" : "Proper-motion report"}</h3><span class="grow"></span>
      ${mpcOk ? `<div class="seg sm" id="repFmt"><button data-f="mpc" class="${st.prefs.fmt !== "ades" ? "on" : ""}">MPC 80-col</button><button data-f="ades" class="${st.prefs.fmt === "ades" ? "on" : ""}">ADES PSV</button></div>` : ""}</div>
    ${mpcOk ? `<div class="form">
      <label>Temporary designation <input type="text" id="repDesig" maxlength="7" value="${esc(st.prefs.desig?.[c.id] || desig)}"></label>
      <label>Measurer <input type="text" id="repName" maxlength="80" placeholder="Initial. Surname" value="${esc(st.prefs.name || "")}"></label>
      <label>Astrometric catalogue <select id="repCat">${["Gaia2", "Gaia3", "Gaia1", "2MASS", "UCAC4"].map((x) => `<option ${st.prefs.astCat === x ? "selected" : ""}>${x}</option>`).join("")}</select></label>
      <label class="full row" style="flex-direction:row;align-items:center"><input type="checkbox" id="repDisc" ${c.class === "UNCATALOGED_CANDIDATE" ? "checked" : ""}> Mark first line as discovery (*)</label>
    </div>` : `<p class="muted">Slow movers (arcsec per year) are not solar-system objects the MPC catalogues; share them with Backyard Worlds or follow them up as stars. Inspect them in WiseView first.</p>`}
    <pre class="mono" id="repOut"></pre>
    <div class="row"><button class="chip" id="repCopy">Copy</button><button class="chip" id="repDl">Download</button>
      ${mpcOk ? `<a class="chip" href="https://minorplanetcenter.net/submit_psv" target="_blank" rel="noopener">MPC submission ↗</a>` : `<a class="chip" href="https://www.zooniverse.org/projects/marckuchner/backyard-worlds-planet-9/talk" target="_blank" rel="noopener">Backyard Worlds Talk ↗</a>`}</div>
    <p class="muted">${mpcOk ? "Positions are the archive's WCS re-measured on the pipeline's common grid. Check the lines with the MPC's own validation before sending, and make sure the object is not already known (MPChecker)." + (c.obs_code === "C51" ? " WISE observations carry a second line with the spacecraft's geocentric position from JPL Horizons." : "") : ""}</p>
  </div>`;
  $$("#dsDetail [data-rv]").forEach((b) => (b.onclick = () => setReview(c, b.dataset.rv)));
  $$("#repFmt button").forEach((b) => (b.onclick = () => { st.prefs.fmt = b.dataset.f; writeJson(PREF_KEY, st.prefs); $$("#repFmt button").forEach((x) => x.classList.toggle("on", x === b)); updateReport(); }));
  ["#repDesig", "#repName", "#repCat", "#repDisc"].forEach((s) => { const el = $(s); if (el) el.oninput = el.onchange = updateReport; });
  $("#repCopy").onclick = () => navigator.clipboard.writeText($("#repOut").textContent).then(() => toast("Copied"));
  $("#repDl").onclick = () => download(`${c.id}.${mpcOk ? (st.prefs.fmt === "ades" ? "psv" : "txt") : "txt"}`, $("#repOut").textContent, "text/plain");
  updateReport();
}

function updateReport() {
  const c = st.sel;
  if (!c) return;
  const out = $("#repOut");
  if (!$("#repDesig")) { out.textContent = pmReport(c); return; }
  const desig = $("#repDesig").value.trim().toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 7) || "ONS0001";
  st.prefs.name = $("#repName").value.trim();
  st.prefs.astCat = $("#repCat").value;
  st.prefs.desig = { ...(st.prefs.desig || {}), [c.id]: desig };
  writeJson(PREF_KEY, st.prefs);
  out.textContent = st.prefs.fmt === "ades"
    ? buildAdes(c, { desig, submitter: st.prefs.name, measurer: st.prefs.name, astCat: st.prefs.astCat })
    : buildMpc(c, { desig, discovery: $("#repDisc").checked });
}

function renderTiles() {
  const box = $("#dsTiles");
  if (!st.tiles.length) { box.innerHTML = `<div class="empty">No tiles scanned yet.</div>`; return; }
  box.innerHTML = `<table class="t"><tr><th>Tile</th><th>RA, Dec</th><th>Archives</th><th>Cand.</th><th>When</th></tr>${st.tiles.slice(0, 200).map((t) => {
    const arch = Object.entries(t.archives || {}).map(([a, i]) => `${ARCH[a] || a} ${i.frames ?? 0}f/${(i.epochs || []).length}e${i.errors?.length ? "⚠" : ""}`).join(", ");
    return `<tr title="${esc((t.errors || []).join(" | "))}"><td>${esc(t.id)}</td><td>${t.ra?.toFixed(3)}, ${t.dec?.toFixed(3)}</td><td>${esc(arch) || "—"}</td><td>${t.candidates ?? 0}${t.uncataloged ? ` (${t.uncataloged})` : ""}</td><td>${esc((t.scanned_at || "").slice(0, 16).replace("T", " "))}</td></tr>`;
  }).join("")}</table>`;
}

// ---------------------------------------------------------------- wiring
function wire() {
  $("#repoLink").href = `https://github.com/${CONFIG.repo}`;
  $("#docLink").href = `https://github.com/${CONFIG.repo}/blob/main/docs/DEEP_SKY_PIPELINE.md`;
  for (const id of ["#fArchive", "#fRegime", "#fReview"]) $(id).onchange = () => { st.prefs[id] = $(id).value; writeJson(PREF_KEY, st.prefs); renderList(); };
  $("#fScore").oninput = () => { $("#fScoreV").textContent = $("#fScore").value; renderList(); };
  for (const id of ["#fArchive", "#fRegime", "#fReview"]) if (st.prefs[id] != null) $(id).value = st.prefs[id];
  $("#dsList").onclick = (ev) => { const b = ev.target.closest(".cand"); if (b) select(b.dataset.id); };
  $("#dsCells").onclick = (ev) => { const b = ev.target.closest(".cellb"); if (b) { stopPlay(); st.cell = Number(b.dataset.i); draw(); } };
  $("#dsPrev").onclick = () => { stopPlay(); step(-1); };
  $("#dsNext").onclick = () => { stopPlay(); step(1); };
  $("#dsPlay").onclick = () => (st.playing ? stopPlay() : startPlay());
  $("#dsFps").oninput = () => st.playing && startPlay();
  $("#dsScrub").oninput = () => { stopPlay(); st.cell = Number($("#dsScrub").value); draw(); };
  $$("#rowSeg button").forEach((b) => (b.onclick = () => { st.row = Number(b.dataset.row); $$("#rowSeg button").forEach((x) => x.classList.toggle("on", x === b)); renderCells(); }));
  $$("#rowSeg button")[0].classList.add("on");
  $$("[data-ov]").forEach((b) => (b.onclick = () => { st.ov[b.dataset.ov] = !st.ov[b.dataset.ov]; b.setAttribute("aria-pressed", st.ov[b.dataset.ov]); draw(); }));
  $$("#dsTabs button").forEach((b) => (b.onclick = () => {
    $$("#dsTabs button").forEach((x) => x.setAttribute("aria-selected", x === b));
    $$(".side .pane").forEach((p) => (p.hidden = p.id !== `pane-${b.dataset.tab}`));
  }));
  $$("#dsTabs button")[0].setAttribute("aria-selected", "true");
  cv().addEventListener("mousemove", (ev) => {
    if (!st.sel?.strip) return;
    const r = cv().getBoundingClientRect();
    const k = cv().width / st.sel.strip.cell;
    const [ra, dec] = skyAt((ev.clientX - r.left) * (cv().width / r.width) / k, (ev.clientY - r.top) * (cv().height / r.height) / k);
    const s = sexa(ra, dec);
    $("#dsCursor").textContent = `RA ${s.ra}  Dec ${s.dec}`;
  });
  document.addEventListener("keydown", (ev) => {
    if (/INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName)) return;
    if (ev.key === "ArrowRight") { stopPlay(); step(1); }
    else if (ev.key === "ArrowLeft") { stopPlay(); step(-1); }
    else if (ev.key === " ") { ev.preventDefault(); st.playing ? stopPlay() : startPlay(); }
    else if (ev.key === "d" || ev.key === "D") { $$("#rowSeg button")[st.row ? 0 : 1].click(); }
  });
  window.addEventListener("resize", () => draw());
  window.addEventListener("hashchange", () => { const c = st.registry.find((x) => x.id === decodeURIComponent(location.hash.slice(1))); if (c && c !== st.sel) open(c); });
  if (fb.firebaseEnabled()) {
    $("#authBtn").hidden = false;
    fb.initAuth(({ user }) => { $("#authBtn").textContent = user ? "Sign out" : "Sign in"; });
    $("#authBtn").onclick = () => (fb.currentUser() ? fb.signOutUser() : fb.signIn());
  }
}

/** Open one from a link: put the list on a filter that has it. */
function open(c) {
  if (!filtered().includes(c)) { $("#fArchive").value = ""; $("#fRegime").value = ""; $("#fScore").value = 0; $("#fScoreV").textContent = 0; $("#fReview").value = reviewOf(c); renderList(); }
  select(c.id);
  $("#dsList .sel")?.scrollIntoView({ block: "nearest" });
}

async function load() {
  const [status, reg, tiles, held] = await Promise.all([
    getJson("deepsky/status.json").catch(() => null),
    getJson("deepsky/registry.json").catch(() => ({ candidates: [] })),
    getJson("deepsky/tiles.json").catch(() => ({ tiles: [] })),
    getJson("deepsky/held.json").catch(() => ({ held: [] })),
  ]);
  st.status = status; st.registry = [...(reg.candidates || []), ...(held.held || []).filter((h) => !(reg.candidates || []).some((c) => c.id === h.id))]; st.tiles = tiles.tiles || [];
  renderTelemetry(); renderList(); renderTiles();
  const want = decodeURIComponent(location.hash.slice(1));
  const hit = st.registry.find((c) => c.id === want);
  if (hit && st.sel?.id === want) return;                    // a refresh leaves the open one alone
  if (hit) open(hit);
  else if (!st.sel) { const first = filtered()[0]; if (first) select(first.id); else renderDetail(); }
}

wire();
renderDetail();
draw();
load().catch((e) => { $("#healthText").textContent = "Could not load data"; $("#health").dataset.level = "down"; console.error(e); });
setInterval(tickCountdown, 1000);
tickCountdown();
setInterval(() => { if (!document.hidden) load().catch(() => {}); }, (CONFIG.refreshMinutes || 10) * 60000);
