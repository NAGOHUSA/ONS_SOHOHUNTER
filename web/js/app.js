import { CONFIG } from "../config.js";
import { dataUrl, fmtAge, fmtTime, health, hhmm, loadDetections, loadIndex, loadReport, loadReviews, loadStatus, loadSweep } from "./data.js";
import { ReviewStore, STATUSES, bookmarks, download, toCsv } from "./reviews.js";
import { Viewer, fitMeasures, trackAt } from "./viewer.js";
import * as fbx from "./firebase.js";
import { comet, tone } from "./items.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const FLAG_HELP = {
  intermittent: "Detected in under 60 % of the frames it could have been",
  accelerating: "Fits a curved (constant-acceleration) path better than a straight one",
  diffuse: "Not point-like: more like a coronal blob than a comet nucleus",
  radial_outflow: "Moving straight out from the Sun, like CME material or a streamer blob",
  slower_than_freefall: "Far slower than anything falling past the Sun at this distance",
  faster_than_escape_speed: "Faster than solar escape speed here: noise, or something close to the spacecraft",
  chance_alignment_likely: "With this much noise, a track this short is expected by chance",
  dense_clutter: "Sits in a region crowded with detections",
  no_signal_between_detections: "No trace of it in the frames between its detections",
  near_sidereal: "Moves almost exactly with the background stars",
  streak_like: "Detections are elongated, like cosmic-ray streaks",
  detector_column: "Several tracks share this camera column: noise",
  reused_spots: "Its pixels light up again at other times, when it should be elsewhere: a fixed spot or coronal structure",
  hugs_mask_edge: "Runs along the edge of the usable image, where noise lines up",
  early_watch: "Early watch: the same faint path keeps coming back from hour to hour, but it is still too weak to report. Check again after the next run",
  stacked_search: "Too faint for single frames. Found by adding the frames along the path a comet of a known group would take, so the positions come from that path, not from measuring each frame",
  degraded_frames: "Relies on frames with missing blocks or a particle storm",
};
const PARTS = [["persistence", 22, "Persistence"], ["fit", 18, "Path fit"], ["forced", 15, "Gap signal"], ["compact", 15, "Point-like"],
  ["snr", 10, "Brightness"], ["chance", 10, "Not chance"], ["physics", 10, "Physics"]];

const S = {
  status: null, index: null, inst: null, runPath: null, report: null, stripBase: "strips/", tier: "review",
  selected: null, tab: "candidates", queueFilter: "all", sweep: null, auth: { user: null, role: "viewer" }, latestSeen: {},
};
const reviews = new ReviewStore();
const viewer = new Viewer($("#stage"));
window.__hunter = { S, viewer, reviews };                       // handy in the console

// ---------------------------------------------------------------- boot
boot();

async function boot() {
  $("#supportLink").href = CONFIG.links.support;
  $("#repoLink").href = `https://github.com/${CONFIG.repo}`;
  $("#sweepActions").href = `https://github.com/${CONFIG.repo}/actions/workflows/sweep.yml`;
  bindUi();
  reviews.onChange(() => { renderList(); renderDetail(); renderQueue(); });
  await refresh(true);
  const want = new URLSearchParams(location.hash.slice(1));
  const insts = Object.keys(S.index?.instruments || {});
  await selectInstrument(insts.includes(want.get("inst")) ? want.get("inst") : pickInstrument(insts), want.get("id"), want.get("run"));
  schedule();
  if (fbx.firebaseEnabled()) {
    $("#authBtn").hidden = false;
    fbx.initAuth((a) => { S.auth = a; renderAuth(); pullTeamReviews(); }).catch((e) => toast(`Sign-in unavailable: ${e.message}`));
  }
  renderArchive();
}

// ---------------------------------------------------------------- report pixel frame
// The viewer and every report work in one 1024x1024 pixel frame per camera. Sungrazer reports
// use each camera's own image: 1024x1024 for LASCO (identical), 2048x1920 for the CCORs (twice
// the scale, and without the 32 blank rows this site adds above the frame). `report_frame` in
// each report says how to convert; old reports without it are LASCO.
const LASCO_FRAME = { size: "1024x1024", scale: 1, dx: 0, dy: 0, width: 1024, height: 1024 };
function reportFrame(inst) {
  const rf = S.report?.report_frame;
  if (rf && (!inst || inst === S.report.instrument)) return rf;
  return { ...LASCO_FRAME, min_positions: inst === "C2" ? 2 : 3 };
}
const toReport = (x, y, rf) => [Math.round((x + rf.dx) * rf.scale), Math.round((y + rf.dy) * rf.scale)];
const frameLabel = (rf) => `${rf.width}x${rf.height}`;
function reportLine(m, rf = reportFrame()) {
  const [x, y] = toReport(m.x, m.y, rf);
  return `${m.t.slice(11, 13)}${m.t.slice(14, 16)} ${x} ${y}`;
}

function pickInstrument(insts) {
  if (!insts.length) return "C3";
  const runs = insts.map((k) => [k, S.index.instruments[k].runs[0]]);
  runs.sort((a, b) => (b[1].strong - a[1].strong) || (b[1].top_score - a[1].top_score));
  return runs[0][0];
}

async function refresh(first) {
  try {
    const [status, index, pub] = await Promise.all([loadStatus().catch(() => null), loadIndex(), loadReviews()]);
    S.status = status; S.index = index;
    reviews.setPublished(pub.reviews);
    for (const [k, v] of Object.entries(index.instruments || {})) {
      const latest = v.runs[0]?.run_id;
      if (!first && S.latestSeen[k] && S.latestSeen[k] !== latest && k === S.inst) toast("A new detection run is available.", "Load", () => selectInstrument(k));
      S.latestSeen[k] = latest;
    }
  } catch (e) {
    S.status = S.status || null;
    if (first) $("#list").innerHTML = `<div class="empty">Could not load the data index.<br><span class="muted">${esc(e.message)}</span></div>`;
  }
  renderHealth(); renderStatus(); renderSweepList();
}

function schedule() {
  let timer = null;
  const start = () => { stop(); timer = setInterval(() => refresh(false), Math.max(CONFIG.refreshMinutes, 2) * 60e3); };
  const stop = () => { if (timer) clearInterval(timer); timer = null; };
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); else { refresh(false); start(); } });   // no polling in background tabs
  start();
}

// ---------------------------------------------------------------- runs
async function selectInstrument(inst, selectId, run) {
  S.inst = inst;
  $$("#instSeg button").forEach((b) => b.setAttribute("aria-selected", b.dataset.inst === inst));
  const entry = S.index?.instruments?.[inst];
  const sel = $("#runSel");
  sel.innerHTML = (entry?.runs || []).map((r, i) => `<option value="${esc(r.path)}">${i ? "" : "Latest · "}${esc(fmtTime(r.end))} · ${r.strong} strong, ${r.possible} possible</option>`).join("");
  if (!entry) {
    S.report = null; viewer.setFrames([], null, () => "");
    $("#list").innerHTML = `<div class="empty">No ${esc(inst)} run has been published yet.<br><span class="muted">${esc(S.status?.instruments?.[inst]?.error || "Run the “Hunt” workflow once to seed it.")}</span></div>`;
    $("#detail").innerHTML = ""; renderStatus();
    return;
  }
  // a link from the all-cameras page names the run; only runs in the index are opened
  await loadRun(entry.runs.some((r) => r.path === run) ? run : entry.latest, "strips/", selectId);
}

async function loadRun(path, stripBase, selectId) {
  try {
    const rep = await loadReport(path);
    S.report = rep; S.runPath = path; S.stripBase = stripBase; S.selected = null;
    // Reports filed after this run, and the same comet in another camera, are only in the all-cameras list.
    const listed = S.listed = await loadDetections().then((d) => new Map(d.detections.map((x) => [x.id, x]))).catch(() => new Map());
    for (const c of rep.candidates) {
      const d = listed.get(c.id);
      if (c.class === "candidate" && d && d.class !== "candidate") { c.class = d.class; c.match = { ...d.match, same_as: d.same_as }; }
    }
    const isLatest = S.index?.instruments?.[rep.instrument]?.latest === path;
    viewer.state.mode = "normal";
    viewer.setFrames(rep.frames, rep, (f) => frameSources(f, isLatest));
    const sel = $("#runSel");
    sel.querySelector("option[data-temp]")?.remove();
    if (![...sel.options].some((o) => o.value === path)) {          // an archive-sweep window, not one of the live runs
      sel.insertAdjacentHTML("afterbegin", `<option data-temp value="${esc(path)}">Archive · ${esc(fmtTime(rep.window.start))} → ${esc(hhmm(rep.window.end))}</option>`);
    }
    sel.value = path;
    viewer.setCandidates(rep.candidates, null);
    drawTicks(); autoStretch(); renderList(); renderDetail(); renderStatus();
    $("#stageNote").hidden = true;
    const start = selectId && rep.candidates.find((c) => c.id === selectId);
    if (start) selectCandidate(start);
    pullTeamReviews();
  } catch (e) {
    $("#list").innerHTML = `<div class="empty">Could not load this run.<br><span class="muted">${esc(e.message)}</span></div>`;
  }
}

/** Where to get a frame, best first: our mirror (pixel-readable), the optional proxy, then NASA directly (display only). */
function frameSources(f, mirrored) {
  const out = [];
  if (f.url && mirrored) out.push({ url: dataUrl(f.url), cors: true });
  if (CONFIG.frameProxy && /^https:/.test(f.src || "")) out.push({ url: `${CONFIG.frameProxy}?u=${encodeURIComponent(f.src)}`, cors: true });
  if (/^https:/.test(f.src || "")) out.push({ url: f.src, cors: false });
  if (f.url && !mirrored) out.push({ url: dataUrl(f.url), cors: true });
  return out;
}

// ---------------------------------------------------------------- candidates
function statusOf(c) { return reviews.get(c.id)?.status || null; }

function visibleCandidates() {
  const all = S.report?.candidates || [];
  if (S.tier === "all") return all;
  if (S.tier === "known") return all.filter((c) => c.class !== "candidate");
  return all.filter((c) => c.class === "candidate" && c.tier !== "weak" && !["artifact", "duplicate"].includes(statusOf(c)));
}

function candLine(c) {
  const m = c.motion;
  if (c.method === "stacked") return `${c.stacked.sigma}σ over ${c.n} frames · ${m.speed_px_h.toFixed(1)} px/h · ${m.r_rsun[0].toFixed(1)}→${m.r_rsun[1].toFixed(1)} R☉ · sunward`;
  return `${c.n} det · ${m.speed_px_h.toFixed(1)} px/h · ${m.r_rsun[0].toFixed(1)}→${m.r_rsun[1].toFixed(1)} R☉ · ${m.sunward ? "sunward" : "outbound"}`;
}

function candCard(c, onClick, stripBase = S.stripBase) {
  const st = statusOf(c);
  const color = c.class !== "candidate" ? "var(--green)" : c.tier === "strong" ? "var(--amber)" : c.tier === "possible" ? "var(--blue)" : "var(--dim)";
  const b = document.createElement("button");
  const d = S.listed?.get(c.id);                               // the dashboard's own entry, so both pages show the same color
  const now = d ? tone(comet(d, st, Date.now())) : c.class !== "candidate" ? "tone known" : "";
  b.className = `cand ${now}${S.selected?.id === c.id ? " sel" : ""}`;
  b.innerHTML = `<div class="score" style="--v:${c.score};--c:${color}"><span>${Math.round(c.score)}</span></div>
    <div><div class="l1">${c.class !== "candidate" ? `<span class="badge rep">✓ ${esc(c.class)}</span>` : `<span class="tag ${esc(c.tier)}">${esc(c.tier)}</span>`}
      ${c.group ? `<span class="tag">${esc(c.group.name)}-like</span>` : ""}${st ? `<span class="tag ${esc(st)}">${esc(st)}</span>` : ""}
      <span class="id">${esc(c.instrument)} ${esc(hhmm(c.first))}–${esc(hhmm(c.last))} UT</span></div>
      <div class="l2">${esc(candLine(c))}</div>
      ${c.strip ? `<div class="thumb" style="background-image:url('${esc(dataUrl(stripBase + c.strip.file))}');background-position:right center"></div>` : ""}</div>`;
  b.addEventListener("click", () => onClick(c));
  return b;
}

function renderList() {
  const list = $("#list");
  if (!S.report) return;
  const cands = visibleCandidates();
  const reviewable = (S.report.candidates || []).filter((c) => c.class === "candidate" && c.tier !== "weak" && !statusOf(c)).length;
  $("#countBadge").textContent = reviewable || "";
  $$("#tierSeg button").forEach((b) => b.classList.toggle("on", b.dataset.tier === S.tier));
  list.replaceChildren();
  if (!cands.length) {
    const msg = S.tier === "review"
      ? `Nothing needs review in this ${esc(S.report.instrument)} window. That is the normal state: most windows contain no new comet.`
      : "No candidates in this view.";
    list.innerHTML = `<div class="empty">${msg}<br><span class="muted">${S.report.summary.candidates} tracks kept in total · ${S.report.noise.tracks_linked} linked · ${S.report.window.frames} frames</span></div>`;
    return;
  }
  cands.forEach((c) => list.append(candCard(c, selectCandidate)));
}

function selectCandidate(c) {
  S.selected = c;
  viewer.setCandidates(S.report.candidates, c);
  const fr = viewer.frames;
  const a = Math.max(0, fr.findIndex((f) => f.t >= c.first) - 2);
  let b = fr.length - 1; while (b > 0 && fr[b].t > c.last) b--;
  viewer.state.range = [a, Math.min(fr.length - 1, b + 2)];
  const i0 = Math.max(0, fr.findIndex((f) => f.t >= c.first));
  viewer.state.i = i0;
  const p = trackAt(c, S.report, fr[i0]?.ms) || [c.positions[0].x, c.positions[0].y];
  viewer.focus(p[0], p[1], 4);
  viewer.render();
  history.replaceState(null, "", `#inst=${c.instrument}&id=${encodeURIComponent(c.id)}`);
  renderList(); renderDetail(); drawTicks();
  if (window.matchMedia("(max-width: 980px)").matches) $("#stage").scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderDetail() {
  const box = $("#detail"), c = S.selected;
  if (!c) { box.innerHTML = ""; return; }
  const m = c.motion, e = c.evidence, st = reviews.get(c.id);
  const kv = [["Score", `${c.score.toFixed(1)} / 100`], ["Detections", `${c.n} of ${c.opportunities} frames`], ["Span", `${c.span_min.toFixed(0)} min`],
    ["Speed", `${m.speed_px_h.toFixed(1)} px/h`], ["On sky", `${m.speed_km_s_sky.toFixed(0)} km/s`], ["Distance", `${m.r_rsun[0].toFixed(1)} → ${m.r_rsun[1].toFixed(1)} R☉`],
    ["Path fit", `${c.fit.rms_px.toFixed(2)} px · ${c.fit.model}`], ["Gap signal", e.forced_frames ? `${e.forced_z.toFixed(1)}σ in ${e.forced_frames}` : "no gaps"],
    ["Chance tracks", e.expected_chance < 0.001 ? "< 0.001" : e.expected_chance.toPrecision(2)]];
  const stacked = c.method === "stacked";
  if (stacked) kv.splice(0, kv.length, ["Stacked signal", `${c.stacked.sigma}σ in ${c.n} frames`], ["Best fluke", `${c.stacked.control}σ (motion reversed)`],
    ["Frames with signal", `${Math.round(c.stacked.frames_with_signal * 100)} %`], ["Speed", `${m.speed_px_h.toFixed(1)} px/h`], ["Span", `${c.span_min.toFixed(0)} min`],
    ["Distance", `${m.r_rsun[0].toFixed(1)} → ${m.r_rsun[1].toFixed(1)} R☉`]);
  let call = "";
  if (c.match) {
    const ref = /^https:\/\//.test(c.match.ref || "") ? `<a href="${esc(c.match.ref)}" target="_blank" rel="noopener">open ${c.match.kind === "report" ? "report" : "source"}</a>` : "";
    call = `<div class="callout">${c.match.kind === "report" ? "Already reported to the Sungrazer Project" : `Matches a known object`}: <b>${esc(c.match.name)}</b>
      ${c.match.sep_px != null ? `(${c.match.sep_px} px from its position) ` : ""}${ref}${c.match.same_as ? `<br>Reported from ${esc(c.match.same_as.instrument)}; this is the same comet in ${esc(c.instrument)}.` : ""}</div>`;
  } else if (c.group) {
    call = `<div class="callout warn">Position and motion are consistent with the <b>${esc(c.group.name)}</b> group corridor for this date
      (match ${c.group.match}, like ${esc(c.group.like)}). A consistency check, not an identification.</div>`;
  } else if (c.tier !== "weak") {
    call = `<div class="callout warn">No match in the known-object checks that ran (${esc(Object.keys(S.report.known_checks).join(", ") || "none")}). Work through the follow-up checklist before reporting.</div>`;
  }
  const failed = Object.entries(S.report.known_checks || {}).filter(([, v]) => !String(v).startsWith("ok"));
  if (failed.length) call += `<div class="callout warn">Some cross-checks did not run: ${esc(failed.map(([k]) => k).join(", "))}. “Unmatched” is weaker than usual.</div>`;
  box.innerHTML = `<div class="card detail">
    <div class="card-h"><h2>${esc(c.id)}</h2><span class="grow"></span><button class="chip" id="dClose" title="Close (Esc)">Close</button></div>
    ${call}
    <dl class="kv">${kv.map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>
    ${stacked ? "" : `<div class="bars">${PARTS.map(([k, max, label]) => `<span class="t">${label}</span><span class="b"><i style="width:${Math.min(100, (c.breakdown[k] || 0) / max * 100)}%"></i></span><span class="v">${(c.breakdown[k] || 0).toFixed(0)}/${max}</span>`).join("")}</div>`}
    ${c.flags.length ? `<div class="row">${c.flags.map((f) => `<span class="tag flag" title="${esc(FLAG_HELP[f] || "")}">${esc(f.replace(/_/g, " "))}</span>`).join("")}</div>
      <p class="muted">${esc(c.flags.map((f) => FLAG_HELP[f]).filter(Boolean).join(". "))}.</p>` : ""}
    ${c.strip ? `<div class="strip"><div><div class="tile" id="tile"></div><div class="cap" id="tileCap"></div></div>
      <div><div class="tile" id="coadd"></div><div class="cap">all frames co-added</div></div></div>
      <p class="muted">Cut-outs follow the fitted path. A real object stays in the ring while stars slide past, and survives in the co-add.</p>` : ""}
    <pre class="mono" id="sgLines">${esc(c.sungrazer_lines.join("\n"))}</pre>
    <div class="row" style="margin-top:8px">
      <button class="chip" id="dCopy">Copy positions</button>
      <button class="chip" id="dReport" title="Opens the official form with every field filled in">Report to Sungrazer…</button>
      <button class="chip" id="dBookmark">Bookmark</button>
      <button class="chip" id="dPlay">Rock this track</button>
    </div>
    <div class="verdict">${STATUSES.map((s) => `<button data-s="${s.id}" class="${st?.status === s.id ? "on" : ""}" title="${esc(s.hint)}">${s.label}<kbd>${s.key}</kbd></button>`).join("")}</div>
    <div class="row" style="margin-top:8px"><input type="text" id="dNote" maxlength="280" placeholder="Note (optional)" value="${esc(st?.note || "")}" style="flex:1;min-width:0">
      ${st ? `<button class="chip" id="dClear">Clear verdict</button>` : ""}</div>
    ${sentToSungrazer(c.id) ? `<p class="muted">Report form opened for this candidate on ${esc(fmtTime(sentToSungrazer(c.id)))}.</p>` : ""}
    <p class="muted">${st ? `Marked ${esc(st.status)}${st.by ? ` by ${esc(st.by)}` : ""} (${esc(reviews.origin(c.id))}).` : fbx.canReview() ? "Your verdict is saved for the whole team." : "Verdicts are saved in this browser. Sign in as a reviewer to share them."}</p>
  </div>`;
  $("#dClose").onclick = () => { S.selected = null; viewer.setCandidates(S.report.candidates, null); viewer.state.range = null; viewer.resetView(); renderList(); renderDetail(); drawTicks(); };
  $("#dCopy").onclick = () => copy(`${c.instrument} ${c.first.slice(0, 10)} (${frameLabel(reportFrame(c.instrument))}, upper left)\n${c.sungrazer_lines.join("\n")}`, "Positions copied");
  $("#dBookmark").onclick = () => { bookmarks.add({ id: c.id, kind: "candidate", run: S.runPath, instrument: c.instrument, first: c.first, score: c.score }); toast("Bookmarked in this browser"); renderQueue(); };
  $("#dPlay").onclick = () => viewer.toggle("rock");
  $("#dReport").onclick = () => openReport({
    id: c.id, instrument: c.instrument, positions: c.positions, group: c.group, match: c.match, cls: c.class, stacked: c.method === "stacked",
  });
  $$(".verdict button", box).forEach((b) => (b.onclick = () => setVerdict(c, b.dataset.s)));
  if ($("#dClear")) $("#dClear").onclick = () => setVerdict(c, null);
  if (c.strip) animateStrip(c);
}

let stripTimer = null;
function animateStrip(c) {
  clearInterval(stripTimer);
  const tile = $("#tile"), co = $("#coadd"), cap = $("#tileCap");
  if (!tile) return;
  const url = `url('${dataUrl(S.stripBase + c.strip.file)}')`, n = c.strip.n - 1, k = 144 / c.strip.tile;
  for (const el of [tile, co]) { el.style.backgroundImage = url; el.style.backgroundSize = `${c.strip.n * 144}px 144px`; }
  co.style.backgroundPosition = `${-n * 144}px 0`;
  let i = 0;
  const show = () => {
    tile.style.backgroundPosition = `${-i * 144}px 0`;
    const f = S.report.frames[c.strip.frames[i]];
    cap.textContent = `${f ? hhmm(f.t) : ""} UT · ${c.strip.detected[i] ? "detected" : "predicted"}`;
    i = (i + 1) % n;
  };
  show(); stripTimer = setInterval(() => { if ($("#tile") === tile) show(); else clearInterval(stripTimer); }, 420);
  void k;
}

async function setVerdict(c, status) {
  const note = $("#dNote")?.value || "";
  const snapshot = { instrument: c.instrument, score: c.score, tier: c.tier, first: c.first, speed_px_h: c.motion?.speed_px_h, run: S.runPath, lines: c.sungrazer_lines };
  if (fbx.firebaseEnabled() && fbx.canReview() && status) {
    try {
      await fbx.saveReview(c, status, note);
      reviews.setRemote({ [c.id]: { status, note, by: fbx.currentUser()?.displayName, at: new Date().toISOString() } });
      reviews.setLocal(c.id, null);
      toast(`Saved for the team: ${status}`);
      return;
    } catch (e) { toast(`Could not save to the team queue (${e.message}). Kept in this browser.`); }
  }
  reviews.setLocal(c.id, status, note, snapshot);
  toast(status ? `Marked ${status}` : "Verdict cleared");
}

async function pullTeamReviews() {
  if (!fbx.firebaseEnabled() || !S.auth.user || !S.report) return;
  const ids = S.report.candidates.filter((c) => c.tier !== "weak" || c.class !== "candidate").map((c) => c.id).slice(0, 60);
  if (!ids.length) return;
  try { reviews.setRemote(await fbx.fetchReviews(ids)); } catch { /* signed in but not permitted: published reviews still apply */ }
}

// ---------------------------------------------------------------- queue
function renderQueue() {
  const rows = reviews.all();
  $("#queueBadge").textContent = rows.length || "";
  if (S.tab !== "queue") return;
  $$("#queueSeg button").forEach((b) => b.classList.toggle("on", b.dataset.q === S.queueFilter));
  const list = $("#queueList");
  const shown = rows.filter((r) => S.queueFilter === "all" || r.status === S.queueFilter);
  const bms = bookmarks.list();
  list.replaceChildren();
  if (!shown.length && !bms.length) { list.innerHTML = `<div class="empty">No verdicts yet. Open a candidate and mark it Confirmed, Probable, Artifact or Duplicate (keys 1–4).</div>`; return; }
  for (const r of shown) {
    const el = document.createElement("button");
    el.className = "cand"; el.style.gridTemplateColumns = "1fr";
    el.innerHTML = `<div><div class="l1"><span class="tag ${esc(r.status)}">${esc(r.status)}</span><span class="id">${esc(r.id)}</span></div>
      <div class="l2">${esc(r.note || "no note")} · ${esc(r.origin)}${r.at ? ` · ${esc(fmtTime(r.at.slice(0, 16) + ":00Z"))}` : ""}</div></div>`;
    el.onclick = () => openById(r.id, r.snapshot?.run);
    list.append(el);
  }
  if (bms.length) {
    const h = document.createElement("h3"); h.textContent = "Bookmarks"; h.style.marginTop = "8px"; list.append(h);
    for (const b of bms) {
      const el = document.createElement("div"); el.className = "card row";
      el.innerHTML = `<span class="mono" style="flex:1;word-break:break-all">${esc(b.id)}</span><button class="chip" data-a="open">Open</button><button class="chip" data-a="rm">Remove</button>`;
      $('[data-a="open"]', el).onclick = () => openById(b.id, b.run);
      $('[data-a="rm"]', el).onclick = () => { bookmarks.remove(b.id); renderQueue(); };
      list.append(el);
    }
  }
}

async function openById(id, run) {
  const inst = id.split("-")[0];
  let c = S.report?.candidates.find((x) => x.id === id);
  if (!c && run && run !== S.runPath) {
    await loadRun(run, run.startsWith("sweeps/") ? run.replace(/reports\/[^/]+$/, "strips/") : "strips/");
    c = S.report?.candidates.find((x) => x.id === id);
  } else if (!c && S.index?.instruments?.[inst] && inst !== S.inst) {
    await selectInstrument(inst); c = S.report?.candidates.find((x) => x.id === id);
  }
  if (c) { setTab("candidates"); S.tier = "all"; selectCandidate(c); } else toast("That candidate is not in a run that is still published.");
}

// ---------------------------------------------------------------- archive
function renderArchive() {
  const f = $("#sweepForm");
  const day = new Date(Date.now() - 3 * 864e5).toISOString().slice(0, 10);
  f.start.value = `${day}T00:00`; f.end.value = `${day}T12:00`;
  const update = () => {
    const v = sweepValues();
    $("#sweepCmd").hidden = !v;
    if (v) $("#sweepCmd").textContent = `# locally, or as inputs to the “Archive sweep” workflow\npython -m hunter sweep --instrument ${v.instrument} --start ${v.start} --end ${v.end}`;
    $("#sweepQueue").textContent = fbx.firebaseEnabled() ? "Queue sweep" : "Show command";
  };
  f.addEventListener("input", update); update();
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const v = sweepValues();
    if (!v) return msg("End must be after start, and a sweep may cover at most 7 days.");
    if (!fbx.firebaseEnabled()) return msg("Copy the command above, or use “Run on GitHub…” and paste the same values into the workflow form.");
    if (!fbx.canReview()) return msg(S.auth.user ? "Your account is not a reviewer yet. Ask the site owner to add you, or use “Run on GitHub…”." : "Sign in first (top right), or use “Run on GitHub…”.");
    try { const id = await fbx.requestSweep(v); msg(`Queued as ${id}. The sweep workflow picks up queued requests hourly; results appear in the list below.`); }
    catch (err) { msg(`Could not queue: ${err.message}`); }
  });
  function msg(t) { $("#sweepMsg").textContent = t; }
}

function sweepValues() {
  const f = $("#sweepForm"); if (!f.start.value || !f.end.value) return null;
  const start = `${f.start.value}:00Z`, end = `${f.end.value}:00Z`, span = Date.parse(end) - Date.parse(start);
  if (!(span > 0) || span > 7 * 864e5) return null;
  return { instrument: f.instrument.value, start, end, note: f.note.value };
}

function renderSweepList() {
  const box = $("#sweepList"); if (!box) return;
  const sweeps = S.index?.sweeps || [];
  box.replaceChildren();
  if (!sweeps.length) { box.innerHTML = `<div class="empty">No archive sweeps published yet.</div>`; return; }
  for (const s of sweeps) {
    const el = document.createElement("button");
    el.className = `cand${S.sweep?.id === s.id ? " sel" : ""}`; el.style.gridTemplateColumns = "1fr";
    el.innerHTML = `<div><div class="l1"><span class="tag ${s.anomalies ? "strong" : ""}">${s.anomalies} unexplained</span><span class="id">${esc(s.instrument)} ${esc(fmtTime(s.start))} → ${esc(fmtTime(s.end))}</span></div>
      <div class="l2">${esc(s.id)} · ${esc(s.status)}</div></div>`;
    el.onclick = () => openSweep(s);
    box.append(el);
  }
}

async function openSweep(s) {
  const box = $("#sweepDetail");
  try {
    const sum = await loadSweep(s.path);
    S.sweep = sum; renderSweepList();
    const dir = s.path.replace(/summary\.json$/, "");
    box.innerHTML = `<div class="card"><div class="card-h"><h3>Unexplained candidates, ranked</h3></div><div id="swA" class="list" style="margin-top:8px"></div>
      ${sum.known.length ? `<h3 style="margin-top:12px">Explained (known or reported)</h3><div id="swK" class="list" style="margin-top:8px"></div>` : ""}
      <h3 style="margin-top:12px">Windows</h3>
      <table class="t"><tr><th>Window (UT)</th><th>Frames</th><th>Strong</th><th>Possible</th><th>Gaps</th></tr>
      ${sum.windows.map((w) => `<tr><td>${esc(fmtTime(w.start))}</td><td>${w.frames}</td><td>${w.strong ?? "—"}</td><td>${w.possible ?? "—"}</td><td>${w.skipped ? esc(w.skipped) : (w.gaps || []).length}</td></tr>`).join("")}</table>
      ${sum.errors.length ? `<p class="muted">Problems: ${esc(sum.errors.slice(0, 4).join(" · "))}</p>` : ""}
      <h3 style="margin-top:12px">Before you call it new</h3><ol class="check">${(sum.checklist || []).map((t) => `<li>${esc(t)}</li>`).join("")}</ol></div>`;
    const open = async (c) => { await loadRun(dir + c.report, `${dir}strips/`, c.id); setTab("candidates"); S.tier = "all"; renderList();
      note("Archive frames are loaded straight from NASA: blink and difference work, pixel read-out needs the optional frame proxy."); };
    const a = $("#swA"); if (!sum.anomalies.length) a.innerHTML = `<div class="empty">Nothing unexplained above the “possible” threshold in this window (${sum.weak || 0} weak tracks discarded).</div>`;
    sum.anomalies.forEach((c) => a.append(candCard(c, open, `${dir}strips/`)));
    if ($("#swK")) sum.known.forEach((c) => $("#swK").append(candCard(c, open, `${dir}strips/`)));
  } catch (e) { box.innerHTML = `<div class="empty">Could not load sweep: ${esc(e.message)}</div>`; }
}

// ---------------------------------------------------------------- status
function renderHealth() {
  const h = health(S.status);
  $("#health").dataset.level = h.level; $("#healthText").textContent = h.text; $("#health").title = h.detail;
}

function renderStatus() {
  if (S.tab !== "status") return;
  const h = health(S.status), st = S.status, rep = S.report;
  const rows = Object.entries(st?.instruments || {}).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v.ok ? "ok" : esc(v.error || "failed")}</td><td>${esc(fmtTime(v.last_frame))}</td>
    <td>${v.frames ?? "—"}</td><td>${v.gaps ?? "—"}</td><td>${v.strong ?? "—"} / ${v.possible ?? "—"}</td></tr>`).join("");
  const cal = rep?.calibration, nz = rep?.noise;
  $("#statusBody").innerHTML = `<div class="card"><div class="card-h"><h3>Pipeline</h3><span class="grow"></span><span class="tag ${h.level === "ok" ? "confirmed" : h.level === "warn" ? "strong" : "artifact"}">${esc(h.text)}</span></div>
      <p class="muted">${esc(h.detail)}</p>
      <table class="t"><tr><th>Cam</th><th>State</th><th>Newest frame</th><th>Frames</th><th>Gaps</th><th>Strong / possible</th></tr>${rows || `<tr><td colspan="6">No status published.</td></tr>`}</table>
      <p class="muted">Last run ${st ? esc(fmtTime(st.generated_at)) : "—"} · published data ${st?.data_mb ?? "—"} MB ·
        <a href="https://github.com/${esc(CONFIG.repo)}/actions" target="_blank" rel="noopener">workflow runs</a></p></div>
    ${rep ? `<div class="card"><h3>This ${esc(rep.instrument)} window</h3>
      <table class="t">
        <tr><th>Window</th><td>${esc(fmtTime(rep.window.start))} → ${esc(fmtTime(rep.window.end))} · ${rep.window.frames} frames · median cadence ${rep.window.median_min} min</td></tr>
        <tr><th>Gaps</th><td>${rep.window.gaps.length ? rep.window.gaps.map((g) => `${esc(hhmm(g.after))} +${g.minutes} min`).join(", ") : "none"}</td></tr>
        <tr><th>Sun centre</th><td>(${cal.sun_center.join(", ")}) from ${esc(cal.sun_center_source)} · 1 R☉ = ${cal.rsun_px} px · ${esc(cal.sun_ephemeris)}</td></tr>
        <tr><th>Star drift</th><td>${cal.star_drift_px_h.measured ? `measured (${cal.star_drift_px_h.measured.join(", ")}) px/h from ${cal.star_drift_px_h.pairs} pairs` : "not measurable"} · expected (${cal.star_drift_px_h.expected.join(", ")}) · roll ${cal.roll_deg ?? "—"}°</td></tr>
        <tr><th>Detections</th><td>${nz.detections_per_frame} per frame · ${(nz.sidereal_fraction * 100).toFixed(0)} % stars · ${nz.pool_per_frame} left for linking · ${(nz.clutter_masked_fraction * 100).toFixed(1)} % of field masked as clutter</td></tr>
        <tr><th>Linking</th><td>${nz.seed_pairs.toLocaleString()} seed pairs → ${nz.tracks_linked} tracks → ${rep.summary.candidates} kept</td></tr>
        <tr><th>Cross-checks</th><td>${Object.entries(rep.known_checks).map(([k, v]) => `${esc(k)}: ${esc(v)}`).join("<br>") || "none"}</td></tr>
      </table></div>` : ""}
    <div class="card"><h3>What the score means</h3>
      <p class="muted">Each track gets up to 100 points for independent evidence of a real, compact, smoothly moving object: how many frames it is in, how well it follows a
      straight or gently curved path, whether there is faint signal in the frames where it was not detected, how point-like it is, how bright, how unlikely a chance
      line-up of noise is, and whether its speed is physically possible near the Sun. Stars are removed by their shared drift. ≥ 70 is “strong”, 50–70 “possible”.
      It ranks leads for a person to check. It is not a probability, and it will miss comets fainter than about 5σ per frame.</p></div>`;
}

// ---------------------------------------------------------------- viewer ui
function bindUi() {
  $$("#instSeg button").forEach((b) => (b.onclick = () => selectInstrument(b.dataset.inst)));
  $("#runSel").onchange = (e) => { if (!e.target.selectedOptions[0]?.dataset.temp) loadRun(e.target.value, "strips/"); };
  $$("#tierSeg button").forEach((b) => (b.onclick = () => { S.tier = b.dataset.tier; renderList(); }));
  $$("#tabs button").forEach((b) => (b.onclick = () => setTab(b.dataset.tab)));
  $$("#queueSeg button").forEach((b) => (b.onclick = () => { S.queueFilter = b.dataset.q; renderQueue(); }));
  $("#exportCsv").onclick = () => download("comet-hunter-queue.csv", toCsv(reviews.all()), "text/csv");
  $("#exportJson").onclick = () => download("comet-hunter-queue.json", JSON.stringify({ reviews: reviews.all(), bookmarks: bookmarks.list() }, null, 1));
  $("#health").onclick = () => setTab("status");
  $("#authBtn").onclick = () => (S.auth.user ? fbx.signOutUser() : fbx.signIn().catch((e) => toast(`Sign-in failed: ${e.message}`)));
  setTab("candidates");

  $$("#modeSeg button").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
  $("#lag").onchange = (e) => viewer.set({ lag: Number(e.target.value) });
  $("#prev").onclick = () => { viewer.stop(); viewer.step(-1); };
  $("#next").onclick = () => { viewer.stop(); viewer.step(1); };
  $("#playLoop").onclick = () => viewer.toggle("loop");
  $("#playRock").onclick = () => viewer.toggle("rock");
  $("#playBlink").onclick = () => viewer.toggle("blink");
  $("#scrub").oninput = (e) => { viewer.stop(); viewer.go(Number(e.target.value)); };
  const stretch = () => { let b = $("#black").value / 100, w = $("#white").value / 100; if (w <= b + 0.01) w = b + 0.01; viewer.setStretch(b, w); };
  $("#black").oninput = stretch; $("#white").oninput = stretch;
  $("#autoStretch").onclick = autoStretch;
  $("#fps").oninput = (e) => { viewer.state.fps = Number(e.target.value); if (viewer.state.play !== "off") viewer.play(viewer.state.play); };
  $("#invert").onclick = (e) => { const on = e.currentTarget.getAttribute("aria-pressed") !== "true"; e.currentTarget.setAttribute("aria-pressed", on); viewer.set({ invert: on }); };
  $("#resetView").onclick = () => viewer.resetView();
  $("#toolMeasure").onclick = (e) => { const on = e.currentTarget.getAttribute("aria-pressed") !== "true"; e.currentTarget.setAttribute("aria-pressed", on); viewer.tool = on ? "measure" : "pan"; };
  $$("#overlays [data-show]").forEach((b) => (b.onclick = () => { const on = b.getAttribute("aria-pressed") !== "true"; b.setAttribute("aria-pressed", on); viewer.setShow(b.dataset.show, on); }));
  $("#copyMeasures").onclick = () => copy(measureText(), "Positions copied");
  $("#clearMeasures").onclick = () => viewer.clearMeasures();
  $("#saveMeasures").onclick = saveManual;
  $("#reportMeasures").onclick = () => {
    const ms = viewer.measures;
    if (!S.report || ms.length < 2) return toast("Measure the object in at least two frames first (shift-click it in each frame).");
    openReport({ id: `${S.report.instrument}-manual-${ms[0].t.slice(0, 16).replace(/[-:T]/g, "")}`, instrument: S.report.instrument,
      positions: ms.map((m) => ({ t: m.t, x: m.x, y: m.y })), group: null, match: null, cls: "candidate" });
  };
  bindReportDialog();

  viewer.on("frame", (info) => {
    const f = info.frame;
    $("#stamp").textContent = f ? `${S.report?.instrument || ""}  ${fmtTime(f.t)}   ${info.i + 1}/${info.n}${f.quality < 0.9 ? "   ⚠ degraded" : ""}${info.failed ? "   frame unavailable" : ""}` : "no frames";
    $("#scrub").max = Math.max(0, info.n - 1); $("#scrub").value = info.i;
    $("#playLoop").classList.toggle("on", info.play === "loop"); $("#playRock").classList.toggle("on", info.play === "rock"); $("#playBlink").classList.toggle("on", info.play === "blink");
    $("#playLoop").textContent = info.play === "loop" ? "Pause" : "Play";
    if (f && info.readable === false && !info.failed && !S._warnedCors) { S._warnedCors = true; note("Showing frames directly from NASA. Blink and difference work; pixel values and sub-pixel centroids need mirrored frames (latest run) or the frame proxy."); }
  });
  viewer.on("cursor", (c) => {
    const hud = $("#hud"); hud.hidden = !c; if (!c) return;
    hud.textContent = `x ${c.x.toFixed(1)}  y ${c.y.toFixed(1)}` + (c.r != null ? `\n${c.r.toFixed(2)} R☉  PA ${c.pa.toFixed(0)}°` : "") + (c.value != null ? `\nvalue ${c.value}` : "");
  });
  viewer.on("pick", ({ x, y }) => {
    if (!S.report) return;
    const f = viewer.frames[viewer.state.i]; let best = null;
    for (const c of visibleCandidates()) { const p = trackAt(c, S.report, f.ms); if (p) { const d = Math.hypot(p[0] - x, p[1] - y); if (d < 14 / Math.sqrt(viewer.state.zoom) + 6 && (!best || d < best[1])) best = [c, d]; } }
    if (best) selectCandidate(best[0]);
  });
  viewer.on("measures", renderMeasures);

  document.addEventListener("keydown", (e) => {
    if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key;
    if (k === "ArrowLeft") { viewer.stop(); viewer.step(-1); } else if (k === "ArrowRight") { viewer.stop(); viewer.step(1); }
    else if (k === " ") viewer.toggle("loop"); else if (k === "r") viewer.toggle("rock"); else if (k === "b") viewer.toggle("blink");
    else if (k === "d") setMode(viewer.state.mode === "diff" ? "normal" : "diff"); else if (k === "0") viewer.resetView();
    else if (k === "+" || k === "=") viewer.zoomAt(1.5); else if (k === "-") viewer.zoomAt(1 / 1.5);
    else if (k === "m") $("#toolMeasure").click(); else if (k === "Escape" && S.selected) $("#dClose")?.click();
    else if (S.selected && "1234".includes(k)) setVerdict(S.selected, STATUSES[Number(k) - 1].id);
    else if (k === "j" || k === "k") { const v = visibleCandidates(); const i = v.findIndex((c) => c.id === S.selected?.id); const n = v[Math.max(0, Math.min(v.length - 1, i + (k === "j" ? 1 : -1)))]; if (n) selectCandidate(n); }
    else return;
    e.preventDefault();
  });
}

async function setMode(mode) {
  $$("#modeSeg button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  $("#lagWrap").hidden = mode !== "diff";
  if (mode === "bgsub" && !viewer.mean) {
    note(`Building background from ${viewer.frames.length} frames…`);
    const ok = await viewer.buildMean((i, n) => { $("#stageNote").textContent = `Building background… ${i}/${n}`; });
    $("#stageNote").hidden = true;
    if (!ok) { toast("Could not build a background for this run."); mode = "normal"; }
  }
  viewer.state.mode = mode; autoStretch();
}

function autoStretch() {
  const diff = viewer.state.mode !== "normal";
  // CCOR frames are mirrored as local contrast around mid-grey (see hunter/pipeline.py), not brightness.
  const flat = (S.report?.instrument || "").startsWith("CCOR");
  const [b, w] = diff ? [0.44, 0.60] : flat ? [0.38, 0.80] : S.report?.instrument === "C2" ? [0.02, 0.62] : [0.12, 0.72];
  $("#black").value = b * 100; $("#white").value = w * 100;
  $$("#modeSeg button").forEach((x) => x.classList.toggle("on", x.dataset.mode === viewer.state.mode));
  viewer.state.black = b; viewer.state.white = w; viewer.render();
}

function drawTicks() {
  const box = $("#ticks"), fr = viewer.frames; box.replaceChildren();
  if (fr.length < 2) return;
  const sel = S.selected ? new Set(S.selected.positions.map((p) => p.frame)) : new Set();
  const gaps = new Set((S.report?.window.gaps || []).map((g) => g.after));
  fr.forEach((f, i) => { const t = document.createElement("i"); t.style.left = `${(i / (fr.length - 1)) * 100}%`; if (sel.has(i)) t.className = "hit"; if (gaps.has(f.t)) { t.className = "gap"; t.title = "gap after this frame"; } box.append(t); });
}

// ---------------------------------------------------------------- measurements
function measureText() {
  const ms = viewer.measures; if (!ms.length) return "";
  return `${S.report?.instrument || ""} ${ms[0].t.slice(0, 10)} (${frameLabel(reportFrame())}, upper left)\n${ms.map((m) => reportLine(m)).join("\n")}`;
}
function renderMeasures(ms) {
  $("#measureCard").hidden = !ms.length; if (!ms.length) return;
  $("#measureLines").textContent = ms.map((m) => `${reportLine(m)}    (${m.x.toFixed(1)}, ${m.y.toFixed(1)} here)${m.refined ? "" : "  click position"}`).join("\n");
  const fit = fitMeasures(ms), need = reportFrame().min_positions;
  $("#measureFit").textContent = fit
    ? `${fit.speed.toFixed(1)} px/h (${fit.vx.toFixed(1)}, ${fit.vy.toFixed(1)}) · scatter ${fit.rms.toFixed(2)} px · ${ms.length < 6 ? `${ms.length} positions: the Sungrazer Project asks for at least ${need} to report and 6–7 frames to confirm` : "enough positions for a report"}`
    : "Step to another frame and click the object again.";
}
function saveManual() {
  const ms = viewer.measures; if (ms.length < 2) return toast("Measure the object in at least two frames first.");
  const id = `${S.report.instrument}-manual-${ms[0].t.slice(0, 16).replace(/[-:T]/g, "")}-${Math.round(ms[0].x)}-${Math.round(ms[0].y)}`;
  const fit = fitMeasures(ms);
  reviews.setLocal(id, "probable", "manual measurement", { instrument: S.report.instrument, first: ms[0].t, speed_px_h: fit?.speed, run: S.runPath, lines: ms.map((m) => reportLine(m)) });
  toast("Added to your queue as Probable");
}

// ---------------------------------------------------------------- misc ui
function setTab(tab) {
  S.tab = tab;
  $$("#tabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === tab));
  for (const t of ["candidates", "archive", "queue", "status"]) $(`#pane-${t}`).hidden = t !== tab;
  if (tab === "queue") renderQueue(); if (tab === "status") renderStatus();
}
function renderAuth() {
  $("#authBtn").textContent = S.auth.user ? `${S.auth.user.displayName?.split(" ")[0] || "Account"} · ${S.auth.role} · sign out` : "Sign in";
  renderDetail();
}
function note(text) { const n = $("#stageNote"); n.textContent = text; n.hidden = false; clearTimeout(note.t); note.t = setTimeout(() => (n.hidden = true), 9000); }
function toast(text, action, fn) {
  const t = $("#toast"); t.replaceChildren(document.createTextNode(text)); t.hidden = false;
  if (action) { const b = document.createElement("button"); b.className = "chip"; b.style.marginLeft = "10px"; b.textContent = action; b.onclick = () => { t.hidden = true; fn(); }; t.append(b); }
  clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), action ? 15000 : 3200);
}
async function copy(text, ok) {
  try { await navigator.clipboard.writeText(text); toast(ok); }
  catch { const ta = Object.assign(document.createElement("textarea"), { value: text }); document.body.append(ta); ta.select(); document.execCommand("copy"); ta.remove(); toast(ok); }
}

// ---------------------------------------------------------------- Sungrazer report
// Builds the report, then opens the official form with it in the URL fragment. The
// userscript / bookmarklet (web/js/sungrazer-fill.js) fills the form from it. The
// math question and the Save button are left to the person, by design.
const SG_NAME_KEY = "ons-sungrazer-contributor";
const SG_SENT_KEY = "ons-sungrazer-sent";
let sgCtx = null;

function lsGet(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } }
function lsSet(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } }
function sentToSungrazer(id) { return lsGet(SG_SENT_KEY, {})[id] || null; }

/** Evenly thin a list to at most n items, always keeping the first and last. */
function thin(list, n) {
  if (list.length <= n) return list;
  const out = [];
  for (let i = 0; i < n; i++) out.push(list[Math.round((i * (list.length - 1)) / (n - 1))]);
  return [...new Set(out)];
}

function openReport(ctx) {
  sgCtx = ctx;
  const f = $("#sgForm");
  const pos = thin([...ctx.positions].sort((a, b) => a.t.localeCompare(b.t)), 10);
  f.contributor.value = lsGet(SG_NAME_KEY, "NEW USER");
  const reported = ctx.match && ctx.match.kind === "report";
  f.sighting.value = reported ? "Additional Observations" : "Potential Comet";
  f.group.value = ctx.group && ctx.group.match >= 0.5 ? ctx.group.name : (reported && /\(([^)]+)\)/.exec(ctx.match.name || "")?.[1]) || "";
  if (![...f.group.options].some((o) => o.value === f.group.value)) f.group.value = "";
  const ref = reported && /(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})/.exec(ctx.match.note || ctx.match.ref || "");
  f.ref.value = ref ? `${ref[1]}-${ref[2]}-${ref[3]}T${ref[4]}:${ref[5]}:${ref[6]}` : "";
  const rf = (sgCtx.frame = reportFrame(ctx.instrument));
  f.frames.value = pos.map((p) => reportLine(p, rf)).join("\n");
  f.note.value = ctx.stacked
    ? "Faint: found by stacking frames with ONS Comet Hunter (comets.ournightsky.us). Positions are from the fitted path."
    : "Positions measured with ONS Comet Hunter (comets.ournightsky.us) and checked by eye.";
  $("#sgCam").textContent = `${ctx.instrument} · ${rf.width}×${rf.height} · origin upper left`;
  $("#sgFrameSize").textContent = `${rf.width}×${rf.height}`;
  $("#sgContrib").href = CONFIG.links.sungrazerContributor;
  $("#sgSummary").innerHTML = reported
    ? `This object already matches a filed report (<a href="${esc(ctx.match.ref)}" target="_blank" rel="noopener">${esc(ctx.match.note || "open")}</a>). File only if you are adding positions they do not have.`
    : `Date of first image: <b>${esc(pos[0]?.t.slice(0, 10) || "—")}</b> UT. Blink the frames before you file: a retracted report is public.`;
  checkReport();
  $("#sgDialog").showModal();
}

/** Parse the textarea into [["HHMM", x, y], ...] plus problems. */
function parseFrames() {
  const rows = [], bad = [];
  $("#sgForm").frames.value.split(/\n/).map((l) => l.trim()).filter(Boolean).forEach((l, i) => {
    const m = /^(\d{1,2}):?(\d{2})\s*[,\s]\s*(\d{1,4}(?:\.\d+)?)\s*[,\s]\s*(\d{1,4}(?:\.\d+)?)$/.exec(l);
    const rf = sgCtx?.frame || LASCO_FRAME;
    if (!m || +m[1] > 23 || +m[2] > 59 || +m[3] > rf.width - 1 || +m[4] > rf.height - 1) bad.push(i + 1);
    else rows.push([m[1].padStart(2, "0") + m[2], Math.round(+m[3]), Math.round(+m[4])]);
  });
  return { rows, bad };
}

function checkReport() {
  const f = $("#sgForm"), { rows, bad } = parseFrames(), need = sgCtx?.frame?.min_positions ?? (sgCtx?.instrument === "C2" ? 2 : 3);
  const isAdd = ["Additional Observations", "Correction"].includes(f.sighting.value);
  $("#sgRefWrap").hidden = !isAdd;
  const problems = [];
  if (bad.length) problems.push(`line ${bad.join(", ")} is not “HHMM x y”`);
  if (rows.length < need) problems.push(`${sgCtx?.instrument} reports need at least ${need} positions`);
  if (isAdd && !f.ref.value) problems.push("enter the date and time of the report you are adding to");
  for (let i = 1; i < rows.length; i++) if (rows[i][0] < rows[i - 1][0]) { problems.push("times go backwards: the positions cross midnight UT, so file the second day separately"); break; }
  if (rows.length > 30) problems.push("keep it to 30 positions or fewer");
  const el = $("#sgCheck");
  el.className = `full muted ${problems.length ? "bad" : "good"}`;
  el.textContent = problems.length ? `Fix first: ${problems.join("; ")}.`
    : `${rows.length} positions ready${rows.length < 6 ? ". Confirmation needs the comet in 6–7 frames, so add more later with “Additional Observations” if it stays visible" : ""}.`;
  $("#sgGo").disabled = problems.length > 0;
  return problems.length === 0 ? rows : null;
}

function bookmarkletHref() {
  const src = new URL("js/sungrazer-fill.js", location.href).href;
  return `javascript:(function(){var s=document.createElement('script');s.src='${src}?v='+Date.now();document.head.appendChild(s);})();`;
}

function bindReportDialog() {
  const f = $("#sgForm");
  const bm = $("#sgBm");
  bm.href = bookmarkletHref();
  bm.addEventListener("click", (e) => { e.preventDefault(); toast("Drag this button onto your bookmarks bar, don't click it here."); });
  bm.addEventListener("dragend", () => { lsSet("ons-sungrazer-bookmarklet", true); $("#sgBmHint").innerHTML = "Saved? When the Sungrazer form opens, click your <b>Fill Sungrazer</b> bookmark once."; });
  if (lsGet("ons-sungrazer-bookmarklet", false)) $("#sgBmHint").innerHTML = "When the Sungrazer form opens, click your <b>Fill Sungrazer</b> bookmark once (it does nothing if the userscript already filled it).";
  f.addEventListener("input", checkReport);
  f.addEventListener("change", checkReport);
  $("#sgDialog").addEventListener("close", () => {
    if ($("#sgDialog").returnValue !== "go") return;
    const rows = checkReport();
    if (!rows || !sgCtx) return;
    const name = f.contributor.value.trim() || "NEW USER";
    lsSet(SG_NAME_KEY, name);
    const firstT = [...sgCtx.positions].sort((a, b) => a.t.localeCompare(b.t))[0].t;
    const payload = {
      v: 1, id: sgCtx.id, contributor: name, sighting: f.sighting.value, date: firstT.slice(0, 10),
      camera: sgCtx.instrument, size: sgCtx.frame?.size || "1024x1024", origin: "Upper Left", group: f.group.value || null,
      ref: f.ref.value && !$("#sgRefWrap").hidden ? { date: f.ref.value.slice(0, 10), time: (f.ref.value.slice(11) + ":00").slice(0, 8) } : null,
      frames: rows, note: f.note.value.trim(),
    };
    const bytes = new TextEncoder().encode(JSON.stringify(payload));
    const b64 = btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
    const sent = lsGet(SG_SENT_KEY, {}); sent[sgCtx.id] = new Date().toISOString().slice(0, 16) + ":00Z"; lsSet(SG_SENT_KEY, sent);
    window.__lastSungrazerUrl = `${CONFIG.links.sungrazerReport}#ons=${b64}`;
    window.open(window.__lastSungrazerUrl, "_blank");
    toast("Form opened in a new tab. Click your “Fill Sungrazer” bookmark there, check the fields, answer the math question, then Save.");
    renderDetail();
  });
}
