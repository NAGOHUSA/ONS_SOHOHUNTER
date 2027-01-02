// Who may see what. No Firebase in here, so tests can run it.
//   admin  everything, plus /admin
//   full   coordinates and tools. Open leads stay hidden unless the owner turns "hold leads" off
//   free   pictures, counts and filed reports: no times, positions or ids of any detection
"use strict";
const crypto = require("node:crypto");
const { isPaying } = require("./billing");

/** Reject anything that is not a plain relative path. Returns null when unsafe. */
function cleanPath(raw) {
  let p;
  try { p = decodeURIComponent(raw); } catch { return null; }
  p = p.replace(/^\/+/, "");
  if (!/^[A-Za-z0-9_\-./]+$/.test(p) || p.split("/").some((s) => s === "" || s === "." || s === "..")) return null;
  return p;
}

/** Owner accounts are listed as SHA-256 of the address, because this repository is public. */
function isAdmin(user, hashes) {
  if (!user?.email || user.email_verified !== true || user.firebase?.sign_in_provider !== "google.com") return false;
  return hashes.includes(crypto.createHash("sha256").update(user.email.trim().toLowerCase()).digest("hex"));
}

/** Full access is paid for or given by the owner. Joining early gives nothing (Greg, 2026-12-30). */
function levelFor(member, cfg, now = Date.now()) {
  if (member?.blocked) return "blocked";
  if (!cfg.levels || member?.comp || isPaying(member?.billing, now)) return "full";
  return "free";
}

// ---- which detections are not public knowledge yet ------------------------
const DAY = 864e5;
/** An unexplained comet track is open until it is reported, ruled out (a day after a faint watch) or released by the owner. */
const cometOpen = (d, now) => d.class === "candidate" && (d.look || (Boolean(d.early) && !(now - Date.parse(d.last) > DAY)));
const skyOpen = (c) => !(String(c.class).startsWith("KNOWN") || c.class === "ARTIFACT_SUSPECT" || ["known", "artifact", "submitted"].includes(c.review?.status));
const planetOpen = (i) => !["planet", "candidate", "double", "spill", "impostor"].includes(i.class);

/** Everything still held, for the admin page. */
function openLeads({ detections, registry, held, planets }, now) {
  const sky = new Map([...(held?.held || []), ...(registry?.candidates || [])].map((c) => [c.id, c]));
  return [
    ...(detections?.detections || []).filter((d) => cometOpen(d, now)).map((d) => ({ id: d.id, program: "Comet", what: d.instrument, score: Math.round(d.score), at: d.last, strong: Boolean(d.look) })),
    ...[...sky.values()].filter(skyOpen).map((c) => ({ id: c.id, program: "Deep sky", what: c.archive, score: Math.round(c.score), at: c.first_registered || c.registered_at || null, strong: !c.held })),
    ...(planets?.items || []).filter(planetOpen).map((i) => ({ id: i.id, program: "Planet", what: `TIC ${i.star?.tic}`, score: null, at: i.found, strong: i.class === "lead" })),
  ].sort((a, b) => b.strong - a.strong || String(b.at).localeCompare(String(a.at)));
}

/** Ids a full member may see, from the three lists. Anything not listed (a weak track, a brand-new id) stays hidden. */
function visibleIds({ detections, registry, planets }, released, now) {
  const free = new Set(released), ok = new Set();
  for (const d of detections?.detections || []) if (free.has(d.id) || !cometOpen(d, now)) ok.add(d.id);
  for (const c of registry?.candidates || []) if (free.has(c.id) || !skyOpen(c)) ok.add(c.id);
  for (const i of planets?.items || []) if (free.has(i.id) || !planetOpen(i)) ok.add(i.id);
  for (const id of free) ok.add(id);
  return ok;
}

// ---- files ----------------------------------------------------------------
const pick = (o, keys) => Object.fromEntries(keys.filter((k) => o?.[k] !== undefined).map((k) => [k, o[k]]));
const PICTURE = /^(?:frames\/[A-Z0-9]+\/[^/]+\.webp|public\/img\/[0-9a-f]{16}\.webp)$/;
const RUN = /^(?:latest_[A-Z0-9]+|reports\/[A-Z0-9]+\/[^/]+)\.json$/;
const COUNTS = ["strong", "possible", "known_or_reported", "top_score", "candidates"];

/** What a full member gets while leads are held: null = refuse, true = as it is, function = change the parsed JSON first. */
function fullRule(path, ids) {
  let m;
  if (PICTURE.test(path) || /^(?:status|deepsky\/status|planets\/status)\.json$/.test(path)) return true;
  if ((m = /^(?:strips\/([^/]+)\.png|deepsky\/strips\/([^/]+)\.webp|planets\/curves\/([^/]+)\.json)$/.exec(path))) return ids.has(m[1] || m[2] || m[3]) || null;
  if (path === "detections.json") return (d) => ({ ...d, detections: d.detections.filter((x) => ids.has(x.id)).map((x) => (x.same_as && !ids.has(x.same_as.id) ? { ...x, same_as: undefined } : x)) });
  if (path === "index.json") return (d) => ({ ...d, sweeps: [] });
  if (path === "reviews.json") return (d) => ({ ...d, reviews: Object.fromEntries(Object.entries(d.reviews || {}).filter(([id]) => ids.has(id))) });
  if (RUN.test(path)) return (d) => ({ ...d, stacked_search: undefined, candidates: (d.candidates || []).filter((c) => c.class !== "candidate" || ids.has(c.id)) });
  if (path === "deepsky/registry.json") return (d) => { const L = d.candidates.filter((c) => ids.has(c.id)); return { ...d, count: L.length, candidates: L }; };
  if (path === "deepsky/held.json") return (d) => ({ generated_at: d.generated_at, count: 0, held: [] });
  if (path === "deepsky/tiles.json") return (d) => ({ ...d, tiles: (d.tiles || []).map((t) => Object.fromEntries(Object.entries(t).filter(([k]) => !/cand|held|uncat|lead|error/i.test(k)))) });
  if (path === "planets/registry.json") return (d) => ({ ...d, items: d.items.filter((i) => ids.has(i.id)) });
  return null;                                   // next_steps, sweeps, proof reports, raw signals: the owner's own work
}

/** What a free member gets. Whitelists only, so a new field never leaks by itself. */
function freeRule(path) {
  if (PICTURE.test(path)) return true;
  const cams = (o, f) => Object.fromEntries(Object.entries(o || {}).map(([k, v]) => [k, f(v)]));
  if (path === "status.json") return (d) => ({ ...pick(d, ["generated_at", "ok"]), instruments: cams(d.instruments, (v) => pick(v, ["ok", "last_frame", "frames", "run_id", ...COUNTS])) });
  if (path === "index.json") return (d) => ({ ...pick(d, ["schema", "generated_at"]), sweeps: [],
    instruments: cams(d.instruments, (v) => ({ latest: v.latest, runs: v.runs.slice(0, 1).map((r) => pick(r, ["run_id", "path", "start", "end", "frames", ...COUNTS])) })) });
  if (path === "reviews.json") return () => ({ reviews: {} });
  if (path === "detections.json") return () => ({ detections: [] });
  if (RUN.test(path)) return (d) => ({ ...pick(d, ["schema", "run_id", "instrument", "generated_at", "window", "calibration", "report_frame", "noise", "frames", "summary", "known_checks"]),
    known: [], corridors: [], bright_body_frames: [], candidates: [] });
  return null;
}

/** Missing "hold leads" means private. Only an explicit false opens leads to full members. */
function holdLeads(cfg) {
  return cfg?.holdLeads !== false;
}

const IMG = /^[0-9a-f]{16}\.webp$/;
const GENERIC_STEP = {
  "comets/you": ["Open comet lead", "A possible comet is waiting for review.", "The owner looks at open leads before anything is filed."],
  "comets/auto": ["Comet check in progress", "The software is still checking a possible comet.", "Nothing to do yet."],
  "deepsky/you": ["Open deep-sky lead", "A moving object is waiting for review.", "The owner looks at open leads before anything is sent on."],
  "planets/you": ["Open planet lead", "A dip is waiting for review.", "The owner looks at open leads before asking for help."],
};

/** Public stream.json: open leads become counts and generic wording. Filed reports stay. */
function publicStream(doc) {
  if (!doc || typeof doc !== "object") return {};
  const out = { ...doc };
  if (out.comets && typeof out.comets === "object") out.comets = { ...out.comets, leads: [] };
  if (out.deepsky && typeof out.deepsky === "object") out.deepsky = { ...out.deepsky, leads: [] };
  if (out.next && typeof out.next === "object") {
    out.next = { ...out.next, steps: (out.next.steps || []).map((s) => {
      if (!s || s.owner === "others") return s;
      const g = GENERIC_STEP[`${s.program}/${s.owner}`];
      return g ? { ...s, title: g[0], why: g[1], action: g[2] } : s;
    }) };
  }
  return out;
}

/** Pictures the public stream may name: unmarked camera frames and known-object strips, never an open-lead strip. */
function publicImages(doc) {
  const names = new Set();
  const add = (img) => { if (typeof img === "string" && IMG.test(img)) names.add(img); };
  for (const f of doc?.comets?.frames || []) add(f?.img);
  for (const k of doc?.deepsky?.known || []) add(k?.strip?.img);
  return names;
}

/** Public planets.json: drop per-lead period, depth, date. Counts stay in totals. */
function publicPlanets(doc) {
  if (!doc || typeof doc !== "object") return {};
  return { ...doc, leads: [] };
}

/** Numbers for the free overview page. */
function overview({ detections, registry, planets, status, planetStatus, skyStatus }, now) {
  const D = detections?.detections || [], open = D.filter((d) => d.class === "candidate" && d.look);
  const fresh = open.filter((d) => now - Date.parse(d.last) <= 2 * DAY);
  return {
    generated_at: status?.generated_at || null,
    comets: { open: fresh.length, best: fresh.length ? Math.round(Math.max(...fresh.map((d) => d.score))) : null, checked: D.length,
      reported: D.filter((d) => d.class === "reported").length, known: D.filter((d) => d.class === "known").length },
    planets: { stars: planetStatus?.totals?.stars ?? null, refound: planetStatus?.totals?.planet ?? null, open: (planets?.items || []).filter((i) => i.class === "lead").length },
    deepsky: { tiles: skyStatus?.cursor?.tiles_done ?? null, open: (registry?.candidates || []).filter(skyOpen).length },
  };
}

module.exports = { cleanPath, isAdmin, levelFor, openLeads, visibleIds, fullRule, freeRule, overview, holdLeads, publicStream, publicImages, publicPlanets };
