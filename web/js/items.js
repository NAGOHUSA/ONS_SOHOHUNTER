// One list for all three searches. Turns the published files into plain items the dashboard can sort and filter.
// No page access in here, so tests/js/items.test.mjs can run it.
//   you      a person has to look, decide or file
//   watch    the software is still checking, or proof is missing
//   filed    reported by Greg, waiting for the experts
//   known    already known or reported by someone
//   out      ruled out, with the reason
// The rules for "you" and "watch" match scripts/next_steps.py, which feeds the number in the menu.
export const WATCH_H = 24;
export const CAMS = { C2: "SOHO C2", C3: "SOHO C3", CCOR1: "CCOR-1", CCOR2: "CCOR-2" };
export const ARCHIVES = { NEOWISE: "NEOWISE", ZTF: "ZTF", PS1: "Pan-STARRS", LEGACY: "Legacy Survey" };
export const OPEN = ["you", "watch", "filed"];
/** Color code, the same on every page (.tone in styles.css): red look now, amber to do, blue pending, violet with the experts, teal with the experts and endorsed by another hunter, green known, grey ruled out. */
export const tone = (i) => `tone ${i.state}${i.fresh ? " now" : ""}${i.endorsed ? " endorsed" : ""}`;
const RANK = { comets: 0, planets: 1, deepsky: 2 };
const ms = (iso) => Date.parse(iso) || 0;
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : "");

/** verdict: this person's own mark for the detection ("artifact", "duplicate", "confirmed", "probable") or undefined. */
export function comet(d, verdict, now) {
  const base = { id: d.id, program: "comets", cam: d.instrument, title: CAMS[d.instrument] || d.instrument, score: Math.round(d.score), at: ms(d.last), first: d.first, last: d.last, verdict,
    href: `./#inst=${encodeURIComponent(d.instrument)}&id=${encodeURIComponent(d.id)}&run=${encodeURIComponent(d.run)}`, pic: d.strip ? { kind: "comet", src: `strips/${d.strip}` } : null,
    line: `${d.r[0].toFixed(1)} → ${d.r[1].toFixed(1)} R☉ · ${d.speed.toFixed(1)} px/h · ${d.n} frames`, tags: [d.stacked && `stacked ${d.stacked.sigma}σ`, d.group && `${d.group}-like`].filter(Boolean) };
  if (d.class !== "candidate") return { ...base, state: "known", note: d.same_as ? `Same comet as the one reported from ${CAMS[d.same_as.instrument]}` : d.match?.kind === "report" ? "Filed with the Sungrazer Project" : `Known object: ${d.match?.name}` };
  const why = d.why.slice(0, 2).join("; ");
  if (verdict === "artifact" || verdict === "duplicate") return { ...base, state: "out", note: `You marked this as ${verdict === "artifact" ? "not real" : "a duplicate"}` };
  const both = d.second?.state === "seen", passed = both || !!d.joint || d.followup?.state === "passed", liked = verdict === "confirmed" || verdict === "probable";
  if ((d.look && passed) || liked) return { ...base, state: "you", fresh: true, note: `${both ? `Both NOAA cameras show it: ${d.second.sigma}σ in ${CAMS[d.second.camera]}, more than any of ${d.second.paths} paths beside it. ` : d.joint ? `Found by adding up both NOAA cameras (${d.joint.shares[0]}σ in CCOR-1, ${d.joint.shares[1]}σ in CCOR-2), and a later scan found it again. ` : passed ? `Passed the follow-up scan (${d.followup.sigma}σ over ${d.followup.usable} frames). ` : `You marked this ${verdict === "confirmed" ? "as looking real" : "as maybe real"}. `}Blink the frames. If the dot is there in 5 or more in a row, report it.` };
  if (d.look) return { ...base, state: "watch", note: "Looks good so far. The follow-up scan has not finished." };
  if (d.early && now - ms(d.last) <= WATCH_H * 36e5) return { ...base, state: "watch", note: `Same faint path in ${d.early} scans, too weak to report yet. Closed if it gets no stronger within a day.` };
  return { ...base, state: "out", note: d.early ? "Faint path that never got stronger" : cap(why) };
}

const skyMove = (c) => (c.regime === "stationary" ? "does not move" : `${c.motion?.rate} ${String(c.motion?.unit || "").replace("arcsec", "″")}`);
export function deepSky(c, verdict) {
  const review = verdict || c.review?.status, when = c.first_registered || c.registered_at;
  const base = { id: c.id, program: "deepsky", title: c.match?.designation || `${ARCHIVES[c.archive] || c.archive} spot`, score: Math.round(c.score), at: ms(when), found: when, href: `deepsky.html#${encodeURIComponent(c.id)}`,
    pic: c.strip?.file ? { kind: "sky", src: `deepsky/${c.strip.file}`, cell: c.strip.cell, gap: c.strip.gap, n: c.strip.n, i: Math.max(0, (c.strip.cells || []).findIndex((x) => x.det)) } : null,
    line: `${ARCHIVES[c.archive] || c.archive} · ${skyMove(c)} · seen ${c.epochs.length}×`, tags: [] };
  if (review === "artifact" || c.class === "ARTIFACT_SUSPECT") return { ...base, state: "out", note: verdict === "artifact" ? "You marked this as not real" : "Looks like a flaw in the pictures" };
  if (c.class.startsWith("KNOWN") || review === "known") return { ...base, state: "known", note: c.class === "KNOWN_VARIABLE" ? "Known variable star" : c.class === "KNOWN_HIGH_PM_STAR" ? "Known fast-moving star" : "Known asteroid or comet, re-found" };
  if (review === "submitted") return { ...base, state: "filed", note: "Filed and waiting for an answer." };
  if (c.held) return { ...base, state: "watch", note: `Unproven: ${c.held}.` };
  return { ...base, state: "you", fresh: true, note: "Passed the proof-of-motion test and matches nothing known. Blink the pictures, then send it to the Minor Planet Center." };
}

const PLANET = { lead: "you", held: "watch", planet: "known", candidate: "known" };
export function planet(i) {
  const every = i.period < 2 ? `${Math.round(i.period * 24)} hours` : `${i.period.toFixed(1)} days`, state = PLANET[i.class] || "out";
  const note = { lead: "Passed all 14 checks and is on no list. Look at its light curve, then use Team up to ask an astronomer for help.", held: `Waiting for proof: ${(i.why || "").charAt(0).toLowerCase()}${(i.why || "").slice(1)}. Checked again every week.`,
    planet: "Confirmed planet, re-found by our search", candidate: "Known candidate, re-found by our search" }[i.class] || cap(i.why);
  return { id: i.id, program: "planets", state, title: i.match?.name || `Star TIC ${i.star.tic}`, at: ms(i.found), found: i.found, href: `planets.html#${encodeURIComponent(i.id)}`, fresh: i.class === "lead",
    pic: { kind: "curve", src: `planets/curves/${i.id}.json` }, line: `Dips every ${every} · ${(i.depth_ppm / 1e4).toFixed(2)}% deep`, tags: [], note };
}

export const report = (r) => ({ id: r.id, program: "comets", state: r.status === "confirmed" ? "known" : "filed", title: `${r.status === "confirmed" ? "" : "Possible "}${r.group ? `${r.group} ` : ""}comet`, at: ms(r.last), first: r.first, last: r.last, year: true,
  href: `report.html?id=${encodeURIComponent(r.id)}`, pic: { kind: "img", src: r.image }, track: r.track, line: `${r.camera} · ${r.r[0]} → ${r.r[1]} R☉ · ${r.frames} frames · stacked ${r.sigma}σ`, tags: [], endorsed: r.status !== "confirmed" && !!r.endorsed_by?.length,
  note: r.status === "confirmed" ? "Confirmed by the Sungrazer Project." : `Filed with the Sungrazer Project${r.endorsed_by?.length ? `, endorsed by ${r.endorsed_by.join(", ")}` : ""}. Waiting for confirmation.` });

const easternDay = (t) => new Date(t).toLocaleDateString("en-CA", { timeZone: "America/New_York" });
/** Breaking news: reports that got a new endorsement today, Eastern time. After midnight they are ordinary reports again. Newest first. */
export const breaking = (L, now = Date.now()) => (L || []).filter((r) => r.status === "endorsed" && r.endorsed_at && easternDay(r.endorsed_at) === easternDay(now)).sort((a, b) => ms(b.endorsed_at) - ms(a.endorsed_at));

/** Work added by hand (config/open_items.json): it has no detection of its own. */
export const byHand = (s) => ({ id: `hand-${s.title}`, program: s.program, state: "you", title: s.title, at: ms(s.added), href: s.link || null, ext: /^https:/.test(s.link || ""), pic: null, line: s.why, tags: s.count > 1 ? [`${s.count} to do`] : [], note: s.action, count: s.count });

export function buildItems({ detections, registry, held, planets, reports, steps }, { verdictOf = () => undefined, skyVerdictOf = () => undefined, now = Date.now() } = {}) {
  const sky = new Map([...(held?.held || []), ...(registry?.candidates || [])].map((c) => [c.id, c]));      // the registry wins if an id is in both
  return [...(steps?.steps || []).filter((s) => s.added && s.owner === "you").map(byHand),
    ...(detections?.detections || []).map((d) => comet(d, verdictOf(d.id), now)), ...[...sky.values()].map((c) => deepSky(c, skyVerdictOf(c.id))),
    ...(planets?.items || []).map(planet), ...(reports?.reports || []).map(report)];
}

/** f: {state, program, cam, days}. The time range only trims finished work: something still open is never hidden by its age. */
export function pick(items, f, now = Date.now()) {
  const since = now - f.days * 864e5;
  const L = items.filter((i) => (f.state === "all" || i.state === f.state) && (f.program === "all" || i.program === f.program) && (!f.cam || i.program !== "comets" || !i.cam || i.cam === f.cam) && (OPEN.includes(i.state) || i.at >= since));
  const newest = (a, b) => b.at - a.at;
  if (f.state === "you") return L.sort((a, b) => !!b.fresh - !!a.fresh || (b.score || 0) - (a.score || 0) || newest(a, b));
  if (f.state === "watch") return L.sort((a, b) => RANK[a.program] - RANK[b.program] || newest(a, b));
  if (f.state === "all") return L.sort((a, b) => (OPEN.includes(a.state) ? OPEN.indexOf(a.state) : 3) - (OPEN.includes(b.state) ? OPEN.indexOf(b.state) : 3) || newest(a, b));
  return L.sort(newest);
}
export const total = (L) => L.reduce((n, i) => n + (i.count || 1), 0);
