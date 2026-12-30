// The numbers behind one filed report. No page access in here, so tests/js/lapse.test.mjs can run it.
// L is the `lapse` block of submitted/reports.json (scripts/report_media.py): t, x, y = the fitted path at every frame, filed = positions as sent in,
// each = signal in one frame, signal = after 1, 2, ... n frames added with no frame counted for more than cap, box = the close-up in 1024 px pixels, sun and rsun in the same pixels.
const RSUN_KM = 695700, MI = 1.609344, STAR_DRIFT = 12.7;          // stars slide right about this many px/h in C2
const H = 36e5;
export const hours = (L) => (Date.parse(L.t.at(-1)) - Date.parse(L.t[0])) / H;
export const span = (L) => { const m = Math.round(hours(L) * 60), h = Math.floor(m / 60); return [h && `${h} h`, m % 60 && `${m % 60} min`].filter(Boolean).join(" "); };
export const sunDist = (L, x, y) => Math.hypot(x - L.sun[0], y - L.sun[1]) / L.rsun;
export const length = (L) => L.x.reduce((a, x, i) => (i ? a + Math.hypot(x - L.x[i - 1], L.y[i] - L.y[i - 1]) : 0), 0);
/** Speeds and distances are lower limits: a picture shows only the sideways part. */
export function motion(L) {
  const px = length(L), h = hours(L), km = (px * RSUN_KM) / L.rsun, r = L.x.map((x, i) => sunDist(L, x, L.y[i]));
  return { pxh: px / h, kms: km / h / 3600, mph: km / h / MI, miles: km / MI, r0: r[0], r1: r.at(-1), near: Math.min(...r), nearMiles: (Math.min(...r) * RSUN_KM) / MI };
}
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
export const median = (a) => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
/** How far the filed positions stray from the smooth path, in pixels (worst one). */
export const stray = (L) => Math.max(...(L.filed || []).map(([t, x, y]) => { const i = L.t.findIndex((u) => Math.abs(Date.parse(u) - Date.parse(t)) < 9e4); return i < 0 ? 0 : Math.hypot(x - L.x[i], y - L.y[i]); }), 0);
/** Automatic checks: [state, title, detail]. good = supports it, care = a reason to be careful, none = says nothing either way. */
export function checks(rep) {
  const L = rep.lapse, V = rep.review || {}, out = [];
  if (L) {
    const e = (L.each || []).filter((v) => v != null), total = L.signal.at(-1), up = e.filter((v) => v > 0).length, m = motion(L);
    if (V.control) out.push([rep.sigma > V.control * 1.5 ? "good" : "care", "Stronger than luck", `The search measured ${rep.sigma}σ along this path. The best of ${V.controls} made-up paths nearby reached ${V.control}σ.`]);
    if (e.length) {
      out.push([up / e.length >= 0.85 ? "good" : "care", "There in nearly every picture", `${up} of ${e.length} pictures add light at the right spot.`]);
      const cap = L.cap || 4, rest = e.map((v) => Math.max(-cap, Math.min(cap, v))).sort((a, b) => b - a).slice(2), left = rest.reduce((a, b) => a + b, 0) / Math.sqrt(rest.length);
      out.push([left >= 5 ? "good" : "care", "Not just one or two bright specks", `Without its two strongest pictures it still adds up to ${left.toFixed(1)}σ.`]);
    }
    const s = stray(L);
    out.push([s <= 1.5 ? "good" : "care", "Moves on a smooth path", `The filed positions stay within ${s.toFixed(1)} pixels of one smooth curve${V.orbit_px ? `, and a ${rep.group}-type orbit fits them to ${V.orbit_px} pixels` : ""}.`]);
    const n = L.x.length - 1, vx = (L.x[n] - L.x[0]) / hours(L), vy = (L.y[n] - L.y[0]) / hours(L), off = Math.hypot(vx - STAR_DRIFT, vy);
    out.push([off > 8 ? "good" : "care", "Not a background star", `It moves ${m.pxh.toFixed(0)} pixels an hour. Stars slide right at about ${STAR_DRIFT}.`]);
    if (e.length) {
      const q = median(e), seen = q >= 5;
      out.push([seen ? "good" : "care", seen ? "Just visible in single pictures" : "Too faint in single pictures", `A typical picture shows it at ${q.toFixed(1)}σ. ${seen ? "A careful eye may pick it out at the right spot without adding pictures." : "It only becomes clear when pictures are added, which makes it harder for the experts to confirm."}`]);
    }
  }
  for (const c of V.notes || []) out.push(c);
  return out;
}
/** The original frame at NASA. */
export const original = (t) => { const d = t.replace(/[-:]/g, ""); return `https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/${d.slice(0, 4)}/c2/${d.slice(0, 8)}/${d.slice(0, 8)}_${d.slice(9, 13)}_c2_1024.jpg`; };
/** report_gh_YYYYMMDDhhmmss: the time it was filed, US Eastern (as the Sungrazer site shows it). */
export const filedAt = (id) => { const m = /_(\d{4})(\d\d)(\d\d)(\d\d)(\d\d)\d\d$/.exec(id); return m ? { date: `${m[1]}-${m[2]}-${m[3]}`, time: `${m[4]}:${m[5]}` } : null; };
/** Sungrazer's own format, for checking or pasting. */
export const lines = (L) => (L.filed || []).map(([t, x, y]) => `${t.slice(11, 13)}${t.slice(14, 16)} ${x} ${y}`).join("\n");
