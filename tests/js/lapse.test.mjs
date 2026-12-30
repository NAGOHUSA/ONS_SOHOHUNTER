// The report page: its numbers must match the pictures, and every filed report must have what the page needs.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { checks, filedAt, hours, lines, median, motion, original, span, stray, sunDist } from "../../web/js/lapse.js";

const L = { t: ["2026-05-07T23:48:00Z", "2026-05-08T00:18:00Z", "2026-05-08T00:48:00Z"], x: [0, 30, 60], y: [100, 140, 180], sun: [0, 0], rsun: 50, signal: [4, 5.7, 6.9], cap: 4, each: [4, 9, 4], filed: [["2026-05-07T23:48:00Z", 0, 100], ["2026-05-08T00:18:00Z", 30, 141], ["2026-05-08T00:48:00Z", 60, 180]] };
assert.equal(hours(L), 1); assert.equal(span(L), "1 h"); assert.equal(sunDist(L, 0, 100), 2); assert.equal(stray(L), 1); assert.equal(median([3, 1, 2]), 2);
const m = motion(L);
assert.equal(m.pxh, 100); assert.equal(Math.round(m.kms), 387); assert.equal(m.near, 2);        // 100 px = 2 Suns' radii = 1,391,400 km in an hour
assert.equal(lines(L), "2348 0 100\n0018 30 141\n0048 60 180");
assert.equal(original("2026-05-07T06:24:00Z"), "https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/2026/c2/20260507/20260507_0624_c2_1024.jpg");
assert.deepEqual(filedAt("report_gh_20261230083817"), { date: "2026-12-30", time: "08:38" }); assert.equal(filedAt("x"), null);
const state = (r, t) => checks(r).find((c) => c[1] === t)?.[0];
assert.equal(state({ lapse: L, sigma: 12, review: { control: 5, controls: 60 } }, "Stronger than luck"), "good");
assert.equal(state({ lapse: L, sigma: 6, review: { control: 5, controls: 60 } }, "Stronger than luck"), "care");      // the page must also say when a report is weak
assert.equal(state({ lapse: { ...L, x: [0, 6.3, 12.7], y: [5, 5, 5] }, sigma: 12 }, "Not a background star"), "care");
assert.match(checks({ lapse: L, sigma: 12 }).find((c) => c[1].startsWith("Not just one"))[2], /to 4\.0σ/);                       // a 9σ speck counts as 4
assert.equal(checks({ lapse: { ...L, each: [6, 9, 7] }, sigma: 12 }).some((c) => c[1] === "Just visible in single pictures"), true);
assert.deepEqual(checks({ sigma: 9 }), []);

for (const r of JSON.parse(readFileSync("web/submitted/reports.json")).reports) {
  for (const f of [r.image, r.track]) assert.ok(existsSync(`web/${f}`), `${r.id}: ${f}`);
  if (!r.lapse) continue;
  const n = r.lapse.t.length;
  for (const k of ["x", "y", "signal", "each"]) assert.equal(r.lapse[k].length, n, `${r.id}: ${k}`);
  assert.equal(r.lapse.filed.length, r.frames, r.id);
  for (const k of ["wide", "raw", "clean", "add"]) assert.ok(existsSync(`web/${r.lapse.base}-${k}.webp`), `${r.id}: ${k}`);
}
console.log("report page: ok");
