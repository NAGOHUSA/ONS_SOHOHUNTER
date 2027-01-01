// The dashboard list: which detection lands where, and that open work is never hidden by its age.
import assert from "node:assert/strict";
import { breaking, buildItems, pick, report, tone, total } from "../../web/js/items.js";

const now = Date.parse("2026-12-28T14:00:00Z");
const c = (id, x = {}) => ({ id, instrument: "C2", class: "candidate", look: false, why: ["seen in only 4 frames"], score: 60, n: 8, speed: 10, r: [9, 7], first: "2026-12-28T08:00:00Z", last: "2026-12-28T10:00:00Z", run: "reports/a.json", strip: "a.png", ...x });
const sky = (id, x = {}) => ({ id, class: "UNCATALOGED_CANDIDATE", score: 75, archive: "ZTF", regime: "fast", motion: { rate: 3, unit: "arcsec/h" }, epochs: [{}], first_registered: "2026-10-01T00:00:00Z", review: { status: "unreviewed" }, ...x });
const dip = (id, k) => ({ id, class: k, why: "The star's size is not known", star: { tic: 1 }, period: 3, depth_ppm: 900, found: "2026-10-01T00:00:00Z" });
const src = {
  detections: { detections: [c("passed", { look: true, followup: { state: "passed", sigma: 9, usable: 8 } }), c("pending", { look: true }), c("twocam", { instrument: "CCOR1", look: true, early: 2, followup: { state: "failed" }, second: { camera: "CCOR2", state: "seen", sigma: 4.5, paths: 201 } }), c("early", { early: 2 }), c("faded", { early: 2, last: "2026-12-27T09:00:00Z" }),
    c("weak"), c("old", { last: "2026-12-01T00:00:00Z" }), c("known", { class: "known", match: { name: "SOHO-1" } }), c("mine", { look: true, followup: { state: "passed" } })] },
  registry: { candidates: [sky("ds-lead"), sky("ds-known", { class: "KNOWN_SOLAR_SYSTEM_BODY", match: { designation: "9098" } }), sky("both")] },
  held: { held: [sky("ds-held", { held: "only 3 detections, 4 needed" }), sky("both", { held: "x" })] },
  planets: { items: [dip("p-lead", "lead"), dip("p-held", "held"), dip("p-planet", "planet"), dip("p-double", "double")] },
  reports: { reports: [{ id: "r1", status: "submitted", camera: "SOHO C2", first: "2026-09-13T19:00:00Z", last: "2026-09-13T21:24:00Z", frames: 13, r: [7, 6], sigma: 12, url: "https://x", image: "a.webp" }] },
  steps: { steps: [{ owner: "you", program: "comets", count: 2, title: "By hand", why: "w", action: "a", added: "2026-12-28" }, { owner: "you", program: "comets", count: 1, id: "passed", title: "dup" }] },
};
const items = buildItems(src, { now, verdictOf: (id) => (id === "mine" ? "artifact" : undefined) });
const ids = (f) => pick(items, { state: "all", program: "all", cam: "", days: 7, ...f }, now).map((i) => i.id).sort();

assert.deepEqual(ids({ state: "you" }), ["both", "ds-lead", "hand-By hand", "p-lead", "passed", "twocam"]);
assert.equal(total(pick(items, { state: "you", program: "all", days: 7 }, now)), 7);              // "By hand" counts twice
assert.deepEqual(ids({ state: "watch" }), ["ds-held", "early", "p-held", "pending"]);              // months old, still listed
assert.deepEqual(ids({ state: "filed" }), ["r1"]);
const rep = (x) => tone(report({ id: "r", camera: "SOHO C2", r: [7, 6], ...x }));                       // an endorsed report has its own color until it is confirmed
assert.equal(rep({ status: "submitted" }), "tone filed");
assert.equal(rep({ status: "endorsed", endorsed_by: ["A"] }), "tone filed endorsed");
assert.equal(rep({ status: "confirmed", endorsed_by: ["A"] }), "tone known");
assert.equal(items.find((i) => i.id === "r1").href, "report.html?id=r1");                           // our own page; it links to the official report
assert.deepEqual(ids({ state: "known" }), ["known"]);
assert.deepEqual(ids({ state: "out" }), ["faded", "mine", "weak"]);
assert.deepEqual(ids({ state: "out", days: 365 }), ["faded", "mine", "old", "p-double", "weak"]);
assert.deepEqual(ids({ state: "watch", program: "planets" }), ["p-held"]);
assert.equal(ids({ days: 365 }).length, items.length);                                             // "All" really is all of it
assert.equal(new Set(items.map((i) => i.id)).size, items.length);
assert.ok(pick(items, { state: "watch", program: "all", days: 7 }, now)[0].program === "comets");
assert.deepEqual(buildItems({}), []);
const B = (id, endorsed_at, status = "endorsed") => ({ id, status, endorsed_at }), today = Date.parse("2027-01-02T04:30:00Z");   // 11:30 PM Eastern on Jan 1
const R = [B("morning", "2027-01-01T06:54:24Z"), B("yesterday", "2027-01-01T04:59:00Z"), B("evening", "2027-01-02T01:00:00Z"), B("official", "2027-01-01T12:00:00Z", "confirmed"), B("undated")];
assert.deepEqual(breaking(R, today).map((r) => r.id), ["evening", "morning"]);
assert.deepEqual(breaking(R, today + 36e5), []);                                                   // the day is over
console.log("dashboard list: ok");
