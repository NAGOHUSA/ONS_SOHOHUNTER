// Team up: who may be shared, and that the first e-mail never gives the star away.
import assert from "node:assert/strict";
import { choices, letters, nextDips, partners, stage, timing } from "../../web/js/teamup.js";
const ok = { strong: [true, ""], on_star: [true, ""], again: [false, "one month"] };
const it = (id, cls, x = {}) => ({ id, class: cls, star: { tic: 987654321, ra: 123.45678, dec: -7.65432, tmag: 9.85, teff: 6047, rad: 1.84 }, period: 3.42802, t0: 4050.5, sector: 97, dur_h: 3.2, depth_ppm: 7649, snr: 61.8, dips: 5, rp: 17.5, nasa: true, checks: ok, months: null, ...x });
assert.equal(stage(it("a", "lead")), "lead"); assert.equal(stage(it("b", "held")), "held");
assert.equal(stage(it("c", "held", { rp: null })), null); assert.equal(stage(it("d", "held", { checks: { ...ok, on_star: [false, ""] } })), null); assert.equal(stage(it("e", "planet")), null);
assert.deepEqual(choices([it("b", "held"), it("p", "planet"), it("a", "lead")]).map((i) => i.id), ["a", "b"]);
assert.deepEqual(partners(it("a", "lead")).map((p) => p.id), ["aavso", "hotjup", "pht"]);
assert.deepEqual(partners(it("a", "lead", { rp: 3 })).map((p) => p.id), ["aavso", "pht"]);
const later = it("a", "lead", { months: { ok: 1, tested: [{ sector: 109, ok: true, n: 6, snr: 60, t0: 4350.25, period: 3.4281 }] } });
assert.equal(timing(later).sector, 109);
const D = nextDips(later, Date.parse("2026-12-28T00:00:00Z"));
assert.ok(D[0].at >= Date.parse("2026-12-28T00:00:00Z") && Math.abs((D[1].at - D[0].at) / 864e5 - 3.4281) < 1e-3 && D[0].err < D[4].err);
for (const cls of ["lead", "held"]) for (const partner of partners(it("a", cls))) {
  const { first, second } = letters(it("a", cls), { name: "Pat Doe", partner, sha: "f00d" }), one = first.subject + first.body;
  assert.ok(!/987654321|TIC \d|123\.4|7\.65|3\.428|7,?649|9\.85/.test(one), "the first e-mail must not name the star or give exact numbers");
  assert.ok(/co-author/.test(one) && one.includes("Pat Doe") && !/undefined|NaN|null|\[your name\]/.test(one + second.body) && !/[\u2014\u2013]/.test(one + second.body));
  assert.ok(second.body.includes("987654321") && second.body.includes("f00d"));
  assert.equal(/only one month/.test(one), cls === "held");
}
console.log("team up: ok");
