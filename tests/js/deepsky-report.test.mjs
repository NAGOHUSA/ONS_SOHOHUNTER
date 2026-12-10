// node tests/js/deepsky-report.test.mjs  (run in CI; no dependencies)
import assert from "node:assert/strict";
import { buildAdes, buildMpc, mpc80, mpcDate, sexa, pmReport } from "../../web/js/deepsky-report.js";

// MJD 60232.520127 = 2023-10-15 12:29:00 UT
assert.equal(mpcDate(60232.520127), "2023 10 15.52013");
assert.equal(mpcDate(60233.9999999), "2023 10 17.00000");          // rounding carries into the next day
assert.deepEqual(sexa(150.0, 2.0), { ra: "10 00 00.00", dec: "+02 00 00.0" });
assert.deepEqual(sexa(359.99999999, -0.00001), { ra: "00 00 00.00", dec: "-00 00 00.0" });
assert.equal(sexa(133.7955891, -7.2450232).dec, "-07 14 42.1");

const obs = { mjd: 60232.520127, ra: 150.123456, dec: -2.5, mag: 19.43, band: "zr" };
const [l] = mpc80(obs, { desig: "ONS1A2B", discovery: true, code: "I41" });
assert.equal(l.length, 80);
assert.equal(l.slice(5, 12), "ONS1A2B");
assert.equal(l[12], "*");
assert.equal(l[14], "C");
assert.equal(l.slice(15, 32), "2023 10 15.52013 ");
assert.equal(l.slice(32, 44), "10 00 29.63 ");
assert.equal(l.slice(44, 56), "-02 30 00.0 ");
assert.equal(l.slice(65, 70), "19.4 ");
assert.equal(l[70], "r");
assert.equal(l.slice(77, 80), "I41");

// space-based (WISE C51): S + s lines
const sat = mpc80({ ...obs, band: "W2", sc_pos_km: [-5634.1234, 2345.5, 4567.25] }, { desig: "ONS0001", code: "C51" });
assert.equal(sat.length, 2);
assert.equal(sat[0][14], "S");
assert.equal(sat[0][70], " ");                                      // no one-letter MPC band for W2
assert.equal(sat[1].length, 80);
assert.equal(sat[1][14], "s");
assert.equal(sat[1][32], "1");
assert.equal(sat[1].slice(34, 45), "- 5634.1234");
assert.equal(sat[1].slice(46, 57), "+ 2345.5000");
assert.equal(sat[1].slice(58, 69), "+ 4567.2500");
assert.equal(sat[1].slice(77, 80), "C51");

const cand = {
  id: "ds-ztf-abc123def0", archive: "ZTF", obs_code: "I41", regime: "fast",
  motion: { mu_ra: 30, mu_dec: 25, rate: 39, unit: "arcsec/h", pa: 50 },
  epochs: [0, 1, 2].map((i) => ({ mjd: 60233.5 + i * 0.02, iso: "2023-10-15T12:00:00Z", ra: 150 + i * 0.0001, dec: 2, snr: 12, sigma_arcsec: 0.2, mags: { zr: 19.2 }, band: "zr" })),
  vetting_log: ["JPL SB-Ident: none"],
};
const mpc = buildMpc(cand, { desig: "ONS0001", discovery: true }).split("\n");
assert.equal(mpc.length, 3);
assert.ok(mpc.every((x) => x.length === 80));
assert.equal(mpc.filter((x) => x[12] === "*").length, 1);
const ades = buildAdes(cand, { desig: "ONS0001", measurer: "A. Observer", astCat: "Gaia2" }).split("\n");
assert.equal(ades[0], "# version=2017");
assert.ok(ades.includes("! mpcCode I41"));
const hdr = ades.find((x) => x.startsWith("trkSub"));
assert.ok(hdr && hdr.split("|").map((s) => s.trim()).join(",") === "trkSub,mode,stn,obsTime,ra,dec,rmsRA,rmsDec,astCat,mag,band,remarks");
assert.ok(ades.at(-1).includes("2023-10-16T12:57:36.00Z"));
assert.ok(pmReport({ ...cand, regime: "slow", colour: { "W1-W2": 3 } }).includes("W1-W2 = 3"));
console.log("deepsky-report: all assertions passed");
