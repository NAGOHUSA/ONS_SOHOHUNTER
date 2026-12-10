// Astrometric report formatting for deep-sky candidates: MPC 80-column (with the satellite
// second line for space-based observatories) and ADES PSV. Pure functions, no DOM, so they are
// unit-tested in CI with node (tests/js/deepsky-report.test.mjs).

const pad = (s, n) => String(s).padEnd(n).slice(0, n);
const lpad = (s, n) => String(s).padStart(n).slice(-n);

export const ARCHIVE_INFO = {
  ZTF: { code: "I41", observers: "Zwicky Transient Facility", telescope: { aperture: 1.2, design: "Schmidt", detector: "CCD" } },
  PS1: { code: "F51", observers: "Pan-STARRS1 Science Consortium", telescope: { aperture: 1.8, design: "Reflector", detector: "CCD" } },
  NEOWISE: { code: "C51", observers: "WISE / NEOWISE", telescope: { aperture: 0.4, design: "Reflector", detector: "CMO" } },
};

/** MPC band letter for an archive band ("" when there is no standard one-letter code). */
export function mpcBand(band) {
  const b = String(band || "");
  if (/^z?([grizy])$/.test(b)) return b.slice(-1);
  return "";
}

export function mjdToDate(mjd) {
  return new Date(Date.UTC(1858, 10, 17) + mjd * 86400000);
}

/** "YYYY MM DD.ddddd" (16 chars) */
export function mpcDate(mjd, decimals = 5) {
  const d = mjdToDate(mjd);
  const day0 = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate());
  let frac = (d.getTime() - day0) / 86400000;
  let y = d.getUTCFullYear(), m = d.getUTCMonth() + 1, dd = d.getUTCDate();
  let fs = (dd + frac).toFixed(decimals);
  if (Number(fs) >= dd + 1) {                                 // rounding rolled into the next day
    const n = new Date(day0 + 86400000);
    y = n.getUTCFullYear(); m = n.getUTCMonth() + 1; dd = n.getUTCDate(); fs = dd.toFixed(decimals);
  }
  return `${y} ${String(m).padStart(2, "0")} ${fs.padStart(3 + decimals, "0")}`;
}

/** RA "HH MM SS.ss" and Dec "sDD MM SS.s" with carry handled. */
export function sexa(raDeg, decDeg) {
  let cs = Math.round((((raDeg % 360) + 360) % 360) / 15 * 3600 * 100);   // hundredths of a second
  cs %= 24 * 3600 * 100;
  const h = Math.floor(cs / 360000), mi = Math.floor((cs % 360000) / 6000), s = (cs % 6000) / 100;
  const ra = `${String(h).padStart(2, "0")} ${String(mi).padStart(2, "0")} ${s.toFixed(2).padStart(5, "0")}`;
  const sign = decDeg < 0 ? "-" : "+";
  let ds = Math.round(Math.abs(decDeg) * 3600 * 10);                      // tenths of an arcsec
  const d = Math.floor(ds / 36000), dm = Math.floor((ds % 36000) / 600), dsec = (ds % 600) / 10;
  const dec = `${sign}${String(d).padStart(2, "0")} ${String(dm).padStart(2, "0")} ${dsec.toFixed(1).padStart(4, "0")}`;
  return { ra, dec };
}

/**
 * One observation (plus the satellite line for C51) in MPC 80-column format.
 * cols 1-5 blank | 6-12 temporary designation | 13 discovery * | 14 note 1 | 15 note 2 (C = CCD, S = satellite)
 * 16-32 date | 33-44 RA | 45-56 Dec | 57-65 blank | 66-70 mag | 71 band | 72-77 blank | 78-80 code
 */
export function mpc80(obs, { desig, discovery = false, code }) {
  const sat = Array.isArray(obs.sc_pos_km);
  const { ra, dec } = sexa(obs.ra, obs.dec);
  const mag = obs.mag != null && isFinite(obs.mag) ? obs.mag.toFixed(1) : "";
  const head = "     " + pad(desig, 7) + (discovery ? "*" : " ") + " ";
  const line = head + (sat ? "S" : "C") + pad(mpcDate(obs.mjd), 17) + pad(ra, 12) + pad(dec, 12) + " ".repeat(9)
    + pad(mag, 5) + pad(mag ? mpcBand(obs.band) : "", 1) + " ".repeat(6) + pad(code, 3);
  if (!sat) return [line];
  const xyz = obs.sc_pos_km.map((v) => (v < 0 ? "-" : "+") + lpad(Math.abs(v).toFixed(4), 10));
  const second = "     " + pad(desig, 7) + "  s" + pad(mpcDate(obs.mjd), 17) + "1 " + xyz[0] + " " + xyz[1] + " " + xyz[2]
    + " ".repeat(8) + pad(code, 3);
  return [line, second];
}

export function bestMag(e) {
  const m = e.mags || {};
  const keys = Object.keys(m).filter((k) => !k.endsWith("_limit"));
  if (!keys.length) return { mag: null, band: e.band };
  const pref = ["r", "zr", "g", "zg", "i", "zi", "W2", "W1", "z", "y"].find((k) => keys.includes(k)) || keys[0];
  return { mag: m[pref], band: pref };
}

export function buildMpc(c, { desig, discovery, maxObs = 12 }) {
  const code = c.obs_code || (ARCHIVE_INFO[c.archive] || {}).code || "500";
  const lines = [];
  for (const e of c.epochs.slice(0, maxObs)) {
    const { mag, band } = bestMag(e);
    lines.push(...mpc80({ ...e, mag, band }, { desig, discovery: discovery && lines.length === 0, code }));
  }
  return lines.join("\n");
}

const PSV = (cols, widths) => cols.map((c, i) => String(c).padEnd(widths[i])).join("|");

export function buildAdes(c, { desig, submitter, measurer, astCat = "Gaia2" }) {
  const info = ARCHIVE_INFO[c.archive] || { code: c.obs_code, observers: c.archive, telescope: null };
  const code = c.obs_code || info.code;
  const space = c.epochs.some((e) => Array.isArray(e.sc_pos_km));
  const head = ["# version=2017", "# observatory", `! mpcCode ${code}`, "# submitter", `! name ${submitter || measurer || "UNKNOWN"}`,
    "# observers", `! name ${info.observers}`, "# measurers", `! name ${measurer || submitter || "UNKNOWN"}`];
  if (info.telescope) head.push("# telescope", `! aperture ${info.telescope.aperture}`, `! design ${info.telescope.design}`, `! detector ${info.telescope.detector}`);
  head.push(`# comment`, `! line Archival ${c.archive} imagery re-measured on a common WCS grid (ONS Deep-Sky Blink ${c.id}).`);
  const cols = ["trkSub", "mode", "stn", "obsTime", "ra", "dec", "rmsRA", "rmsDec", "astCat", "mag", "band", "remarks"];
  if (space) cols.push("sys", "ctr", "pos1", "pos2", "pos3");
  const rows = c.epochs.map((e) => {
    const { mag, band } = bestMag(e);
    const t = mjdToDate(e.mjd).toISOString().replace(/\.(\d{3})Z$/, (m, ms) => `.${ms.slice(0, 2)}Z`);
    const r = [desig, "CCD", code, t, e.ra.toFixed(6), e.dec.toFixed(6), (e.sigma_arcsec || 0.5).toFixed(3),
      (e.sigma_arcsec || 0.5).toFixed(3), astCat, mag != null ? mag.toFixed(2) : "", mag != null ? adesBand(band) : "", `snr ${e.snr}`];
    if (space) {
      const p = e.sc_pos_km || ["", "", ""];
      r.push("ICRF_KM", "399", ...p.map((v) => (v === "" ? "" : Number(v).toFixed(3))));
    }
    return r;
  });
  const widths = cols.map((c, i) => Math.max(c.length, ...rows.map((r) => String(r[i]).length)));
  return [...head, PSV(cols, widths), ...rows.map((r) => PSV(r, widths))].join("\n");
}

export function adesBand(b) {
  if (/^z?[gri]$/.test(b)) return b.slice(-1);
  if (/^[zy]$/.test(b)) return b;
  return b;            // W1 / W2 are passed through; check the ADES band list before sending
}

/** Plain-text proper-motion summary for slow (arcsec/yr) candidates: Backyard Worlds / follow-up. */
export function pmReport(c) {
  const e0 = c.epochs[0], e1 = c.epochs[c.epochs.length - 1];
  const { ra, dec } = sexa(e0.ra, e0.dec);
  const m = c.motion || {};
  const lines = [
    `Candidate ${c.id} (${c.archive}, ${c.epochs.length} epochs ${e0.iso.slice(0, 10)} → ${e1.iso.slice(0, 10)})`,
    `Position at ${e0.iso.slice(0, 10)}: RA ${ra}  Dec ${dec}  (${e0.ra.toFixed(5)}, ${e0.dec.toFixed(5)})`,
    `Proper motion: mu_RA* ${m.mu_ra} "/yr, mu_Dec ${m.mu_dec} "/yr (total ${m.rate} "/yr, PA ${m.pa} deg), fit rms ${m.fit_rms_arcsec}"`,
    c.colour ? `Colour: ${Object.entries(c.colour).map(([k, v]) => `${k} = ${v}`).join(", ")}` : "Colour: n/a",
    "Epochs (ISO, RA, Dec, S/N, mags):",
    ...c.epochs.map((e) => `  ${e.iso}  ${e.ra.toFixed(6)}  ${e.dec.toFixed(6)}  ${e.snr}  ${JSON.stringify(e.mags || {})}`),
    "Checks: " + (c.vetting_log || []).join(" | "),
  ];
  return lines.join("\n");
}
