// Static data access: status, index, reports, sweeps. No Firebase here.
import { CONFIG } from "../config.js";

const base = CONFIG.dataBase.endsWith("/") ? CONFIG.dataBase : CONFIG.dataBase + "/";
export const dataUrl = (rel) => (/^https?:/.test(rel) ? rel : base + rel);

async function getJson(rel, { fresh = false, timeoutMs = 20000 } = {}) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    // "no-cache" revalidates with the server (cheap 304s); immutable reports use the default cache.
    const res = await fetch(dataUrl(rel), { cache: fresh ? "no-cache" : "default", signal: ctl.signal });
    if (res.status === 401) location.reload();      // session ended: the server now answers with the sign-in page
    if (!res.ok) throw new Error(`${rel}: HTTP ${res.status}`);
    return await res.json();
  } catch (e) {
    throw new Error(e.name === "AbortError" ? `${rel}: timed out` : e.message);
  } finally {
    clearTimeout(timer);
  }
}

export const loadStatus = () => getJson("status.json", { fresh: true });
export const loadIndex = () => getJson("index.json", { fresh: true });
export const loadReport = (rel) => getJson(rel);
export const loadSweep = (rel) => getJson(rel, { fresh: true });
export const loadDetections = () => getJson("detections.json", { fresh: true });
export const loadReviews = () => getJson("reviews.json", { fresh: true }).catch(() => ({ reviews: {} }));

/** Age of the newest frame in minutes, and a plain-language health verdict. */
/** Which level the server gave this visitor: admin, full, free or out. Opened without the server (local demo) everything shows. */
export const LEVEL = document.body.dataset.level || "admin";
export const OWNER = LEVEL === "admin";
/** The status light, the same words on every tool page. ages in minutes. */
export function pill(age, late, stop, detail = "", problem = "") {
  const h = document.querySelector("#health"); if (!h) return;
  const lv = age == null || age > stop ? "down" : problem || age > late ? "warn" : "ok";
  h.dataset.level = lv; h.title = detail;
  h.querySelector("#healthText").textContent = age == null ? "No data yet" : age > stop ? `Scans stopped, last ${fmtAge(age)} ago` : problem || `Last scan ${fmtAge(age)} ago${lv === "warn" ? ", running late" : ""}`;
}
export function health(status) {
  if (!status) return { level: "down", text: "No status file", detail: "The pipeline has not published yet." };
  const now = Date.now();
  const insts = Object.entries(status.instruments || {});
  const ages = insts.filter(([, v]) => v.last_frame).map(([, v]) => (now - Date.parse(v.last_frame)) / 60000);
  const runAge = (now - Date.parse(status.generated_at)) / 60000;
  const failed = insts.filter(([, v]) => !v.ok).map(([k]) => k);
  if (!ages.length) return { level: "down", text: "No frames", detail: insts.map(([k, v]) => `${k}: ${v.error || "no data"}`).join(" · ") };
  const newest = Math.min(...ages);
  if (runAge > 9 * 60) return { level: "down", text: "Pipeline stalled", detail: `Last run ${fmtAge(runAge)} ago. Check the Actions tab.` };
  if (failed.length) return { level: "warn", text: `${failed.join(", ")} degraded`, detail: failed.map((k) => `${k}: ${status.instruments[k].error}`).join(" · ") };
  if (newest > 6 * 60) return { level: "warn", text: "Feed delayed", detail: `Newest frame is ${fmtAge(newest)} old (upstream gap).` };
  return { level: "ok", text: "Live", detail: `Newest frame ${fmtAge(newest)} old · last run ${fmtAge(runAge)} ago` };
}

export function fmtAge(min) {
  if (min < 90) return `${Math.round(min)} min`;
  if (min < 48 * 60) return `${(min / 60).toFixed(1)} h`;
  return `${Math.round(min / 1440)} d`;
}

export const fmtTime = (iso) => (iso ? iso.replace("T", " ").replace(":00Z", " UT").replace("Z", " UT") : "—");
export const hhmm = (iso) => iso.slice(11, 16);
