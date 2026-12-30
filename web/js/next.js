// On the owner's tool pages: the number of things to do, in the menu (data/next_steps.json, from scripts/next_steps.py).
// Red = a fresh lead, look now. Amber = other work. The dashboard counts for itself (js/detections.js).
import { OWNER, dataUrl, fmtAge } from "./data.js";
import { ReviewStore } from "./reviews.js";

const get = async (p) => { try { const r = await fetch(dataUrl(p), { cache: "no-cache" }); return r.ok ? await r.json() : null; } catch { return null; } };

/** Marks made in this browser on the deep-sky page. */
export const skyVerdicts = () => { try { return JSON.parse(localStorage.getItem("ons-deepsky-reviews-v1")) || {}; } catch { return {}; } };

export function badge(n, urgent) {
  const menu = document.querySelector('.sitenav a[href="detections.html"]');
  if (!menu) return;
  menu.querySelector(".todo-n")?.remove();
  if (n) menu.insertAdjacentHTML("beforeend", ` <i class="todo-n${urgent ? " now" : ""}" aria-label="${n} to do">${n}</i>`);
}

/** When each search last ran. Name, last scan, hours until it counts as late / stopped. */
export async function scans(cometStatus) {
  const [c, d, p] = await Promise.all([cometStatus || get("status.json"), get("deepsky/status.json"), get("planets/status.json")]);
  const line = [["Comets", c?.generated_at, 3, 9], ["Planets", p?.last_scan, 10, 24], ["Deep sky", d?.generated_at, 7, 24]].map(([n, t, late, stop]) => {
    const m = t ? (Date.now() - Date.parse(t)) / 6e4 : null, lv = m == null || m > stop * 60 ? "down" : m > late * 60 ? "warn" : "ok";
    return `<span class="scan" data-level="${lv}"><i></i>${n} ${m == null ? "no data" : `${fmtAge(m)} ago`}${lv === "warn" ? ", running late" : lv === "down" ? ", stopped" : ""}</span>`;
  });
  const quiet = Object.entries(c?.instruments || {}).filter(([, v]) => !v.ok).map(([k]) => k.replace("CCOR", "CCOR-"));
  if (quiet.length) line.push(`<span class="scan" data-level="warn"><i></i>No new pictures from ${quiet.join(", ")}</span>`);
  return line.join("");
}

async function show() {
  const d = await get("next_steps.json");
  if (!d) return;
  const mine = new ReviewStore(), sky = skyVerdicts();
  const open = d.steps.filter((s) => s.owner === "you" && !["artifact", "duplicate"].includes(mine.get(s.id)?.status) && !["artifact", "known", "submitted"].includes(sky[s.id]?.status));
  badge(open.reduce((n, s) => n + s.count, 0), open.some((s) => s.id));
}
if (OWNER && !document.getElementById("board")) { show(); setInterval(() => { if (!document.hidden) show(); }, 6e5); }
