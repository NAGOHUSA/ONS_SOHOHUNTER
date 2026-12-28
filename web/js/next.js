// The work list for all three searches (data/next_steps.json, from scripts/next_steps.py), color coded:
//   red = look now, amber = to do, blue = the software is on it, violet = waiting on the experts, green = nothing to do.
// The color is always named in words too. On every page it puts the number of things to do in the menu.
import { dataUrl, fmtAge } from "./data.js";

const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const LANES = [["you", "Needs you", "Nothing to do right now."], ["auto", "The software is on it", "Nothing is waiting for a second check."], ["others", "Waiting on the experts", "No reports are waiting."]];
const PROGRAM = { comets: "Comets", deepsky: "Deep sky", planets: "Planets" };
const kind = (s) => (s.owner !== "you" ? s.owner : s.id ? "now" : "todo");            // a fresh lead goes stale, other work can wait
const LABEL = { now: "Look now", todo: "To do", auto: "No action", others: "Waiting" };
const get = async (p) => { try { const r = await fetch(dataUrl(p), { cache: "no-cache" }); return r.ok ? await r.json() : null; } catch { return null; } };

const step = (s) => {
  const out = /^https:/.test(s.link || ""), tag = s.link ? "a" : "div", k = kind(s);
  return `<${tag} class="step ${k}"${s.link ? ` href="${esc(s.link)}"${out ? ' target="_blank" rel="noopener"' : ""}` : ""}>
    <span class="top1"><i class="flag">${LABEL[k]}</i><small>${PROGRAM[s.program] || ""}${s.last ? ` · last seen ${esc(s.last.slice(0, 16).replace("T", " "))} UT` : ""}</small></span>
    <b>${esc(s.title)}</b><p class="why">${esc(s.why)}</p><p>${esc(s.action)}</p></${tag}>`;
};

// Name, last scan, hours until it counts as late / stopped.
async function scans() {
  const [c, d, p] = await Promise.all([get("status.json"), get("deepsky/status.json"), get("planets/status.json")]);
  return [["Comets", c?.generated_at, 3, 9], ["Deep sky", d?.generated_at, 7, 24], ["Planets", p?.last_scan, 10, 24]].map(([n, t, late, stop]) => {
    const m = t ? (Date.now() - Date.parse(t)) / 6e4 : null, lv = m == null || m > stop * 60 ? "down" : m > late * 60 ? "warn" : "ok";
    return `<span class="scan" data-level="${lv}"><i></i>${n}: ${m == null ? "no data" : `scanned ${fmtAge(m)} ago`}${lv === "warn" ? ", running late" : lv === "down" ? ", stopped" : ""}</span>`;
  }).join("");
}

async function show() {
  const d = await get("next_steps.json");
  if (!d) return;
  const n = d.totals.you, urgent = d.steps.some((s) => kind(s) === "now"), menu = document.querySelector('.sitenav a[href="detections.html"]');
  if (menu) {
    menu.querySelector(".todo-n")?.remove();
    if (n) menu.insertAdjacentHTML("beforeend", ` <i class="todo-n${urgent ? " now" : ""}" aria-label="${n} to do">${n}</i>`);
  }
  const box = document.getElementById("next");
  if (!box) return;
  box.dataset.state = urgent ? "now" : n ? "todo" : "clear";
  document.getElementById("nextSum").innerHTML = `<b>${n ? `${n} ${n === 1 ? "thing needs" : "things need"} you` : "All clear. Nothing needs you right now."}</b>${d.faded ? ` <span>${d.faded} faint ${d.faded === 1 ? "path" : "paths"} faded out and ${d.faded === 1 ? "was" : "were"} closed.</span>` : ""}`;
  document.getElementById("lanes").innerHTML = LANES.map(([k, name, none]) => {
    const S = d.steps.filter((s) => s.owner === k);
    return `<div class="${k}${S.length ? "" : " none"}"><h4>${name} <b>${d.totals[k]}</b></h4>${S.map(step).join("") || `<div class="step ${k === "you" ? "clear" : ""}">${none}</div>`}</div>`;
  }).join("");
  box.hidden = false;
  document.getElementById("scans").innerHTML = await scans();
}
show();
setInterval(() => { if (!document.hidden) show(); }, 6e5);
