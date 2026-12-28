// "What to check next": the work list for all three searches. Reads data/next_steps.json (scripts/next_steps.py).
import { dataUrl } from "./data.js";

const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const LANES = [["you", "Needs you"], ["auto", "With the software"], ["others", "Waiting on the experts"]];
const PROGRAM = { comets: "Comets", deepsky: "Deep sky", planets: "Planets" };

const step = (s) => {
  const out = /^https:/.test(s.link || ""), tag = s.link ? "a" : "div";
  return `<${tag} class="step"${s.link ? ` href="${esc(s.link)}"${out ? ' target="_blank" rel="noopener"' : ""}` : ""}><small>${PROGRAM[s.program] || ""}${s.last ? ` · last seen ${esc(s.last.slice(0, 16).replace("T", " "))} UT` : ""}</small>
    <b>${esc(s.title)}</b><p class="why">${esc(s.why)}</p><p>${esc(s.action)}</p></${tag}>`;
};

const box = document.getElementById("next");
if (box) {
  try {
    const res = await fetch(dataUrl("next_steps.json"), { cache: "no-cache" });
    if (res.ok) {
      const d = await res.json(), n = d.totals.you;
      document.getElementById("nextSum").textContent = `${n ? `${n} ${n === 1 ? "thing needs" : "things need"} a person.` : "Nothing needs a person right now."}${d.faded ? ` ${d.faded} faint ${d.faded === 1 ? "path" : "paths"} faded out and ${d.faded === 1 ? "was" : "were"} closed.` : ""}`;
      document.getElementById("lanes").innerHTML = LANES.map(([k, name]) => {
        const S = d.steps.filter((s) => s.owner === k);
        return `<div class="${k}"><h4>${name} <b>${d.totals[k]}</b></h4>${S.map(step).join("") || '<div class="step why">Nothing here right now.</div>'}</div>`;
      }).join("");
      box.hidden = false;
    }
  } catch { /* the section stays hidden until the first list is published */ }
}
