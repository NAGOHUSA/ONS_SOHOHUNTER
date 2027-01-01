// "Breaking news" on the Overview pages: comet reports that another hunter endorsed today (Greg, 2027-01-01).
// Drops out by itself at midnight Eastern; the report then stays in the normal list.
import { breaking } from "./items.js";

const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const names = (L) => (L.length > 1 ? `${L.slice(0, -1).join(", ")} and ${L.at(-1)}` : L[0] || "another comet hunter");
const day = (iso) => new Date(iso).toLocaleDateString("en-US", { timeZone: "UTC", month: "long", day: "numeric", year: "numeric" });

export function showBreaking(el, reports) {
  const L = breaking(reports);
  el.hidden = !L.length;
  el.innerHTML = !L.length ? "" : `<h2 id="brkT"><i>Breaking news</i> ${L.length === 1 ? "A comet report was endorsed today" : `${L.length} comet reports were endorsed today`}</h2>
    <div class="grid">${L.map((r) => `<a class="det tone filed endorsed" href="report.html?id=${encodeURIComponent(r.id)}"><span class="dot"><img src="${esc(r.image)}" alt="" width="84" height="84"></span><span class="txt"><span class="l1"><b>Possible ${esc(r.group && r.group !== "Non-Group" ? `${r.group} ` : "")}comet</b></span><span class="l2">${esc(r.camera)} pictures of ${day(r.first)}</span><span class="l3">Endorsed by ${esc(names(r.endorsed_by || []))}</span></span></a>`).join("")}</div>
    <p class="muted">An endorsement means another comet hunter agrees it looks like a comet. The experts at the Sungrazer Project still have to confirm it.</p>`;
}
