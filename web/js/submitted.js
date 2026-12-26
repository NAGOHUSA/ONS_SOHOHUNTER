// "Submitted and watching": reports filed with the Sungrazer Project, read from submitted/reports.json.
// That file is edited by hand: add a report when it is filed, update its status, remove it if it is retracted.
const box = document.getElementById("submitted");
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const STATUS = { submitted: "Submitted", endorsed: "Endorsed", confirmed: "Confirmed" };
const day = (iso) => new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
const hhmm = (iso) => iso.slice(11, 16);

const row = (r) => `<article class="sub">
  <a class="sub-pic" href="${esc(r.track || r.image)}" target="_blank" rel="noopener" title="See the track on the full image"><img src="${esc(r.image)}" width="112" height="112" loading="lazy" alt="Stacked frames with the comet candidate as a faint dot in the center"></a>
  <div class="sub-txt">
    <div class="l1"><b>${esc(r.group ? `Potential ${r.group} comet` : "Potential comet")}</b> <span class="badge ${r.status === "confirmed" ? "rep" : "new"}">${esc(STATUS[r.status] || r.status)}</span></div>
    <div class="l2">${esc(r.camera)} · ${esc(day(r.first))}, ${esc(hhmm(r.first))}–${esc(hhmm(r.last))} UT · ${esc(r.frames)} frames</div>
    <div class="l2">${esc(r.r[0])} → ${esc(r.r[1])} R☉ · ${esc(r.speed)} px/h · stacked ${esc(r.sigma)}σ</div>
    <div class="l3">${r.status === "confirmed" ? "Confirmed by the Sungrazer Project." : `${r.endorsed_by?.length ? `Endorsed by ${esc(r.endorsed_by.join(", "))}. ` : ""}Awaiting confirmation. Status checked ${esc(day(r.checked))}.`}</div>
    <div class="sub-links"><a class="chip" href="${esc(r.url)}" target="_blank" rel="noopener">Official Sungrazer report</a>${r.track ? `<a class="chip" href="${esc(r.track)}" target="_blank" rel="noopener">See the track</a>` : ""}</div>
  </div></article>`;

if (box) {
  try {
    const res = await fetch("submitted/reports.json", { cache: "no-cache" });
    const { reports } = await res.json();
    if (res.ok && reports.length) { box.querySelector(".sub-list").innerHTML = reports.map(row).join(""); box.hidden = false; }
  } catch { /* the section stays hidden when the list cannot be read */ }
}
