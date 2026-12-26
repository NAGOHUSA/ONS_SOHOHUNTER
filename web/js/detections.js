// All cameras on one page. Reads data/detections.json (hunter/triage.py); opening a card goes to the workbench.
import { CONFIG } from "../config.js";
import { dataUrl, fmtAge, hhmm, loadDetections, loadReviews, loadStatus } from "./data.js";
import { ReviewStore } from "./reviews.js";

const $ = (s, el = document) => el.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const CAMS = [["C2", "SOHO C2", "2–6 R☉"], ["C3", "SOHO C3", "4–30 R☉"], ["CCOR1", "CCOR-1", "5–20 R☉"], ["CCOR2", "CCOR-2", "6–21 R☉"]];
const camName = Object.fromEntries(CAMS.map(([k, n]) => [k, n]));
const PAGE = 48, KEY = "ons-hunter-all-v1";

const reviews = new ReviewStore();
const S = { data: null, status: null, days: 7, off: new Set(), shown: PAGE };
try { const p = JSON.parse(localStorage.getItem(KEY)) || {}; S.days = p.days || 7; S.off = new Set(p.off || []); } catch { /* private mode */ }
const remember = () => { try { localStorage.setItem(KEY, JSON.stringify({ days: S.days, off: [...S.off] })); } catch { /* private mode */ } };

const date = (iso) => new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" });
const plural = (n, one, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`;
const sectionOf = (d) => {
  if (d.class !== "candidate") return "reported";
  const v = reviews.get(d.id)?.status;
  if (v === "artifact" || v === "duplicate") return "marked";
  return d.look || v === "confirmed" || v === "probable" ? "look" : "unlikely";
};

function card(d, section) {
  const a = document.createElement("a");
  a.className = `det ${section}`;
  a.href = `./#inst=${encodeURIComponent(d.instrument)}&id=${encodeURIComponent(d.id)}&run=${encodeURIComponent(d.run)}`;
  const v = reviews.get(d.id)?.status;
  const tags = [d.method === "stacked" || d.stacked ? `<span class="tag stacked" title="Found by adding frames along a comet path">stacked ${d.stacked.sigma}σ</span>` : "",
    d.early ? `<span class="tag early" title="Same faint path in several hourly runs, still too weak to report">early watch</span>` : "",
    d.group ? `<span class="tag">${esc(d.group)}-like</span>` : "", v ? `<span class="tag ${esc(v)}">${esc(v)}</span>` : ""].join("");
  const note = section === "reported"
    ? (d.same_as ? `Same comet as the one reported from ${esc(camName[d.same_as.instrument])}`
      : d.match?.kind === "report" ? "Filed with the Sungrazer Project" : `Known object: ${esc(d.match?.name)}`)
    : section === "unlikely" || section === "marked" ? esc(d.why.slice(0, 2).join("; ")) : `Seen in ${d.n} frames, closing in on the Sun${d.same_as ? `. Also seen by ${esc(camName[d.same_as.instrument])}` : ""}. ${d.followup?.state === "passed" ? `Passed the follow-up scan (${esc(d.followup.sigma)}σ over ${esc(d.followup.usable)} frames)` : "Follow-up scan still to come"}`;
  const badge = d.class === "reported" ? ["rep", "✓ Reported"] : d.class === "known" ? ["rep", "✓ Known"] : section === "look" ? ["new", "Not reported"] : null;
  a.innerHTML = `<span class="pic"><span class="dot"${d.strip ? ` style="background-image:url('${esc(dataUrl(`strips/${d.strip}`))}')"` : ""}></span>${badge ? `<span class="badge ${badge[0]}">${badge[1]}</span>` : ""}</span>
    <span class="txt"><span class="l1"><b>${esc(camName[d.instrument] || d.instrument)}</b> ${tags}<span class="sc" title="Pipeline score out of 100">${Math.round(d.score)}</span></span>
    <span class="l2">${esc(date(d.first))}, ${esc(hhmm(d.first))}–${esc(hhmm(d.last))} UT</span>
    <span class="l2">${d.r[0].toFixed(1)} → ${d.r[1].toFixed(1)} R☉ · ${d.speed.toFixed(1)} px/h</span>
    <span class="l3">${note}</span></span>`;
  return a;
}

function fill(name, items, empty) {
  const sec = $(`#sec-${name}`);
  $("h2 b", sec).textContent = items.length;
  const show = name === "unlikely" ? items.slice(0, S.shown) : items;
  $(".grid", sec).replaceChildren(...show.map((d) => card(d, name)));
  if (!items.length && empty) $(".grid", sec).innerHTML = `<div class="empty">${empty}</div>`;
}

function render() {
  if (!S.data) return;
  const since = Date.now() - S.days * 864e5;
  const inRange = S.data.detections.filter((d) => Date.parse(d.last) >= since);
  const on = inRange.filter((d) => !S.off.has(d.instrument));
  const by = { look: [], reported: [], marked: [], unlikely: [] };
  on.forEach((d) => by[sectionOf(d)].push(d));
  by.look.sort((a, b) => b.score - a.score || b.last.localeCompare(a.last));
  const span = S.days === 1 ? "the last 24 hours" : `the last ${S.days} days`;
  $("#headline").textContent = by.look.length ? `${plural(by.look.length, "detection")} worth a look in ${span}` : `Nothing new worth a look in ${span}`;
  fill("look", by.look, "Nothing here right now. That is normal: most days bring no new comet these cameras' software can catch.");
  fill("reported", by.reported, "None in this time range.");
  fill("marked", by.marked); $("#sec-marked").hidden = !by.marked.length;
  fill("unlikely", by.unlikely, "None in this time range.");
  const why = {};
  by.unlikely.forEach((d) => d.why.forEach((w) => { const k = w.replace(/^seen in only \d+ frames$/, "seen in too few frames"); why[k] = (why[k] || 0) + 1; }));
  $("#whySummary").textContent = Object.entries(why).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([w, n]) => `${w} (${n})`).join(" · ");
  const left = by.unlikely.length - S.shown;
  $("#more").hidden = left <= 0; $("#more").textContent = `Show ${Math.min(left, PAGE)} more of ${left}`;
  document.querySelectorAll("#rangeSeg button").forEach((b) => b.classList.toggle("on", +b.dataset.days === S.days));

  $("#cams").replaceChildren(...CAMS.map(([k, name, field]) => {
    const st = S.status?.instruments?.[k], b = document.createElement("button");
    const mine = inRange.filter((d) => d.instrument === k), look = mine.filter((d) => sectionOf(d) === "look").length;
    const age = st?.last_frame ? (Date.now() - Date.parse(st.last_frame)) / 60000 : null;
    b.className = "cam"; b.setAttribute("aria-pressed", String(!S.off.has(k)));
    b.dataset.level = st?.ok ? "ok" : "warn";
    b.title = st?.error || "";
    b.innerHTML = `<span class="n"><i></i><b>${name}</b><small>${field}</small></span>
      <span class="c">${look ? `<strong>${look}</strong> worth a look` : "nothing to check"} · ${mine.length} in all</span>
      <span class="s">${st?.ok ? `newest frame ${fmtAge(age)} old` : "not enough new frames from NASA right now".replace("NASA", k.startsWith("CCOR") ? "NOAA" : "NASA")}</span>`;
    b.onclick = () => { if (S.off.has(k)) S.off.delete(k); else S.off.add(k); remember(); render(); };
    return b;
  }));
  const run = (Date.now() - Date.parse(S.data.generated_at)) / 60000, u = $("#updated");
  u.dataset.level = run > 9 * 60 ? "down" : "ok"; $("span", u).textContent = `Updated ${fmtAge(run)} ago`;
}

async function refresh() {
  const [data, status, pub] = await Promise.all([loadDetections(), loadStatus().catch(() => null), loadReviews()]);
  S.data = data; S.status = status; reviews.setPublished(pub.reviews); render();
}

$("#rangeSeg").addEventListener("click", (e) => { const d = +e.target.dataset?.days; if (d) { S.days = d; S.shown = PAGE; remember(); render(); } });
$("#more").addEventListener("click", () => { S.shown += PAGE; render(); });
window.addEventListener("pageshow", (e) => { if (e.persisted) { reviews.reload(); render(); } });       // back from the workbench with a new verdict
refresh().catch((e) => { $("#headline").textContent = "The detections list could not be loaded"; $("#updated").dataset.level = "down"; $("#updated span").textContent = e.message; });
setInterval(() => { if (!document.hidden) refresh().catch(() => {}); }, Math.max(CONFIG.refreshMinutes, 2) * 60e3);
