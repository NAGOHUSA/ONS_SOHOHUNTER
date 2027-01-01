// The dashboard: every detection from all three searches in one list (js/items.js sorts them).
// The chosen view is kept in the address (#watch/planets), so Back returns to it and it can be bookmarked.
import { CONFIG } from "../config.js";
import { OWNER, dataUrl, fmtAge, hhmm, loadDetections, loadReviews, loadStatus } from "./data.js";
import { ReviewStore, markName } from "./reviews.js";
import { CAMS, OPEN, buildItems, pick, tone, total } from "./items.js";
import { showBreaking } from "./breaking.js";
import { badge, scans, skyVerdicts } from "./next.js";

const $ = (s, el = document) => el.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const PAGE = 30, KEY = "ons-hunter-all-v2";
const STATES = [["you", OWNER ? "Needs you" : "Worth a look"], ["watch", "Watching"], ["filed", "Reported"], ["known", "Known"], ["out", "Ruled out"], ["all", "All"]];
const PROGRAMS = [["all", "Everything"], ["comets", "Comets"], ["planets", "Planets"], ["deepsky", "Deep sky"]];
const PROGRAM = Object.fromEntries(PROGRAMS), LABEL = Object.fromEntries(STATES);
const ABOUT = {
  you: "Passed every automatic check. A person has to look before anything is reported.",
  watch: "Pending. The software is still checking these or waiting for proof, so there is nothing to do yet.",
  filed: "Reports Greg has filed. Teal: another comet hunter has endorsed it. Violet: no endorsement yet. Open one for its time-lapse, checks and every position. None is a confirmed discovery until the experts say so.",
  known: "Real objects that are already on a list. Finding them again shows the search works.",
  out: "Did not hold up. The reason is on each card.",
  all: "Everything still open first, then the finished ones, newest first.",
};
const NONE = { you: "Nothing needs you right now. That is normal: new finds are rare.", watch: "Nothing is pending.", filed: "No reports are waiting." };

const reviews = new ReviewStore();
const S = { src: null, status: null, items: [], state: null, program: "all", cam: "", days: 7, shown: PAGE };
try { const p = JSON.parse(localStorage.getItem(KEY)) || {}; S.cam = p.cam in CAMS ? p.cam : ""; S.days = +p.days || 7; } catch { /* private mode */ }
const remember = () => { try { localStorage.setItem(KEY, JSON.stringify({ cam: S.cam, days: S.days })); } catch { /* private mode */ } };
function fromHash() {
  const [s, p] = location.hash.slice(1).split("/");
  if (s in ABOUT) S.state = s;
  S.program = PROGRAM[p] ? p : "all";
}

const day = (iso, year) => new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC", ...(year ? { year: "numeric" } : {}) });
const when = (i) => (i.first ? `${day(i.first, i.year)}, ${hhmm(i.first)}–${hhmm(i.last)} UT` : i.found ? `Found ${day(i.found)}` : "");

function picture(p) {
  if (!p) return "";
  if (p.kind === "img") return `style="background-image:url('${esc(p.src)}');background-size:cover;background-position:center"`;
  if (p.kind === "comet") return `style="background-image:url('${esc(dataUrl(p.src))}')"`;
  if (p.kind === "curve") return `data-curve="${esc(p.src)}"`;
  const k = 100 / p.cell, W = (p.n * (p.cell + p.gap) - p.gap) * k, x = p.i * (p.cell + p.gap) * k;      // one frame of the blink strip, in % of the tile
  return `style="background-image:url('${esc(dataUrl(p.src))}');background-size:${W}% auto;background-position:${W > 100 ? (x / (W - 100)) * 100 : 0}% 0"`;
}

function card(i) {
  const a = document.createElement(i.href ? "a" : "div");
  a.className = `det ${tone(i)}`;
  if (i.href) a.href = i.href;
  if (i.ext) { a.target = "_blank"; a.rel = "noopener"; }
  const tags = i.tags.map((t) => `<span class="tag">${esc(t)}</span>`).join("") + (i.verdict ? `<span class="tag ${esc(i.verdict)}">${esc(markName(i.verdict))}</span>` : "");
  a.innerHTML = `<span class="dot"><small>no picture</small><i ${picture(i.pic)}></i></span>
    <span class="txt"><span class="l0"><i class="flag">${i.fresh ? (OWNER ? "Look now" : LABEL.you) : i.state === "you" ? (OWNER ? "To do" : LABEL.you) : i.endorsed ? "Endorsed" : LABEL[i.state]}</i>${PROGRAM[i.program]}${i.score != null ? `<span class="sc" title="Score out of 100">${i.score}</span>` : ""}</span>
    <span class="l1"><b>${esc(i.title)}</b>${tags}</span>
    <span class="l2">${esc([when(i), i.line].filter(Boolean).join(" · "))}</span>
    <span class="l3">${esc(i.note)}</span></span>`;
  return a;
}

// A planet card shows its own averaged dip. The curve is only fetched when the card comes into view.
const curves = new Map();
const seen = new IntersectionObserver((E) => E.forEach(async (e) => {
  if (!e.isIntersecting) return;
  seen.unobserve(e.target);
  const rel = e.target.dataset.curve;
  if (!curves.has(rel)) curves.set(rel, fetch(dataUrl(rel)).then((r) => (r.ok ? r.json() : null)).then((c) => c?.fold || null).catch(() => null));
  const L = await curves.get(rel);
  if (!L?.length) return;
  const xs = L.map((p) => p[0]), ys = L.map((p) => p[1]), x0 = Math.min(...xs), y0 = Math.min(...ys), w = Math.max(...xs) - x0 || 1, h = Math.max(...ys) - y0 || 1;
  e.target.innerHTML = `<svg viewBox="0 0 100 100" aria-hidden="true"><path d="M${L.map(([x, y]) => `${(6 + (x - x0) / w * 88).toFixed(1)} ${(78 - (y - y0) / h * 56).toFixed(1)}`).join("L")}" fill="none" stroke="#ffb347" stroke-width="4" stroke-linejoin="round"/></svg>`;
}), { rootMargin: "200px" });

const seg = (el, rows, on, count) => { el.innerHTML = rows.map(([k, n]) => `<button data-k="${k}" class="k-${k}" aria-pressed="${k === on}">${n} <b>${count(k).toLocaleString()}</b></button>`).join(""); };

function render() {
  if (!S.src) return;
  showBreaking($("#breaking"), S.src.reports?.reports);
  const sky = skyVerdicts();
  S.items = buildItems(S.src, { verdictOf: (id) => reviews.get(id)?.status, skyVerdictOf: (id) => sky[id]?.status });
  const you = S.items.filter((i) => i.state === "you"), n = total(you), urgent = you.some((i) => i.fresh), w = total(S.items.filter((i) => i.state === "watch")), f = total(S.items.filter((i) => i.state === "filed"));
  S.state ||= n ? "you" : OWNER || !f ? "watch" : "filed";
  const v = { state: S.state, program: S.program, cam: S.cam, days: S.days }, L = pick(S.items, v);
  $("#headline").textContent = OWNER ? (n ? `${n} ${n === 1 ? "result needs" : "results need"} you` : "Nothing needs you right now") : n ? `${n} ${n === 1 ? "result is" : "results are"} worth a look` : "No new find right now, and that is normal";
  $("#head").dataset.state = urgent ? "now" : n ? "todo" : "clear";
  $("#sub").textContent = OWNER ? `${w} pending, ${f} reported and waiting for the experts.` : `${f} ${f === 1 ? "report is" : "reports are"} waiting for the experts. ${total(pick(S.items, { state: "known", program: "all", cam: "", days: S.days })).toLocaleString()} known objects were found again lately, which shows the search works.`;
  if (OWNER) badge(n, urgent);
  $("#states").classList.toggle("urgent", urgent);
  seg($("#states"), OWNER ? STATES : STATES.filter(([k]) => !["you", "watch"].includes(k) || k === S.state || total(S.items.filter((i) => i.state === k))), S.state, (k) => total(pick(S.items, { ...v, state: k })));
  seg($("#programs"), PROGRAMS, S.program, (k) => total(pick(S.items, { ...v, program: k })));
  $("#cam").value = S.cam; $("#days").value = S.days;
  $("#cam").hidden = S.program !== "all" && S.program !== "comets";
  $("#days").hidden = OPEN.includes(S.state);
  $("#about").textContent = ABOUT[S.state];
  const grid = $("#list");
  grid.replaceChildren(...L.slice(0, S.shown).map(card));
  if (!L.length) grid.innerHTML = `<div class="empty">${S.program === "all" && !S.cam && NONE[S.state] ? NONE[S.state] : "Nothing here with these filters."}</div>`;
  grid.querySelectorAll("[data-curve]").forEach((x) => seen.observe(x));
  const left = L.length - S.shown;
  $("#more").hidden = left <= 0; $("#more").textContent = `Show ${Math.min(left, PAGE)} more of ${left.toLocaleString()}`;
}

const get = async (p, base = dataUrl) => { try { const r = await fetch(base(p), { cache: "no-cache" }); return r.ok ? await r.json() : null; } catch { return null; } };
async function refresh() {
  const [detections, status, pub, registry, held, planets, steps, reports] = await Promise.all([loadDetections().catch(() => null), loadStatus().catch(() => null), loadReviews(),
    get("deepsky/registry.json"), get("deepsky/held.json"), get("planets/registry.json"), get("next_steps.json"), get("submitted/reports.json", (p) => p)]);
  const src = { detections, registry, held, planets, steps, reports };
  if (!detections && !registry && !planets) throw new Error("no data");
  for (const k in src) src[k] ??= S.src?.[k] ?? null;                   // one file failing keeps what was shown before
  S.src = src; S.status = status; reviews.setPublished(pub.reviews); render();
  const lost = [[detections, "comets"], [planets, "planets"], [registry && held, "deep sky"]].filter(([x]) => !x).map(([, n]) => n);
  $("#scans").innerHTML = (await scans(status)) + (lost.length ? `<span class="scan" data-level="down"><i></i>Could not load: ${lost.join(", ")}</span>` : "");
}

function go(change) {
  Object.assign(S, change, { shown: PAGE });
  history.replaceState(null, "", `#${S.state}${S.program === "all" ? "" : `/${S.program}`}`);
  remember(); render();
  const top = $("#board").getBoundingClientRect().top;
  if (top < 0) scrollTo(0, scrollY + top - 70);                          // a new view starts at its first card
}
$("#states").onclick = (e) => { const k = e.target.closest("[data-k]")?.dataset.k; if (k) go({ state: k }); };
$("#programs").onclick = (e) => { const k = e.target.closest("[data-k]")?.dataset.k; if (k) go({ program: k }); };
$("#cam").onchange = (e) => go({ cam: e.target.value });
$("#days").onchange = (e) => go({ days: +e.target.value });
$("#more").onclick = () => { S.shown += PAGE; render(); };
addEventListener("hashchange", () => { fromHash(); S.shown = PAGE; render(); });
addEventListener("pageshow", (e) => { if (e.persisted) { reviews.reload(); render(); } });       // back from the workbench with a new verdict
fromHash();
refresh().catch(() => { $("#headline").textContent = "The results could not be loaded"; $("#sub").textContent = "Reload the page to try again."; });
setInterval(() => { if (!document.hidden) refresh().catch(() => {}); }, Math.max(CONFIG.refreshMinutes, 2) * 60e3);
