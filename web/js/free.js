// The free members' Overview, Planets and Deep sky pages: starts the demos and fills in the real numbers.
import { esc, get, start } from "./demo.js";
import { report, tone } from "./items.js";
import { showBreaking } from "./breaking.js";
import { transit } from "./transit.js";
const $ = (s) => document.querySelector(s), n = (v) => (v == null ? "–" : Number(v).toLocaleString("en-US"));
start(); transit($("#transit"));

/** One search as steps that get smaller: what it looked at, what it recognized, what is left. */
const funnel = (title, href, rows) => `<div class="card funnel"><h3>${title}</h3>${rows.map(([v, t], i) => `<div class="f${i}"><b>${n(v)}</b><span>${t}</span></div>`).join("")}${href ? `<a class="btn ghost" href="${href}">Open ${title}</a>` : ""}</div>`;
const box = $("#numbers");
get("/api/overview").then((o) => {
  const all = box.dataset.kind === "all", F = {
    comets: () => funnel("Comets", all && "./", [[o.comets.checked, "moving tracks checked"], [(o.comets.known || 0) + (o.comets.reported || 0), "were known or already reported"], [o.comets.open, o.comets.open === 1 ? "open lead right now" : "open leads right now"]]),
    planets: () => funnel("Planets", all && "planets", [[o.planets.stars, "stars searched"], [o.planets.refound, "known planets found again, which shows it works"], [o.planets.open, o.planets.open === 1 ? "new lead being checked" : "new leads being checked"]]),
    deepsky: () => funnel("Deep sky", all && "deepsky", [[o.deepsky.tiles, "areas of sky compared"], [o.deepsky.open, o.deepsky.open === 1 ? "open lead right now" : "open leads right now"]]) };
  box.innerHTML = (all ? ["comets", "planets", "deepsky"] : [box.dataset.kind]).map((k) => F[k]()).join("");
  if (all && o.generated_at) $("#when").textContent = `Last comet scan ${new Date(o.generated_at).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })}`;
}).catch((e) => { if (e.message === "401") location.reload(); box.innerHTML = '<p class="muted">The numbers could not be loaded. Reload the page to try again.</p>'; });

const reports = $("#reports");
if (reports) get("submitted/reports.json").then(({ reports: R }) => {
  showBreaking($("#breaking"), R);
  reports.innerHTML = R.map((r) => `<a class="det ${tone(report(r))}" href="report?id=${esc(r.id)}"><span class="dot"><img src="${esc(r.image)}" alt="" width="84" height="84" loading="lazy"></span><span class="txt"><span class="l1"><b>${r.status === "confirmed" ? "" : "Possible "}${esc(r.group || "")} comet</b></span><span class="l2">${esc(r.camera)} · ${new Date(r.last).toLocaleDateString("en-US", { timeZone: "UTC", month: "short", day: "numeric", year: "numeric" })}</span><span class="l3">${r.status === "confirmed" ? "Confirmed" : r.endorsed_by?.length ? "Endorsed, waiting for the experts" : "Waiting for the experts"}</span></span></a>`).join("");
}).catch(() => { reports.innerHTML = '<p class="muted">The reports could not be loaded. Reload the page to try again.</p>'; });
