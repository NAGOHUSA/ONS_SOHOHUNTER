// Planet Hunter page. Reads data/planets/{status,registry}.json and one curves/<id>.json per dip that is opened.
import { dataUrl, fmtAge } from "./data.js";
import { planet, tone } from "./items.js";
import { choices, renderTeam, stage } from "./teamup.js";

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const n0 = (v) => Number(v || 0).toLocaleString("en-US");
const plural = (n, one, many = one + "s") => `${n0(n)} ${n === 1 ? one : many}`;

const GROUPS = [
  ["lead", "Leads", "Passed every check, on nobody's list, and seen again in another month. Still not a discovery: astronomers with bigger telescopes have to confirm it."],
  ["planet", "Planets re-found", "Real, confirmed planets that our search found on its own. This is how we know it works."],
  ["candidate", "Known candidates", "Other people spotted these first. They are waiting for astronomers to confirm them."],
  ["held", "Waiting", "Good-looking dips we can't prove yet, usually because TESS has watched the star for only one month."],
  ["double", "Double stars", "Two stars taking turns blocking each other."],
  ["impostor", "Ruled out", "Dips that failed a check, with the reason."],
  ["spill", "Neighbor's light", "The dip belongs to a known star close by."],
];
const TONE = { lead: "tone you now", held: "tone watch", planet: "tone known", candidate: "tone known" };       // the same colors as on the dashboard
const CHECKS = { strong: "Clear signal", repeats: "At least three dips", even: "Every dip matches", odd_even: "Odd and even dips match", no_second: "No second eclipse", size: "Planet-sized", length: "Right length",
  shape: "Flat bottom, not a V", on_star: "Comes from this star", raw: "Also in the raw data", calm: "Not the star's own pulse", not_jolt: "Not a spacecraft jolt", lonely: "No other star does it", again: "Seen again in another month" };

const st = { status: null, items: [], group: null, sel: null };

async function getJson(rel, fresh = true) {
  const r = await fetch(dataUrl(rel), { cache: fresh ? "no-cache" : "default" });
  if (r.status === 401) location.reload();
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}
const getText = async (rel) => { const r = await fetch(dataUrl(rel)); if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.text(); };

// ---------------------------------------------------------------- plain words
const day = (p) => (p < 2 ? `${Math.round(p * 24)} hours` : `${p.toFixed(1)} days`);
function sizeWord(rp) {
  if (!rp) return "of unknown size";
  if (rp < 1.25) return "about the size of Earth";
  if (rp < 2) return "a super-Earth";
  if (rp < 6) return "about the size of Neptune or a bit smaller";
  if (rp < 9) return "between Neptune and Saturn in size";
  return rp < 20 ? "a giant like Jupiter" : "too big to be a planet";
}
const nameOf = (i) => i.match?.name || `Star TIC ${i.star.tic}`;
function story(i) {
  const rp = i.match?.rade || i.rp, dim = i.depth_ppm / 1e4, d = `Every ${day(i.period)} this star gets ${dim < 0.1 ? dim.toFixed(2) : dim.toFixed(1)}% dimmer for about ${i.dur_h.toFixed(1)} hours.`;
  if (i.class === "planet") return `${d} The cause is ${i.match.name}, ${sizeWord(rp)}. Our search found it without being told it was there.`;
  if (i.class === "candidate") return `${d} If it is a planet, it is ${sizeWord(rp)}. It was already on the list as ${i.match.name}.`;
  if (i.class === "lead") return `${d} If it is a planet, it would be ${sizeWord(rp)}, and one trip around its star takes just ${day(i.period)}. Nobody has listed it yet.`;
  if (i.class === "held") return `${d} It passed the first checks, but we can't prove it yet. ${i.why}.`;
  return `${d} Not a planet: ${i.why.charAt(0).toLowerCase() + i.why.slice(1)}.`;
}

// ---------------------------------------------------------------- charts
function chart(box, { points = [], line = [], marks = [], xlab, ylab, xfmt, H = 230, bars = null }) {
  const W = Math.max(320, Math.min(720, box.clientWidth || 640)), L = 52, R = 10, T = 12, B = marks.length ? 46 : 34;
  const xs = (points.length ? points : line).map((p) => p[0]), ys = (points.length ? points : line).map((p) => p[1]).sort((a, b) => a - b);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let y0 = ys[Math.floor(ys.length * 0.003)], y1 = ys[Math.ceil(ys.length * 0.997) - 1];
  if (line.length) { y0 = Math.min(y0, ...line.map((p) => p[1])); y1 = Math.max(y1, ...line.map((p) => p[1])); }
  const pad = (y1 - y0) * 0.08 || 1; y0 -= pad; y1 += pad;
  const X = (v) => L + (v - x0) / (x1 - x0 || 1) * (W - L - R), Y = (v) => T + (y1 - v) / (y1 - y0) * (H - T - B);
  const step = nice((y1 - y0) / 4), grid = [];
  for (let v = Math.ceil(y0 / step) * step; v <= y1; v += step) grid.push(`<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#1e2a3d"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${pct(v, step)}</text>`);
  const xst = nice((x1 - x0) / 5), xt = [];
  for (let v = Math.ceil(x0 / xst) * xst; v <= x1; v += xst) xt.push(`<text x="${X(v)}" y="${H - 17}" text-anchor="middle">${xfmt(v)}</text>`);
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(ylab)}">${grid.join("")}${xt.join("")}
    ${marks.map((m) => `<path d="M${X(m)} ${H - B + 2}l-5 8h10z" fill="#8ab4ff"/>`).join("")}
    ${points.map((p) => (p[1] < y0 || p[1] > y1 ? "" : `<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${points.length > 700 ? 1.6 : 2.2}" fill="#8ab4ff" opacity="${line.length ? 0.45 : 0.8}"/>`)).join("")}
    ${line.length ? `<path d="M${line.map((p) => `${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join("L")}" fill="none" stroke="#ffb347" stroke-width="2.5" stroke-linejoin="round"/>` : ""}
    <text x="${W - R}" y="${H - 3}" text-anchor="end">${esc(xlab)}</text><circle class="h" r="5" fill="#ffb347" stroke="#0d1420" stroke-width="2" visibility="hidden"/></svg><div class="tip" hidden></div>`;
  const src = line.length ? line : points, svg = box.querySelector("svg"), tip = box.querySelector(".tip"), h = box.querySelector(".h");
  svg.onpointermove = (e) => {
    const b = svg.getBoundingClientRect(), vx = x0 + ((e.clientX - b.left) / b.width * W - L) / (W - L - R) * (x1 - x0);
    const p = src.reduce((a, q) => (Math.abs(q[0] - vx) < Math.abs(a[0] - vx) ? q : a));
    h.setAttribute("cx", X(p[0])); h.setAttribute("cy", Y(p[1])); h.setAttribute("visibility", "visible");
    tip.hidden = false; tip.style.left = `${Math.min(b.width - 70, Math.max(70, X(p[0]) / W * b.width))}px`; tip.style.top = `${Y(p[1]) / H * b.height}px`;
    tip.textContent = `${xfmt(p[0], true)} · ${pct(p[1], step / 10)} light`;
  };
  svg.onpointerleave = () => { tip.hidden = true; h.setAttribute("visibility", "hidden"); };
}
const nice = (v) => { const p = 10 ** Math.floor(Math.log10(v)); return [1, 2, 5, 10].find((k) => k * p >= v) * p; };
const pct = (ppm, step) => `${ppm > 0 ? "+" : ""}${(ppm / 1e4).toFixed(Math.max(0, Math.min(3, Math.ceil(-Math.log10(step / 1e4)))))}%`.replace("+0%", "0%").replace(/^-0(\.0+)?%$/, "0%");

function scaleSvg(i) {
  const k = Math.sqrt(Math.max(i.depth_ppm, 1) / 1e6), r = Math.max(0.8, 66 * k);
  const c = i.star.teff > 7500 ? "#dfe8ff" : i.star.teff > 6000 ? "#fff1d6" : i.star.teff > 5000 ? "#ffdf9e" : i.star.teff > 3900 ? "#ffb870" : "#ff8f5a";
  return `<svg viewBox="0 0 150 150" role="img" aria-label="Star and planet drawn to the same scale"><circle cx="75" cy="75" r="66" fill="${c}"/><circle cx="92" cy="86" r="${r.toFixed(1)}" fill="#0a0f1a"/></svg>`;
}

// ---------------------------------------------------------------- page parts
function renderTop() {
  const s = st.status, T = s.totals, days = Object.entries(s.days), [dk, D] = days.at(-1) || ["", {}];
  const today = new Date().toLocaleDateString("en-CA", { timeZone: "America/New_York" });
  const when = dk === today ? "Today" : "On " + new Date(dk + "T12:00:00").toLocaleDateString("en-US", { month: "long", day: "numeric" });
  const found = [D.planet && `re-found ${plural(D.planet, "known planet")}`, D.candidate && `met ${plural(D.candidate, "known candidate")}`, D.lead && `turned up ${plural(D.lead, "new lead")}`].filter(Boolean);
  const bad = (D.double || 0) + (D.impostor || 0) + (D.spill || 0);
  $("#today").textContent = `${when} we checked the light of ${plural(D.stars, "star")}${found.length ? `, ${found.join(" and ")}` : ""}${bad ? `. ${plural(bad, "dip")} looked like a planet at first but did not hold up` : ""}. ${D.lead ? "" : "No new lead so far, which is normal: they are very rare."}`;
  $("#nums").innerHTML = [[T.stars, `stars checked since ${new Date(s.since).toLocaleDateString("en-US", { month: "short", day: "numeric" })}`], [T.planet, "planets re-found"], [T.double + T.impostor + T.spill, "impostors caught"],
    [s.now.lead, s.now.lead === 1 ? "new lead" : "new leads"], [s.now.held, "waiting for proof"]].map(([a, b]) => `<span><b>${n0(a)}</b>${b}</span>`).join("");
  const age = (Date.now() - Date.parse(s.last_scan)) / 6e4, h = $("#health");
  h.dataset.level = age > 30 * 60 ? "down" : age > 14 * 60 ? "warn" : "ok";
  $("#healthText").textContent = `Last scan ${fmtAge(age)} ago`;
  h.title = `Sector ${s.sector.n}: ${n0(s.sector.done)} of ${n0(s.sector.stars)} stars; ${s.sector.searched} of ${s.sector.of} sectors finished`;
}

// cleanest first: fewest failed checks, then newest
const fails = (i) => Object.values(i.checks).filter((c) => !c[0]).length;
const inGroup = (g) => st.items.filter((i) => i.class === g).sort((a, b) => fails(a) - fails(b) || b.found.localeCompare(a.found) || b.snr - a.snr);

function renderList() {
  $("#picks").innerHTML = GROUPS.map(([k, t]) => `<button class="chip ${(st.items.some((i) => i.class === k) && TONE[k]) || "tone out"}" data-g="${k}" aria-pressed="${k === st.group}">${t}<b>${n0(st.items.filter((i) => i.class === k).length)}</b></button>`).join("");
  const g = GROUPS.find((x) => x[0] === st.group), L = inGroup(st.group);
  $("#pickNote").textContent = g[2];
  $("#list").innerHTML = L.length ? L.map((i) => `<button class="pl ${tone(planet(i))}" data-id="${esc(i.id)}" aria-current="${st.sel === i.id}"><b>${esc(nameOf(i))}</b><span>${day(i.period)} apart · ${(i.depth_ppm / 1e4).toFixed(2)}% deep${i.rp && i.rp < 40 ? ` · ${(i.match?.rade || i.rp).toFixed(1)}× Earth` : ""}</span></button>`).join("")
    : `<div class="empty">${st.group === "lead" ? "No leads yet. Finding none is the normal result, and we would rather show nothing than something wrong." : "Nothing here yet."}</div>`;
}

const csvOf = (i, c) => `# ${nameOf(i)}, TIC ${i.star.tic}, TESS sector ${i.sector}\n# period_d ${i.period}, first_dip_bjd ${i.t0 + 2457000}, duration_h ${i.dur_h}, depth_ppm ${i.depth_ppm}\n# Source: NASA TESS (MAST), trend removed by Our Night Sky Planet Hunter\nbtjd,relative_flux\n${c.month.map(([x, y]) => `${x},${(1 + y / 1e6).toFixed(6)}`).join("\n")}`;

async function select(id) {
  const i = st.items.find((x) => x.id === id);
  if (!i) return;
  st.sel = id; history.replaceState(null, "", `#${id}`);
  document.querySelectorAll(".pl").forEach((b) => b.setAttribute("aria-current", b.dataset.id === id));
  const t = i.star, mon = i.months, lead = i.class === "lead" || i.class === "held";
  $("#detail").innerHTML = `<div><h3>${esc(nameOf(i))}</h3><p class="say" style="margin-top:6px">${esc(story(i))}</p></div>
    <div class="two"><div><h4>All the dips stacked on top of each other</h4><div class="chart" id="cFold"></div><div class="key"><span><i style="background:#8ab4ff"></i>ten minutes of starlight</span><span><i class="l" style="background:#ffb347"></i>average</span></div></div>
    <div><h4>The whole month</h4><div class="chart" id="cMonth"></div><div class="key"><span><b style="color:#8ab4ff">▲</b> &nbsp;each time it dipped</span></div></div></div>
    <div class="scale">${scaleSvg(i)}<div><h4>Drawn to scale</h4><p class="muted" style="font-size:14px">The black dot is what would have to cross the star to block this much light.${t.rad ? ` The star is ${t.rad.toFixed(2)} times as wide as our Sun.` : ""}</p></div></div>
    <div><h4>The checks</h4><ul class="checks">${Object.entries(CHECKS).filter(([k]) => i.checks[k]).map(([k, n]) => { const [ok, w] = i.checks[k], wait = k === "again" && !ok && i.class === "held";
      return `<li><span class="${ok ? "y" : wait ? "w" : "n"}" aria-label="${ok ? "passed" : wait ? "waiting" : "failed"}">${ok ? "✓" : wait ? "…" : "✗"}</span><div><b>${n}</b><small>${esc(w)}</small></div></li>`; }).join("")}</ul>
      ${i.class === "planet" || i.class === "candidate" ? `<p class="muted">Known objects are listed even when a check fails. It shows where our checks are stricter than nature.</p>` : ""}</div>
    ${mon?.tested?.length ? `<div><h4>Other months</h4><p class="muted">${mon.tested.map((m) => `Sector ${m.sector}: ${m.ok ? "same dip found" : "not clearly there"} (${(m.depth_ppm / 1e4).toFixed(3)}%)`).join(" · ")}</p></div>` : ""}
    ${i.class === "lead" ? `<div class="callout warn">This is a lead, not a discovery. ${i.nasa ? "NASA's own search flagged this dip too, but it is not on the public candidate list, so experts may already have turned it down." : ""} An astronomer has to confirm it.</div>` : ""}
    ${stage(i) ? `<div class="row"><a class="btn" href="#team:${esc(id)}">Find a partner for this one</a></div>` : ""}
    <details><summary>All the numbers</summary><table class="t"><tr><th>Time between dips</th><td>${i.period} days</td></tr><tr><th>First dip in this data</th><td>BJD ${(i.t0 + 2457000).toFixed(4)}</td></tr><tr><th>Dip length</th><td>${i.dur_h} hours</td></tr><tr><th>Depth</th><td>${n0(i.depth_ppm)} ppm</td></tr>
      <tr><th>Signal to noise</th><td>${i.snr} (${i.dips} dips)</td></tr><tr><th>Width, our estimate</th><td>${i.rp ? i.rp + " Earths" : "unknown"}</td></tr>${i.match?.rade ? `<tr><th>Width, published</th><td>${i.match.rade.toFixed(1)} Earths</td></tr>` : ""}
      <tr><th>Star</th><td>TIC ${t.tic} · mag ${t.tmag ?? "?"} · RA ${t.ra} Dec ${t.dec}</td></tr><tr><th>TESS sector</th><td>${i.sector}</td></tr></table></details>
    <div class="row"><button class="chip" id="csv">Download CSV</button><a class="chip" href="https://exofop.ipac.caltech.edu/tess/target.php?id=${t.tic}" target="_blank" rel="noopener">ExoFOP ↗</a>
      ${i.class === "planet" ? `<a class="chip" href="https://exoplanetarchive.ipac.caltech.edu/overview/${encodeURIComponent(i.match.name)}" target="_blank" rel="noopener">NASA Exoplanet Archive ↗</a>` : ""}
      ${t.ra != null ? `<a class="chip" href="https://simbad.cds.unistra.fr/simbad/sim-coo?Coord=${t.ra}%20${t.dec}&Radius=40&Radius.unit=arcsec" target="_blank" rel="noopener">SIMBAD ↗</a>` : ""}</div>`;
  try {
    const c = await getJson(`planets/curves/${id}.json`, false);
    if (st.sel !== id) return;
    chart($("#cFold"), { points: c.points, line: c.fold, xlab: "hours from the middle of the dip", ylab: "Brightness around the dip", xfmt: (v, long) => (long ? `${v.toFixed(1)} h` : `${+v.toFixed(1)}`) });
    const a = c.month[0][0];
    chart($("#cMonth"), { points: c.month.map(([x, y]) => [x - a, y]), marks: c.mids.map((m) => m - a), xlab: "days", ylab: "Brightness over the month", xfmt: (v, long) => (long ? `day ${v.toFixed(1)}` : `${+v.toFixed(1)}`), H: 190 });
    $("#csv").onclick = () => {
      const url = URL.createObjectURL(new Blob([csvOf(i, c)], { type: "text/csv" }));
      const el = Object.assign(document.createElement("a"), { href: url, download: `${id}.csv` }); el.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
  } catch { $("#cFold").innerHTML = `<p class="muted">The graph could not be loaded.</p>`; $("#csv").remove(); }
}

function renderLog() {
  const D = Object.entries(st.status.days).slice(-30), max = Math.max(...D.map(([, d]) => d.stars), 1), H = 150, W = Math.max(320, Math.min(720, $("#daily").clientWidth || 640)), w = Math.min(46, (W - 20) / D.length);
  const lab = (k) => new Date(k + "T12:00:00").toLocaleDateString("en-US", { month: "short", day: "numeric" }), every = Math.ceil(D.length / 8);
  $("#daily").innerHTML = `<p class="muted" style="margin-bottom:6px">Stars checked each day</p><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Stars checked each day">${D.map(([k, d], i) => { const h = Math.max(2, d.stars / max * (H - 44)), x = 10 + i * w;
    return `<rect x="${x + 1}" y="${H - 22 - h}" width="${w - 2}" height="${h}" rx="3" fill="#8ab4ff"><title>${lab(k)}: ${n0(d.stars)} stars</title></rect>${i % every === 0 ? `<text x="${x + w / 2}" y="${H - 5}" text-anchor="middle">${lab(k)}</text>` : ""}${d.stars === max ? `<text x="${x + w / 2}" y="${H - 28 - h}" text-anchor="middle">${n0(d.stars)}</text>` : ""}`; }).join("")}</svg>`;
  $("#logTable").innerHTML = `<tr><th>Day</th><th>Stars</th><th>Planets re-found</th><th>Candidates</th><th>Impostors</th><th>Waiting</th><th>New leads</th></tr>` +
    D.slice(-14).reverse().map(([k, d]) => `<tr><td>${lab(k)}</td><td>${n0(d.stars)}</td><td>${d.planet}</td><td>${d.candidate}</td><td>${d.double + d.impostor + d.spill}</td><td>${d.held}</td><td>${d.lead}</td></tr>`).join("");
}

// ---------------------------------------------------------------- the diagram: planet and graph move together
(function demo() {
  const R = 74, cx = 220, cy = 92, py = 104, x0 = 50, x1 = 390, gy = 226, planet = $("#dPlanet"), size = $("#dSize"), play = $("#dPlay");
  const cover = (x, r) => {                                  // hidden part of the star's disk (0 to 1)
    const d = Math.hypot(x - cx, py - cy);
    if (d >= R + r) return 0; if (d <= R - r) return (r / R) ** 2;
    const a = Math.acos((d * d + r * r - R * R) / (2 * d * r)), b = Math.acos((d * d + R * R - r * r) / (2 * d * R));
    return (r * r * (a - Math.sin(2 * a) / 2) + R * R * (b - Math.sin(2 * b) / 2)) / (Math.PI * R * R);
  };
  let t = 0.15, last = 0, on = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  const pathTo = (u, r) => { let s = ""; for (let i = 0; i <= 120 * u; i++) { const x = x0 + (x1 - x0) * i / 120; s += `${i ? "L" : "M"}${x.toFixed(1)} ${(gy + cover(x, r) * 620).toFixed(1)}`; } return s; };
  const draw = () => {
    const r = +size.value, x = x0 + (x1 - x0) * t;
    planet.setAttribute("cx", x); planet.setAttribute("r", r); $("#dGhost").setAttribute("d", pathTo(1, r)); $("#dLine").setAttribute("d", pathTo(t, r));
    $("#dDot").setAttribute("cx", x); $("#dDot").setAttribute("cy", gy + cover(x, r) * 620);
  };
  const label = () => { play.textContent = on ? "Pause" : "Play"; play.setAttribute("aria-pressed", on); };
  const tick = (now) => { if (on) { t += Math.min(50, now - last) / 7000; if (t > 1) t = 0; draw(); requestAnimationFrame(tick); } last = now; };
  play.onclick = () => { on = !on; label(); if (on) requestAnimationFrame((n) => { last = n; tick(n); }); };
  size.oninput = draw;
  if (!on) t = 0.62;
  label(); draw(); if (on) requestAnimationFrame((n) => { last = n; tick(n); });
})();

// ---------------------------------------------------------------- tabs
function openTab(t) {
  document.querySelectorAll("#phTabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === t));
  for (const k of ["results", "team", "how", "log"]) $(`#tab-${k}`).hidden = k !== t;
  if (t === "team" && st.items.length && !st.teamed) team();
  if (t === "log" && st.status) renderLog();                 // its chart needs the width of a visible page
}
$("#phTabs").onclick = (e) => { const t = e.target.closest("[data-tab]")?.dataset.tab; if (t) openTab(t); };
const team = (id) => { st.teamed = true; return renderTeam($("#team"), { items: st.items, id, getJson, getText, chart, nameOf, checks: CHECKS, csv: csvOf, open: (x) => { history.replaceState(null, "", `#team:${x}`); team(x); } }); };
const hash = () => decodeURIComponent(location.hash.slice(1));
const wanted = () => st.items.find((i) => i.id === hash().replace(/^team:/, ""));
const show = (i) => { if (hash().startsWith("team:")) { st.teamed = true; openTab("team"); team(i.id); scrollTo(0, 0); return; } openTab("results"); st.group = i.class; renderList(); select(i.id); $("#list [aria-current=true]")?.scrollIntoView({ block: "nearest" }); if (innerWidth <= 860) $("#detail").scrollIntoView({ block: "start" }); };
addEventListener("hashchange", () => { const i = wanted(); if (i) show(i); });

$("#picks").onclick = (e) => { const b = e.target.closest("[data-g]"); if (!b) return; st.group = b.dataset.g; renderList(); const f = inGroup(st.group)[0]; if (f) select(f.id); };
$("#list").onclick = (e) => { const b = e.target.closest("[data-id]"); if (b) { select(b.dataset.id); if (innerWidth <= 860) $("#detail").scrollIntoView({ behavior: "smooth", block: "start" }); } };

try {
  const [status, reg] = await Promise.all([getJson("planets/status.json"), getJson("planets/registry.json")]);
  st.status = status; st.items = reg.items;
  renderTop(); $("#teamN").textContent = choices(st.items).length || "";
  const want = wanted();
  if (want) show(want);                                      // came from the dashboard or an alert
  else {
    st.group = (GROUPS.find(([k]) => st.items.some((i) => i.class === k)) || GROUPS[1])[0];
    renderList();
    const first = inGroup(st.group)[0];
    if (first) select(first.id); else $("#detail").innerHTML = `<p class="muted">Pick something from the list to see its light.</p>`;
  }
} catch {
  $("#today").textContent = "The first scan has not finished yet. Check back in about an hour.";
  $("#healthText").textContent = "Waiting for first scan"; $("#health").dataset.level = "warn"; $("#detail").innerHTML = `<p class="muted">Nothing to show yet.</p>`;
}
