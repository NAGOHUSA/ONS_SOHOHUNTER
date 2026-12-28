// "Team up": from a promising dip to an e-mail an astronomer will want to answer. No DOM work at load time, so tests can import it.
const REPO = "https://github.com/NAGOHUSA/ONS_SOHOHUNTER";
const n0 = (v) => Number(v || 0).toLocaleString("en-US");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const CHECKED = "December 28, 2026";                          // when the contacts below were last looked up

/** lead = ready; held = everything passed but the second month, which a partner's telescope can supply. Same rule as stage() in pipeline/planets/proof.py. */
export function stage(i) {
  if (i.class === "lead") return "lead";
  return i.class === "held" && i.rp && !i.match && Object.keys(i.checks).length && Object.entries(i.checks).every(([k, v]) => k === "again" || v[0]) ? "held" : null;
}
export const choices = (items) => items.filter(stage).sort((a, b) => (stage(b) === "lead") - (stage(a) === "lead") || b.snr - a.snr);

/** The newest month with the dip, with rough errors. Same numbers as timing() in proof.py. */
export function timing(i) {
  let b = { sector: i.sector, t0: i.t0, period: i.period, n: i.dips, snr: i.snr };
  for (const m of i.months?.tested || []) if (m.ok && m.t0 && m.sector > b.sector) b = m;
  const n = Math.max(2, b.n), one = Math.hypot(i.dur_h / 24 * Math.sqrt(n) / Math.max(b.snr, 1), 0.002);
  return { sector: b.sector, bjd: b.t0 + 2457000, bjdErr: one * 2 / Math.sqrt(n), period: b.period, periodErr: one * Math.sqrt(12 / (n ** 3 - n)) };
}
/** Coming dips: [{at: Date, err: hours}]. Star time and clock time differ by up to about 10 minutes. */
export function nextDips(i, now = Date.now(), count = 5) {
  const t = timing(i), jd = now / 864e5 + 2440587.5, first = Math.ceil((jd - t.bjd) / t.period);
  return Array.from({ length: count }, (_, k) => first + k).map((e) => ({ at: new Date((t.bjd + e * t.period - 2440587.5) * 864e5), err: Math.hypot(t.bjdErr, e * t.periodErr) * 24 }));
}

/** Who fits this dip, best first. */
export function partners(i) {
  const s = i.star, hot = i.rp >= 8 && i.rp <= 24 && i.period < 10 && (s.teff == null || (s.teff >= 4500 && s.teff <= 6500)) && (s.tmag == null || s.tmag <= 12.5);
  const L = [
    { id: "aavso", name: "AAVSO Exoplanet Group", who: "Dennis Conti, group leader", hello: "Dr. Conti", mail: "dennis@astrodennis.com", rank: 3,
      why: "The meeting place for amateur and professional planet observers. They know who has the right telescope, and they can bring you into NASA's TESS follow-up group later.",
      links: [["Group page", "https://aavso.org/group/exoplanets/"], ["Forum", "https://forums.aavso.org/c/science/exoplanets/24"]] },
    { id: "hotjup", name: "TESS Grand Unified Hot Jupiter Survey", who: "Samuel Yee, survey leader", hello: "Dr. Yee", mail: "samuel.yee@cfa.harvard.edu", rank: hot ? 2 : -1,
      why: "Professionals who confirm giant planets close to bright, Sun-like stars. This dip is the kind they collect.",
      links: [["His page (check the address)", "https://samuelyeewl.github.io"], ["Their latest paper", "https://arxiv.org/abs/2507.01855"]] },
    { id: "pht", name: "Planet Hunters TESS", who: "Zooniverse office, which passes it on", hello: "Zooniverse team", mail: "contact@zooniverse.org", rank: 1, ask: "Could you tell me who leads the science of Planet Hunters TESS now, and pass this on to them?",
      why: "A volunteer project that has named volunteers as authors on its planet papers. Its founder has moved on, so the first question is who leads it now.",
      links: [["Project", "https://www.zooniverse.org/projects/nora-dot-eisner/planet-hunters-tess"], ["Team", "https://www.zooniverse.org/projects/nora-dot-eisner/planet-hunters-tess/about/team"]] },
  ];
  return L.filter((p) => p.rank > 0).map((p) => ({ ...p, fit: p.rank >= 2 ? "Best fit" : "Good second try" }));
}

const every = (p) => (p < 2 ? `${Math.round(p * 24)} hours` : `${p.toFixed(1)} days`);
const deep = (i) => `${(i.depth_ppm / 1e4).toFixed(i.depth_ppm < 1000 ? 2 : 1)}%`;
const seen = (i) => (i.months?.ok || 0) + 1;

/** first: says enough to judge, never names the star. second: everything, for after a yes. */
export function letters(i, { name, partner, sha, now = Date.now() }) {
  const lead = stage(i) === "lead", t = timing(i), s = i.star, me = name?.trim() || "[your name]";
  const nasa = i.nasa ? "NASA's own search flagged this dip too, but the star is not on the public candidate list, so somebody may already have looked at it and turned it down. I would be glad to hear if you know why." : null;
  const first = `Hello ${partner.hello},

I'm ${me}, an amateur astronomer, and I run Our Night Sky, a live stream and website about the night sky. I'm looking for an experienced partner to help me check a possible new planet, and your work is the closest match I found.

My search program goes through NASA's TESS data. It found a star of about magnitude ${s.tmag != null ? Math.round(s.tmag) : "unknown"} that gets ${deep(i)} dimmer about every ${every(i.period)}. If the cause is a planet, it is roughly ${Math.round(i.rp)} times as wide as Earth.

What I have checked: odd and even dips match, there is no second eclipse, the missing light comes from this star and not a neighbor, and it is not on the TOI, community candidate, eclipsing binary or variable star lists I searched.${lead ? ` The dip shows up in ${seen(i)} separate months of data.` : ""}

What I can't do: ${lead ? "" : "TESS has watched this star for only one month in the data I have, so it needs another dip caught from the ground. I also have no "}${lead ? "I have no " : ""}sharp images or measurements of the star's wobble, so it could still be a pair of stars.${nasa ? ` ${nasa}` : ""}

${partner.ask || "Would you be willing to take a look, or point me to the right person?"} I will send the star's name, the light curve and a dated report as soon as you say yes. I would like to help with the follow-up and be a co-author on a paper that uses this find. Please tell me if you usually handle that differently.

Thank you for your time,
${me}
Our Night Sky
https://ournightsky.us`;
  const row = (k, v) => `${k}: ${v}`;
  const second = `Hello ${partner.hello},

Thank you for looking at this with me. Here is everything you need to judge it. Please keep the star's name between us until we have agreed on how to publish.

${[row("Star", `TIC ${s.tic}, RA ${s.ra}, Dec ${s.dec} (degrees), TESS magnitude ${s.tmag ?? "unknown"}`), row("Period", `${t.period} ± ${t.periodErr.toFixed(5)} days`), row("Middle of a dip", `BJD ${t.bjd.toFixed(4)} ± ${t.bjdErr.toFixed(4)} (TDB, TESS sector ${t.sector})`),
    row("Depth", `${n0(i.depth_ppm)} ± ${n0(Math.round(i.depth_ppm / i.snr))} ppm`), row("Length", `${i.dur_h} hours`), row("Signal to noise", `${i.snr}, from ${i.dips} dips in sector ${i.sector}`), row("Size if it is a planet", `about ${i.rp} Earth radii${s.rad ? `, for a star of ${s.rad.toFixed(2)} solar radii` : ""}`),
    row("Months with the dip", seen(i)), row("Flagged by NASA's search", i.nasa ? "yes, but not on the TOI list" : i.nasa === false ? "no" : "not known"), row("Next dips, UTC", nextDips(i, now, 3).map((d) => `${d.at.toISOString().slice(0, 16).replace("T", " ")} (± ${d.err.toFixed(1)} h)`).join(", "))].join("\n")}

The errors are rough estimates, not from a full fit.

Attached: the proof report as a PDF, the same report as a data file, and the light curve.${sha ? `\nFingerprint of the data file (SHA-256): ${sha}` : ""}

The search code is public at ${REPO}. It was written with AI help, so please treat its results as a starting point and check them your own way.

Before we go further, could we agree on two things? Who else will see the star's name, and that I am a co-author on a paper that uses this find.

Thank you,
${me}
https://ournightsky.us`;
  return { first: { subject: "Possible new planet in TESS data, looking for a partner", body: first }, second: { subject: `Details of the possible planet, TIC ${s.tic}`, body: second } };
}

// ---------------------------------------------------------------- the page
const LOOK = (i) => [["exofop", "ExoFOP: no candidate and no note that says it was ruled out", `https://exofop.ipac.caltech.edu/tess/target.php?id=${i.star.tic}`],
  ["ads", "NASA's paper search: no paper about this star's dips", `https://ui.adsabs.harvard.edu/search/q=${encodeURIComponent(`full:"TIC ${i.star.tic}"`)}`],
  ["simbad", "SIMBAD: not listed as a double or variable star", `https://simbad.cds.unistra.fr/simbad/sim-coo?Coord=${i.star.ra}%20${i.star.dec}&Radius=40&Radius.unit=arcsec`]];
const mem = { get(id) { try { return JSON.parse(localStorage.getItem(`teamup:${id}`)) || {}; } catch { return {}; } }, set(id, v) { try { localStorage.setItem(`teamup:${id}`, JSON.stringify(v)); } catch { /* private window: nothing is kept */ } } };
const STATES = [["", "Not sent"], ["sent", "Sent"], ["yes", "Said yes"], ["no", "Said no"]];
const save = (name, blob) => { const url = URL.createObjectURL(blob), a = Object.assign(document.createElement("a"), { href: url, download: name }); a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); };
const EMPTY = `<div class="empty">Nothing is ready to share right now. When a dip passes every check, it shows up here by itself, together with its dated proof report and an e-mail that is ready to send.</div>`;

/** ctx: {items, id, getJson, getText, chart, nameOf, checks, csv, open(id)} */
export async function renderTeam(box, ctx) {
  const L = choices(ctx.items), i = L.find((x) => x.id === ctx.id) || L[0];
  if (!i) { box.innerHTML = EMPTY; return; }
  const kind = stage(i), P = partners(i), m = { look: {}, sent: {}, ...mem.get(i.id) };
  let name = "", partner = P.find((p) => p.id === m.partner) || P[0], proof = null;
  try { name = localStorage.getItem("teamup:name") || ""; } catch { /* fine */ }
  if (!name) try { name = (await (await fetch("/api/me")).json()).name || ""; if (/\b(llc|inc|ltd|co|company|studio)\b\.?$/i.test(name)) name = ""; } catch { /* the box stays empty */ }

  box.innerHTML = `<div class="picks" role="group" aria-label="Choose a dip">${L.map((x) => `<button class="chip tone ${stage(x) === "lead" ? "you now" : "watch"}" data-pick="${esc(x.id)}" aria-pressed="${x === i}">${esc(ctx.nameOf(x))}</button>`).join("")}</div>
  <div class="callout${kind === "lead" ? "" : " warn"}" style="font-size:15px">${kind === "lead" ? "<b>Ready to share.</b> It passed every check and came back in another month." : "<b>Good, but not proven.</b> It passed every check except one: TESS has shown it in only one month. A partner with a telescope can supply that missing proof, so you may ask for help now. Say plainly that it is one month."}${i.nasa ? " NASA's own search flagged this dip too, so an expert may already have turned it down. The e-mail says so." : ""}</div>
  <ol class="steps">
    <li><h3>Look it up one last time</h3><p>Our lists are only as fresh as the last scan. Open each page and tick it when it is clear. If one of them names this dip, stop here.</p>
      ${LOOK(i).map(([k, t, u]) => `<label class="tick"><input type="checkbox" data-look="${k}" ${m.look[k] ? "checked" : ""}><span>${t} <a href="${esc(u)}" target="_blank" rel="noopener">Open ↗</a></span></label>`).join("")}</li>
    <li><h3>Save your proof</h3><p id="tuProof">Looking for the dated report…</p>
      <div class="row"><button class="btn ghost" id="tuPrint">Print or save as PDF</button><button class="btn ghost" id="tuJson" hidden>Download data file</button><button class="btn ghost" id="tuCsv">Download light curve</button></div>
      <details id="tuSee"><summary>See the report</summary><div class="paper" id="tuPaper"></div></details></li>
    <li><h3>Choose who to ask</h3><p>Ask one at a time, and give each about two weeks.</p>
      <div class="who">${P.map((p) => `<div class="card2" data-p="${p.id}"><div class="row"><b>${esc(p.name)}</b><small class="fit">${p.fit}</small></div><p>${esc(p.why)}</p><small>${esc(p.who)}</small><div class="row"><button class="chip" data-choose="${p.id}">Write to them</button>${p.links.map(([t, u]) => `<a class="chip" href="${u}" target="_blank" rel="noopener">${t} ↗</a>`).join("")}</div>
        <label class="stat">Status <select data-state="${p.id}">${STATES.map(([v, t]) => `<option value="${v}" ${(m.sent[p.id]?.s || "") === v ? "selected" : ""}>${t}</option>`).join("")}</select> <small data-when="${p.id}"></small></label></div>`).join("")}</div>
      <p class="muted">Contacts looked up on ${CHECKED}. The status is kept in this browser only.</p></li>
    <li><h3>Send the first e-mail</h3><p>It says enough to judge the find and does not name the star. Change anything you like, it is your letter.</p>
      <label class="fld">Your name <input id="tuName" value="${esc(name)}" placeholder="First and last name" autocomplete="name"></label><div data-mail="first"></div></li>
    <li><h3>When they say yes</h3><p>This one names the star. Attach the PDF, the data file and the light curve from step 2. Send it only after a yes.</p><div data-mail="second"></div></li>
  </ol>`;
  const $ = (s) => box.querySelector(s), keep = () => mem.set(i.id, m);

  const when = (p) => { const s = m.sent[p]; if (!s?.at) return ""; const d = Math.floor((Date.now() - s.at) / 864e5); return `since ${new Date(s.at).toLocaleDateString("en-US", { month: "short", day: "numeric" })}${s.s === "sent" && d >= 14 ? ". Two weeks without an answer: send a short reminder or try the next one." : ""}`; };
  const marks = () => { P.forEach((p) => { $(`[data-when="${p.id}"]`).textContent = when(p.id); $(`[data-p="${p.id}"]`).classList.toggle("on", p === partner); }); };
  function mails() {
    const T = letters(i, { name: $("#tuName").value, partner, sha: proof?.sha });
    for (const k of ["first", "second"]) {
      const el = $(`[data-mail="${k}"]`), v = T[k];
      el.innerHTML = `<div class="fld">To <b>${esc(partner.mail)}</b></div><label class="fld">Subject <input data-s value="${esc(v.subject)}"></label><textarea data-b rows="${k === "first" ? 22 : 26}" aria-label="E-mail text">${esc(v.body)}</textarea>
        <div class="row"><button class="btn" data-open>Open in Gmail</button><button class="btn ghost" data-app>Open in mail app</button><button class="btn ghost" data-copy>Copy text</button><small data-said role="status"></small></div>`;
      const s = () => el.querySelector("[data-s]").value, b = () => el.querySelector("[data-b]").value, q = encodeURIComponent;
      el.querySelector("[data-open]").onclick = () => window.open(`https://mail.google.com/mail/?view=cm&fs=1&to=${q(partner.mail)}&su=${q(s())}&body=${q(b())}`, "_blank", "noopener");
      el.querySelector("[data-app]").onclick = () => { location.href = `mailto:${partner.mail}?subject=${q(s())}&body=${q(b().replace(/\n/g, "\r\n"))}`; };
      el.querySelector("[data-copy]").onclick = async () => { let ok = true; try { await navigator.clipboard.writeText(b()); } catch { el.querySelector("[data-b]").select(); ok = false; } el.querySelector("[data-said]").textContent = ok ? "Copied" : "Selected. Press Ctrl+C to copy."; };
    }
  }
  box.onclick = (e) => {
    const pick = e.target.closest("[data-pick]"), c = e.target.closest("[data-choose]");
    if (pick) ctx.open(pick.dataset.pick);
    if (c) { partner = P.find((p) => p.id === c.dataset.choose); m.partner = partner.id; keep(); marks(); mails(); $('[data-mail="first"]').closest("li").scrollIntoView({ behavior: "smooth", block: "start" }); }
  };
  box.onchange = (e) => {
    const l = e.target.dataset.look, s = e.target.dataset.state;
    if (l) { m.look[l] = e.target.checked; keep(); }
    if (s) { m.sent[s] = { s: e.target.value, at: e.target.value ? Date.now() : null }; keep(); marks(); }
    if (e.target.id === "tuName") { try { localStorage.setItem("teamup:name", e.target.value); } catch { /* fine */ } mails(); }
  };
  marks(); mails();

  // the report: the frozen file if there is one, today's numbers on paper
  const c = await ctx.getJson(`planets/curves/${i.id}.json`, false).catch(() => null);
  try {
    const idx = await ctx.getJson("planets/proof/index.json"), file = [`${i.id}.lead.json`, `${i.id}.held.json`].find((f) => idx[f]);
    if (file) {
      const text = await ctx.getText(`planets/proof/${file}`), h = [...new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text)))].map((x) => x.toString(16).padStart(2, "0")).join("");
      proof = { file, text, doc: JSON.parse(text), sha: idx[file].sha256, same: h === idx[file].sha256 };
    }
  } catch { /* no report yet */ }
  if (!box.contains($("#tuProof"))) return;
  const utc = (s) => new Date(s).toLocaleString("en-US", { timeZone: "UTC", dateStyle: "long", timeStyle: "short" }) + " UTC";
  $("#tuProof").innerHTML = !proof ? "The dated report is written at the end of the next scan, within about six hours. Come back for it before you send anything."
    : proof.same ? `Written on ${esc(utc(proof.doc.written_utc))} and never changed since. It shows what you knew and when. Its fingerprint is <code>${proof.sha.slice(0, 16)}…</code>` : "<b>The report does not match its fingerprint.</b> Do not send it. Ask Claude to look at it.";
  if (proof?.same) { $("#tuJson").hidden = false; $("#tuJson").onclick = () => save(proof.file, new Blob([proof.text], { type: "application/json" })); mails(); }
  if (c) $("#tuCsv").onclick = () => save(`${i.id}.csv`, new Blob([ctx.csv(i, c)], { type: "text/csv" })); else $("#tuCsv").hidden = true;

  const t = timing(i), s = i.star, R = (k, v) => `<tr><th>${k}</th><td>${v}</td></tr>`, paper = $("#tuPaper");
  paper.innerHTML = `<h2>Possible planet around TIC ${s.tic}</h2><p><b>A possible planet, not a discovery.</b> Found by the Our Night Sky Planet Hunter${name ? ` (${esc(name)})` : ""}. First flagged ${esc(utc(i.found))}.${proof ? ` Dated report written ${esc(utc(proof.doc.written_utc))}.` : ""}</p>
    <h4>All the dips on top of each other</h4><div class="chart" data-c="fold"></div><h4>The month of light, sector ${i.sector}</h4><div class="chart" data-c="month"></div>
    <table class="t">${R("Star", `TIC ${s.tic}, RA ${s.ra}, Dec ${s.dec}, TESS mag ${s.tmag ?? "?"}${s.teff ? `, ${n0(s.teff)} K` : ""}${s.rad ? `, ${s.rad.toFixed(2)} solar radii` : ""}`)}${R("Period", `${t.period} ± ${t.periodErr.toFixed(5)} days`)}${R("Middle of a dip", `BJD ${t.bjd.toFixed(4)} ± ${t.bjdErr.toFixed(4)} (sector ${t.sector})`)}
      ${R("Depth", `${n0(i.depth_ppm)} ± ${n0(Math.round(i.depth_ppm / i.snr))} ppm`)}${R("Length", `${i.dur_h} hours`)}${R("Signal to noise", `${i.snr} from ${i.dips} dips`)}${R("Size if a planet", `${i.rp} Earth radii`)}${R("Months with the dip", seen(i))}${R("Flagged by NASA's search", i.nasa ? "yes, not on the TOI list" : i.nasa === false ? "no" : "not known")}
      ${R("Next dips (UTC)", nextDips(i).map((d) => `${d.at.toISOString().slice(0, 16).replace("T", " ")} ± ${d.err.toFixed(1)} h`).join("<br>"))}</table>
    <h4>Checks</h4><table class="t">${Object.entries(ctx.checks).filter(([k]) => i.checks[k]).map(([k, n]) => R(n, `${i.checks[k][0] ? "Passed" : "Open"}. ${esc(i.checks[k][1])}`)).join("")}</table>
    ${i.months?.tested?.length ? `<h4>Other months</h4><p>${i.months.tested.map((x) => `Sector ${x.sector}: ${x.ok ? "same dip" : "not clearly there"}, ${n0(x.depth_ppm)} ppm, signal ${x.snr}`).join(". ")}.</p>` : ""}
    <p><small>Data: NASA TESS, MAST at STScI. Errors are rough estimates, not a full fit. Dip times are good to about 10 minutes on top of the error shown. Code: ${REPO}${proof?.doc.software.commit ? `, version ${esc(proof.doc.software.commit.slice(0, 10))}` : ""}.${proof?.same ? `<br>Data file ${esc(proof.file)}, SHA-256 ${proof.sha}` : ""}</small></p>`;
  const draw = () => { if (!c) return; ctx.chart(paper.querySelector('[data-c="fold"]'), { points: c.points, line: c.fold, xlab: "hours from the middle of the dip", ylab: "Brightness around the dip", xfmt: (v) => `${+v.toFixed(1)}` });
    const a = c.month[0][0]; ctx.chart(paper.querySelector('[data-c="month"]'), { points: c.month.map(([x, y]) => [x - a, y]), marks: c.mids.map((v) => v - a), xlab: "days", ylab: "Brightness over the month", xfmt: (v) => `${+v.toFixed(1)}`, H: 190 }); };
  draw(); $("#tuSee").ontoggle = draw;
  $("#tuPrint").onclick = () => {
    draw(); document.querySelector("#printRoot")?.remove();
    const r = Object.assign(document.createElement("div"), { id: "printRoot", className: "paper", innerHTML: paper.innerHTML }), old = document.title;
    document.body.append(r); document.title = `Proof report TIC ${s.tic}`; addEventListener("afterprint", () => { r.remove(); document.title = old; }, { once: true }); print();
  };
}
