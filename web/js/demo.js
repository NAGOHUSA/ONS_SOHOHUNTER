// What a free account (or a visitor) can try: real examples of what the supporter tools do. Every example says what it is: the comet demo uses
// a report that is already public, the planet quiz uses planets that are already known, and drawn practice pictures are called drawn.
import { checks, lines, motion } from "./lapse.js";

const DEMO = "report_gh_20261228101013";                                 // a comet nobody can see in a single picture
const FREE = "Free account", PAID = "Supporter";
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
export const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
export const get = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(r.status); return r.json(); };
const badge = (who) => `<span class="who-can ${who === PAID ? "paid" : ""}">${who}</span>`;
const picture = (src) => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = src; });
/** Runs fn once, when the element comes near the screen. */
export const near = (el, fn) => { const o = new IntersectionObserver((E) => { if (E.some((e) => e.isIntersecting)) { o.disconnect(); fn(); } }, { rootMargin: "300px" }); o.observe(el); };
let report;
const load = () => (report ||= get("submitted/reports.json").then(({ reports }) => reports.find((r) => r.id === DEMO && r.lapse) || reports.find((r) => r.lapse)));
const day = (iso, o = { month: "long", day: "numeric" }) => new Date(iso).toLocaleDateString("en-US", { timeZone: "UTC", ...o });
/** One close-up out of a sheet (three pictures in a row, 528 x 297 each). */
const frame = (g, img, k, w, h) => g.drawImage(img, (k % 3) * 528, Math.floor(k / 3) * 297, 528, 297, 0, 0, w, h);

// ---------------------------------------------------------------- 1. find the comet
/** next: {href, label}: where the last step leads. */
export async function cometDemo(box, next) {
  const R = await load(), L = R.lapse, N = L.t.length, [bx, by, bw, bh] = L.box, W = 1056, H = 594;
  const at = (k) => [(L.x[k] - bx) / bw * W, (L.y[k] - by) / bh * H], m = motion(L), C = checks(R), good = C.filter(([s]) => s === "good").length;
  const each = (L.each || []).filter((v) => v != null).sort((a, b) => a - b), typical = each[each.length >> 1];
  box.innerHTML = `<div class="demo-stage"><canvas width="${W}" height="${H}" role="img" aria-label="Real SOHO pictures from ${day(R.first)}"></canvas><span class="stamp"></span></div>
    <div class="demo-side"><ol class="demo-steps">${["Look", "Clean", "Add", "Result"].map((t, i) => `<li><button data-i="${i}">${t}</button></li>`).join("")}</ol><div class="demo-text" aria-live="polite"></div><div class="actions"></div></div>`;
  const $ = (s) => box.querySelector(s), cv = $("canvas"), g = cv.getContext("2d"), S = { i: 0, k: 0, guess: null, last: 0, held: 0, seen: 0 }, img = {};
  const sheet = (n) => { if (!img[n]) { img[n] = {}; picture(`${L.base}-${n}.webp`).then((p) => { img[n].p = p; draw(); }).catch(() => { img[n].bad = true; draw(); }); } return img[n].p; };
  const luck = R.review?.control;
  const steps = [
    { who: FREE, h: `There is a comet in these ${N} pictures`, p: () => S.guess ? `<b>It was here, inside the circle.</b> ${S.guess < 40 ? "You tapped right next to it. That is luck, because" : "Don't feel bad:"} nobody can see it in a single picture. It stands out from the grain by only ${typical.toFixed(1)}σ. The bright dots are stars and particles hitting the camera.`
      : `The SOHO spacecraft took them on ${day(R.first)}. The black part is outside the camera's view, and the glow is the Sun's outer atmosphere. <b>Tap where you think the comet is.</b>` },
    { who: FREE, h: "Take away the Sun's glow", p: () => `Everything that stays the same is removed, so only what changes is left. You can do this with today's pictures in Comets. There are more dots now, but which one is the comet?` },
    { who: PAID, h: "Add the pictures along its path", p: () => `The search tries many possible comet paths. For each one it shifts the pictures so a comet on that path would stand still, then adds them up. The grain fades and the comet stays.
      <span class="meter"><i style="width:${Math.min(100, L.signal[S.k] / 14 * 100)}%"></i>${luck ? `<em style="left:${luck / 14 * 100}%"></em>` : ""}</span><span class="meter-t"><b>${L.signal[S.k].toFixed(1)}σ</b> after ${S.k + 1} of ${N} pictures${luck ? `. Chance alone reached ${luck}σ (the line)` : ""}</span>` },
    { who: PAID, h: "Know what it is, and report it", p: () => `<dl class="kv"><div><dt>Signal</dt><dd>${R.sigma}σ</dd></div><div><dt>Speed</dt><dd>${Math.round(m.kms)} km/s</dd></div><div><dt>Checks</dt><dd>${good} of ${C.length} support it</dd></div></dl>
      <pre class="mono">${esc(lines(L).split("\n").slice(0, 3).join("\n"))}\n… ${(L.filed || []).length} positions, ready to send</pre>
      <span>Greg reported this comet to the Sungrazer Project${R.endorsed_by?.length ? `, and ${esc(R.endorsed_by[0])} endorsed it` : ""}. The experts still have to confirm it.</span>` },
  ];
  function text() { const s = steps[S.i]; $(".demo-text").innerHTML = `${badge(s.who)}<h3>${s.h}</h3><p>${s.p()}</p>`; }
  function go(i) {
    S.i = i; S.k = i === 2 ? 0 : S.k % N; S.last = 0; S.held = 0; S.seen = Math.max(S.seen, i);
    box.querySelectorAll("[data-i]").forEach((b, j) => { b.setAttribute("aria-current", j === i ? "step" : "false"); b.classList.toggle("done", j < S.seen); });
    if (calm && i === 2) S.k = N - 1;
    text();
    $(".actions").innerHTML = (i < 3 ? `<button class="btn" data-go="${i + 1}">${["Take the glow away", "Add the pictures", "See the result"][i]}</button>` : `<a class="btn" href="${next.href}">${next.label}</a><a class="btn ghost" href="${next.more || `report?id=${R.id}`}">${next.moreLabel || "Open the full report"}</a>`)
      + (i ? `<button class="btn ghost" data-go="${i - 1}">Back</button>` : "");
    draw();
  }
  const ring = (k, r = 30) => { const [x, y] = at(k); g.strokeStyle = "#ffb347"; g.lineWidth = 3; g.beginPath(); g.arc(x, y, r, 0, 7); g.stroke(); };
  function draw() {
    const kind = ["raw", "clean", "add", "clean"][S.i], p = sheet(kind);
    g.fillStyle = "#05070b"; g.fillRect(0, 0, W, H);
    if (!p) { g.fillStyle = "#8b9bb5"; g.font = "24px system-ui"; g.textAlign = "center"; g.fillText(img[kind]?.bad ? "This picture could not be loaded" : "Loading pictures…", W / 2, H / 2); return; }
    if (kind === "add") { g.drawImage(p, (S.k % 6) * 164, Math.floor(S.k / 6) * 164, 164, 164, (W - H) / 2, 0, H, H); g.strokeStyle = "#ffb347"; g.lineWidth = 3; g.beginPath(); g.arc(W / 2, H / 2, 58, 0, 7); g.stroke(); }
    else frame(g, p, S.k, W, H);
    if (S.i === 0 && S.guess) ring(S.k);
    if (S.i === 3) { g.strokeStyle = "rgba(255,179,71,.8)"; g.lineWidth = 2; g.beginPath(); L.x.forEach((_, k) => g[k ? "lineTo" : "moveTo"](...at(k))); g.stroke(); ring(S.k); }
    $(".stamp").textContent = kind === "add" ? `${S.k + 1} of ${N} added` : `${S.k + 1} of ${N} · ${L.t[S.k].slice(11, 16)} UT`;
  }
  cv.onclick = (e) => { if (S.i) return; const b = cv.getBoundingClientRect(), [x, y] = at(S.k); S.guess = Math.max(1, Math.hypot((e.clientX - b.left) / b.width * W - x, (e.clientY - b.top) / b.height * H - y)); text(); draw(); };
  box.onclick = (e) => { const i = e.target.dataset?.go ?? e.target.dataset?.i; if (i != null) go(+i); };
  let on = false; new IntersectionObserver((E) => { on = E.at(-1).isIntersecting; }).observe(cv);
  setInterval(() => {
    if (calm || !on || document.hidden) return;
    if (S.i === 2 && S.k === N - 1 && S.held++ < 14) return;              // rest on the finished sum
    S.held = 0; S.k = (S.k + 1) % N; if (S.i === 2) text(); draw();
  }, 260);
  sheet("raw"); go(0); for (const k of ["clean", "add"]) sheet(k);
}

// ---------------------------------------------------------------- 2. the same picture, free and supporter
export async function compare(box) {
  const R = await load(), L = R.lapse, N = L.t.length, [bx, by, bw, bh] = L.box, W = 1056, H = 594, k0 = N >> 1;
  box.innerHTML = `<div class="cmp"><canvas width="${W}" height="${H}" role="img" aria-label="A real picture with the glow removed. On the right the supporter tools add the comet path, its time and its position."></canvas>
    <span class="cmp-l">Free</span><span class="cmp-r">Supporter</span><input type="range" min="0" max="100" value="50" aria-label="Move to compare Free and Supporter"></div>`;
  const cv = box.querySelector("canvas"), g = cv.getContext("2d"), r = box.querySelector("input"), at = (k) => [(L.x[k] - bx) / bw * W, (L.y[k] - by) / bh * H];
  const clean = await picture(`${L.base}-clean.webp`);
  const tag = (x, y, t) => { g.font = "600 22px system-ui"; const w = g.measureText(t).width + 22; const X = Math.min(W - w - 8, x); g.fillStyle = "rgba(5,7,11,.86)"; g.fillRect(X, y - 24, w, 34); g.fillStyle = "#ffb347"; g.fillText(t, X + 11, y); };
  const draw = () => {
    const cut = r.value / 100 * W, [x, y] = at(k0);
    frame(g, clean, k0, W, H);
    g.save(); g.beginPath(); g.rect(cut, 0, W - cut, H); g.clip();
    g.strokeStyle = "rgba(255,179,71,.85)"; g.lineWidth = 2.5; g.beginPath(); L.x.forEach((_, k) => g[k ? "lineTo" : "moveTo"](...at(k))); g.stroke();
    g.beginPath(); g.arc(x, y, 28, 0, 7); g.lineWidth = 3; g.stroke();
    tag(x + 50, y + 66, `${R.group || "Sungrazing"} comet path · ${R.sigma}σ`); tag(x + 50, y + 106, `${L.t[k0].slice(11, 16)} UT · x ${L.x[k0].toFixed(0)}, y ${L.y[k0].toFixed(0)}`);
    g.restore(); g.fillStyle = "#fff"; g.fillRect(cut - 1.5, 0, 3, H);
    box.firstElementChild.style.setProperty("--cut", `${r.value}%`);
  };
  r.oninput = draw; draw();
}

// ---------------------------------------------------------------- 3. planet or impostor
export async function planetQuiz(box) {
  const d = await get("data/public/planets.json").catch(() => null), known = (d?.refound || []).filter((p) => p.class === "planet" && p.fold?.length > 20 && p.depth_ppm > 4000).slice(0, 2);
  const wave = (f) => Array.from({ length: 61 }, (_, i) => { const x = (i - 30) / 3; return [x, f(x) + Math.sin(i * 12.9) * 140]; });
  const Q = [
    ...known.map((p) => ({ planet: true, fold: p.fold, real: `Real light from ${p.name}, seen by NASA's TESS telescope`, why: `<b>It's a planet: ${esc(p.name)}.</b> A flat bottom and steep sides mean a small dark disk crossed the star. It comes back every ${p.period.toFixed(1)} days. Our search found it again without being told it was there.` })),
    { fold: wave((x) => -9000 * Math.max(0, 1 - Math.abs(x) / 3.4) - 2600 * Math.max(0, 1 - Math.abs(x - 8.2) / 1.5)), real: "Drawn example", why: "<b>An impostor: two stars.</b> The dip is V-shaped, and a second, smaller dip follows. A planet has no light of its own, so it makes no second dip." },
    { fold: wave((x) => -3800 * Math.sin(x / 1.9 + 1.6)), real: "Drawn example", why: "<b>An impostor: a spotty star.</b> Dark spots turning in and out of view make gentle waves. A planet makes a short, sharp dip." },
  ];
  const order = [2, 0, 3, 1].filter((i) => i < Q.length), S = { n: 0, right: 0, done: false };
  const curve = (F) => { const xs = F.map((p) => p[0]), ys = F.map((p) => p[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    return F.map(([x, y]) => `<circle cx="${(14 + (x - x0) / (x1 - x0) * 412).toFixed(1)}" cy="${(150 - (y - y0) / (y1 - y0) * 128).toFixed(1)}" r="3.4"/>`).join(""); };
  function show() {
    const q = Q[order[S.n]];
    box.innerHTML = `<div class="quiz-pic"><svg viewBox="0 0 440 170" role="img" aria-label="Brightness of a star over a few hours">${curve(q.fold)}</svg><small>${S.done ? esc(q.real) : `Star ${S.n + 1} of ${order.length}. Each dot is the star's brightness; time runs left to right.`}</small></div>
      <div class="demo-side"><div class="demo-text" aria-live="polite">${badge(FREE)}<h3>${S.done ? (S.ok ? "Right!" : "Not this time") : "Planet or impostor?"}</h3><p>${S.done ? q.why : "This star got dimmer for a while. Did a planet pass in front of it, or is something fooling us?"}</p></div>
      <div class="actions">${S.done ? (S.n < order.length - 1 ? `<button class="btn" data-n>Next star</button>` : `<span class="quiz-end">You got ${S.right} of ${order.length}.</span><button class="btn ghost" data-again>Play again</button>`) : `<button class="btn" data-a="1">Planet</button><button class="btn" data-a="0">Impostor</button>`}</div></div>`;
  }
  box.onclick = (e) => { const b = e.target.closest("button"); if (!b) return;
    if (b.dataset.a) { S.ok = !!+b.dataset.a === !!Q[order[S.n]].planet; S.right += S.ok; S.done = true; } else if ("n" in b.dataset) { S.n++; S.done = false; } else { S.n = 0; S.right = 0; S.done = false; }
    show(); box.querySelector(".actions button")?.focus({ preventScroll: true }); };
  show();
}

// ---------------------------------------------------------------- 4. find the dot that moves
export function skyGame(box) {
  const W = 560, F = 4;
  box.innerHTML = `<div class="demo-stage sq"><canvas width="${W}" height="${W}" role="img" aria-label="Practice pictures of the same stars. One dot moves."></canvas><span class="stamp"></span></div><div class="demo-side"><div class="demo-text" aria-live="polite"></div><div class="actions"></div></div>`;
  const $ = (s) => box.querySelector(s), cv = $("canvas"), g = cv.getContext("2d"), S = { k: 0, found: false, miss: 0 };
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const stars = Array.from({ length: 62 }, () => [rnd() * W, rnd() * W, 1.2 + rnd() ** 4 * 5]), grain = Array.from({ length: F }, () => Array.from({ length: 900 }, () => [rnd() * W, rnd() * W, rnd()])), mover = (k) => [168 + k * 58, 372 - k * 37];
  const dot = (x, y, r) => { const q = g.createRadialGradient(x, y, 0, x, y, r * 2.4); q.addColorStop(0, "#fff"); q.addColorStop(.4, "rgba(220,230,255,.75)"); q.addColorStop(1, "rgba(220,230,255,0)"); g.fillStyle = q; g.beginPath(); g.arc(x, y, r * 2.4, 0, 7); g.fill(); };
  const draw = () => {
    g.fillStyle = "#070a12"; g.fillRect(0, 0, W, W);
    for (const [x, y, a] of grain[S.k]) { g.fillStyle = `rgba(190,205,235,${a * .3})`; g.fillRect(x, y, 2, 2); }
    for (const s of stars) dot(...s); dot(...mover(S.k), 3.1);
    if (S.found) { g.strokeStyle = "#ff5fa2"; g.lineWidth = 2.5; g.beginPath(); g.moveTo(...mover(0)); g.lineTo(...mover(F - 1)); g.stroke(); g.strokeStyle = "#ffb347"; g.beginPath(); g.arc(...mover(S.k), 16, 0, 7); g.stroke(); }
    $(".stamp").textContent = `Picture ${S.k + 1} of ${F} · drawn for practice`;
  };
  const text = () => { $(".demo-text").innerHTML = `${badge(FREE)}<h3>${S.found ? "That's the one" : "One of these dots moves"}</h3><p>${S.found ? "Stars stay put and this one doesn't, so it is much closer to us: an asteroid, a comet or something new. The pink line is its path. Next comes the hard part: is it already on a list?" : `Astronomers found Pluto this way: flip between pictures of the same sky and look for the dot that jumps. <b>Tap it.</b>${S.miss ? " <br>That one stays in place, so it's a star. Watch for a small dot that goes up and to the right." : ""}`}</p>`;
    $(".actions").innerHTML = S.found ? `<button class="btn ghost" data-again>Play again</button>` : `<button class="btn ghost" data-step>Next picture</button>`; };
  cv.onclick = (e) => { const b = cv.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * W, y = (e.clientY - b.top) / b.height * W; if (S.found) return;
    if ([...Array(F).keys()].some((k) => Math.hypot(mover(k)[0] - x, mover(k)[1] - y) < 26)) S.found = true; else S.miss++; text(); draw(); };
  $(".actions").onclick = (e) => { if ("again" in e.target.dataset) { S.found = false; S.miss = 0; text(); } S.k = (S.k + 1) % F; draw(); };
  text(); draw(); if (!calm) setInterval(() => { if (!document.hidden) { S.k = (S.k + 1) % F; draw(); } }, 650);
}

// ---------------------------------------------------------------- the offer, the same block on every free page
const ROWS = [["Sun pictures from four cameras, with playback", 1, 1], ["Difference and glow-removed views", 1, 1], ["Every comet Greg reported, with its time-lapse", 1, 1],
  ["Every track the search follows, drawn on the picture", 0, 1], ["Scores, checks, times and positions", 0, 1], ["Measure an object and fill in the official report", 0, 1],
  ["Planets: the light curve and 14 checks behind each result", 0, 1], ["Deep sky: flip through the real survey pictures", 0, 1]];
export async function offer(box) {
  const me = await get("/api/me").catch(() => ({}));
  box.innerHTML = `<div class="offer-t"><table class="cmp-t"><thead><tr><th></th><th scope="col">Free</th><th scope="col">Supporter</th></tr></thead><tbody>${ROWS.map(([t, a, b]) => `<tr><th scope="row">${t}</th>${[a, b].map((v) => `<td>${v ? '<span class="y" aria-label="yes">✓</span>' : '<span class="n" aria-label="no">–</span>'}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
    <div class="offer-b"><h3>Become a supporter</h3><div class="plans2"><button class="plan2" data-plan="year"><b>$40 a year</b><span>$3.33 a month, 4 months free</span></button><button class="plan2" data-plan="month"><b>$5 a month</b><span>Cancel any time</span></button></div>
      <p class="muted" role="status">${me.canBuy ? "You pay on Stripe's secure page. It renews until you cancel, which you can do any time on your account page." : me.level === "full" ? "You already have full access." : "Memberships are not open right now."}</p>
      <p class="muted">Good to know: finds that Greg hasn't reported yet stay private, and nobody can promise you a discovery. <a href="terms">Terms</a></p></div>`;
  for (const b of box.querySelectorAll("[data-plan]")) { b.disabled = !me.canBuy;
    b.onclick = async () => { const say = box.querySelector("[role=status]"); b.disabled = true; say.textContent = "Opening the payment page…";
      try { const r = await fetch("/api/billing/checkout", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ plan: b.dataset.plan }) }); const j = await r.json(); if (!r.ok) throw new Error(j.error); location.href = j.url; }
      catch { say.textContent = "The payment page didn't open. Try again in a minute."; b.disabled = false; } }; }
}
/** Starts every demo block on the page: <div data-demo="comet">. */
export function start(next = { href: "account#plans", label: "Become a supporter" }) {
  const make = { comet: (b) => cometDemo(b, next), compare, quiz: planetQuiz, sky: skyGame, offer };
  document.querySelectorAll("[data-demo]").forEach((b) => near(b, async () => { try { await make[b.dataset.demo](b); } catch { b.innerHTML = `<p class="muted">This example could not be loaded. Reload the page to try again.</p>`; } }));
}
