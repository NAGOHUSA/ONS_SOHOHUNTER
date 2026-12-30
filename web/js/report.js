// One filed report up close: report.html?id=report_gh_...  Data: submitted/reports.json and the picture sheets named in its `lapse` block
// (scripts/report_media.py). The same pictures play on the live stream. A report without `lapse` shows its two still pictures.
import { LEVEL } from "./data.js";
import { report, tone } from "./items.js";
import { checks, filedAt, hours, lines, motion, original, span, sunDist } from "./lapse.js";

const $ = (s) => document.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const day = (iso, o = { month: "long", day: "numeric", year: "numeric" }) => new Date(iso).toLocaleDateString("en-US", { timeZone: "UTC", ...o });
const ut = (iso) => iso.slice(11, 16), big = (v) => (v >= 1e6 ? `${(v / 1e6).toFixed(1)} million` : (Math.round(v / 1e4) * 1e4).toLocaleString("en-US"));
const secure = (u) => (/^https:\/\//.test(u || "") ? u : null);
const FAMILY = {
  Kreutz: "It moves like the Kreutz family: pieces of one giant comet that broke apart long ago. They all dive at the Sun on nearly the same path, and most do not survive.",
  Meyer: "It moves like the Meyer family: small comets that share one path around the Sun. Nobody knows which comet they came from.",
  Marsden: "It moves like the Marsden family: small comets that share one path around the Sun and may come back every few years.",
  Kracht: "It moves like the Kracht family: small comets that share one path around the Sun and may come back every few years.",
};
const MODES = {
  raw: ["Close up", "The original pictures, enlarged around the path and otherwise unchanged. Dots that drift right together are stars. Specks that show up once are particles hitting the camera."],
  clean: ["Glow removed", "The same pictures after the Sun's steady glow and the camera's stripes are taken out. Watch for a faint dot that stays inside the circle."],
  both: ["Side by side", "Original on the left, glow removed on the right, always the same picture."],
  wide: ["Whole view", "Everything the camera saw. A disk blocks the Sun, and the white ring is the Sun's real size. The box is the close-up."],
  add: ["Added together", "Each picture is shifted so the moving dot stays in the middle, then averaged with the ones before it. Random grain fades. Something real stays."],
};
const BASE = { raw: ["raw", 3, 528, 297], clean: ["clean", 3, 528, 297], wide: ["wide", 5, 440, 440], add: ["add", 6, 164, 164] };
const S = { mode: "raw", k: 0, on: !matchMedia("(prefers-reduced-motion: reduce)").matches, last: 0, img: {} };
let R, L, N;
const cv = $("#cv"), g = cv.getContext("2d");

const sheet = (k) => (S.img[k] ||= new Promise((ok, no) => { const i = new Image(); i.onload = () => { S.img[k].ready = i; ok(i); draw(); }; i.onerror = no; i.src = `${L.base}-${BASE[k][0]}.webp`; }));
function tile(kind, x, y, w, h, from) {                                   // one picture out of a sheet; from = part of it (0..1): x, y, w, h
  const p = sheet(kind); p.catch(() => {});
  if (!p.ready) { g.fillStyle = "#8b9bb5"; g.font = "22px system-ui"; g.textAlign = "center"; g.fillText("Loading pictures…", x + w / 2, y + h / 2); return; }
  const [, cols, tw, th] = BASE[kind], [fx, fy, fw, fh] = from || [0, 0, 1, 1];
  g.imageSmoothingEnabled = true; g.filter = +$("#contrast").value > 1 ? `contrast(${$("#contrast").value})` : "none";
  g.drawImage(p.ready, ((S.k % cols) + fx) * tw, (Math.floor(S.k / cols) + fy) * th, tw * fw, th * fh, x, y, w, h);
  g.filter = "none";
}
/** Where a pane shows the sky: 1024 px pixels -> canvas. Also used the other way round for the pointer. */
function panes() {
  const [bx, by, bw, bh] = L.box, z = +$("#zoom").value, W = cv.width, Ht = cv.height;
  if (S.mode === "add") return [];
  if (S.mode === "wide") return [{ kind: "wide", x: (W - Ht) / 2, y: 0, w: Ht, h: Ht, sx: 0, sy: 0, sw: 1024, sh: 1024 }];
  const sw = bw / z, sh = bh / z, sx = Math.min(Math.max(L.x[S.k] - sw / 2, bx), bx + bw - sw), sy = Math.min(Math.max(L.y[S.k] - sh / 2, by), by + bh - sh);
  const one = (kind, x, y, w, h) => ({ kind, x, y, w, h, sx, sy, sw, sh });
  return S.mode === "both" ? [one("raw", 0, 148, 524, 295), one("clean", 532, 148, 524, 295)] : [one(S.mode, 0, 0, W, Ht)];
}
function draw() {
  if (!L) return;
  const [bx, by, bw, bh] = L.box, k = S.k;
  g.fillStyle = "#05070b"; g.fillRect(0, 0, cv.width, cv.height);
  for (const p of panes()) {
    tile(p.kind, p.x, p.y, p.w, p.h, p.kind === "wide" ? null : [(p.sx - bx) / bw, (p.sy - by) / bh, p.sw / bw, p.sh / bh]);
    const X = (x) => p.x + ((x - p.sx) / p.sw) * p.w, Y = (y) => p.y + ((y - p.sy) / p.sh) * p.h;
    g.save(); g.beginPath(); g.rect(p.x, p.y, p.w, p.h); g.clip(); g.strokeStyle = "#ffb347"; g.lineWidth = 2;
    if ($("#path").checked) { g.globalAlpha = .75; g.beginPath(); L.x.forEach((x, i) => g[i ? "lineTo" : "moveTo"](X(x), Y(L.y[i]))); g.stroke(); g.globalAlpha = 1; }
    if ($("#ring").checked) { g.beginPath(); g.arc(X(L.x[k]), Y(L.y[k]), p.kind === "wide" ? 11 : S.mode === "both" ? 17 : 30, 0, 7); g.stroke(); }
    if (p.kind === "wide") { g.strokeStyle = "rgba(138,180,255,.8)"; g.strokeRect(X(bx), Y(by), (bw / p.sw) * p.w, (bh / p.sh) * p.h); }
    g.restore();
  }
  if (S.mode === "add") {
    tile("add", 231, 0, 594, 594);
    if ($("#ring").checked) { g.strokeStyle = "#ffb347"; g.lineWidth = 3; g.beginPath(); g.arc(528, 297, 58, 0, 7); g.stroke(); }
  }
  $("#stamp").textContent = S.mode === "add" ? `${k + 1} of ${N} added · ${L.signal[k].toFixed(1)}σ` : `${k + 1} of ${N} · ${L.t[k].slice(0, 10)} ${ut(L.t[k])} UT`;
  $("#pos").value = k;
  document.querySelectorAll("#frames tr[data-k]").forEach((r) => r.classList.toggle("on", +r.dataset.k === k));
  document.querySelectorAll("#chart [data-k]").forEach((c) => c.classList.toggle("on", +c.dataset.k === k));
}
const show = (k) => { S.k = (k + N) % N; draw(); };
const play = (on) => { S.on = on; $("#play").textContent = on ? "Pause" : "Play"; };
const step = (d) => { play(false); show(S.k + d); };
function tick(now) {
  const wait = (S.k === N - 1 ? 1200 : 0) + 1000 / +$("#speed").value;     // rests on the last picture
  if (S.on && !document.hidden && now - S.last > wait) { S.last = now; show(S.k + 1); }
  requestAnimationFrame(tick);
}
function mode(m) {
  S.mode = m;
  $("#modes").innerHTML = Object.entries(MODES).map(([k, [n]]) => `<button data-m="${k}" class="${k === m ? "on" : ""}" aria-pressed="${k === m}">${n}</button>`).join("");
  $("#explain").textContent = MODES[m][1];
  $("#zoomL").hidden = m === "wide" || m === "add"; $("#pathL").hidden = m === "add"; $("#hud").hidden = true;
  draw();
}

function chart() {
  const W = 640, Ht = 260, l = 40, b = 34, V = R.review || {}, top = Math.max(8, ...L.signal) * 1.12, X = (i) => l + 16 + (i / (N - 1)) * (W - l - 34), Y = (v) => Ht - b - (Math.min(top, Math.max(0, v)) / top) * (Ht - b - 12), bw = Math.min(18, (W - l) / N / 2);
  const grid = []; for (let v = 0; v <= top; v += top > 12 ? 4 : 2) grid.push(`<line x1="${l}" x2="${W}" y1="${Y(v)}" y2="${Y(v)}" class="gl"/><text x="${l - 7}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`);
  $("#chart").innerHTML = `<svg viewBox="0 0 ${W} ${Ht}" role="img" aria-label="Signal rises to ${L.signal.at(-1)} sigma after ${N} pictures">${grid.join("")}
    ${(L.each || []).map((v, i) => (v == null ? "" : `<rect x="${X(i) - bw / 2}" y="${Y(v)}" width="${bw}" height="${Math.max(1, Y(0) - Y(v))}" rx="2" class="each"/>`)).join("")}
    ${V.control ? `<line x1="${l}" x2="${W}" y1="${Y(V.control)}" y2="${Y(V.control)}" class="luck"/><text x="${W - 4}" y="${Y(V.control) - 6}" text-anchor="end" class="luckT">best made-up path ${V.control}σ</text>` : ""}
    <polyline points="${L.signal.map((v, i) => `${X(i)},${Y(v)}`).join(" ")}" class="sum"/>
    ${L.signal.map((v, i) => `<g data-k="${i}" tabindex="-1"><rect x="${X(i) - (W - l) / N / 2}" y="0" width="${(W - l) / N}" height="${Ht}" fill="transparent"/><circle cx="${X(i)}" cy="${Y(v)}" r="4"/><title>${ut(L.t[i])} UT: ${L.each?.[i] ?? "no data"}σ alone, ${v}σ after ${i + 1}</title></g>`).join("")}
    <text x="${X(0)}" y="${Ht - 10}" text-anchor="middle">1</text><text x="${X(N - 1)}" y="${Ht - 10}" text-anchor="middle">${N}</text><text x="${(l + W) / 2}" y="${Ht - 10}" text-anchor="middle">pictures added</text></svg>`;
  $("#chartNote").innerHTML = `Orange line: all pictures up to that one. Blue bars: each picture alone. σ is how far something stands out from the noise. In the sum no single picture counts for more than ${L.cap || 4}σ, so one bright speck cannot fake a comet. This is a fresh measurement for this page (${L.signal.at(-1)}σ), so it can differ a little from the search's own result (${R.sigma}σ).`;
  $("#chart").onclick = (e) => { const k = e.target.closest("[data-k]")?.dataset.k; if (k != null) { play(false); show(+k); } };
}
function table() {
  if (LEVEL === "free") {                                  // free members get the pictures and the signal; positions are part of the supporter tools
    $("#frames").innerHTML = `<thead><tr><th>#</th><th>Time (UT)</th><th>Alone</th><th>Added</th></tr></thead><tbody>${L.t.map((t, i) => `<tr data-k="${i}"><td>${i + 1}</td><td>${ut(t)}</td><td>${L.each?.[i] == null ? "n/a" : `${L.each[i].toFixed(1)}σ`}</td><td>${L.signal[i].toFixed(1)}σ</td></tr>`).join("")}</tbody>`;
    $("#frames").parentElement.nextElementSibling.innerHTML = `Click a row to see that picture. Supporters also get the position in every picture, ready to paste into a report. <a href="account#plans">Compare accounts</a>`;
    return rows();
  }
  const at = new Map((L.filed || []).map(([t, x, y]) => [Date.parse(t), [x, y]]));
  $("#frames").innerHTML = `<thead><tr><th>#</th><th>Time (UT)</th><th>Filed x, y</th><th>Smooth path</th><th>From the Sun</th><th>Alone</th><th>Added</th><th></th></tr></thead><tbody>${L.t.map((t, i) => {
    const f = at.get(Date.parse(t));
    return `<tr data-k="${i}"><td>${i + 1}</td><td>${ut(t)}</td><td>${f ? f.join(", ") : "none"}</td><td>${L.x[i].toFixed(1)}, ${L.y[i].toFixed(1)}</td><td>${sunDist(L, L.x[i], L.y[i]).toFixed(2)} R☉</td><td>${L.each?.[i] == null ? "n/a" : `${L.each[i].toFixed(1)}σ`}</td><td>${L.signal[i].toFixed(1)}σ</td><td><a href="${original(t)}" target="_blank" rel="noopener">Original ↗</a></td></tr>`;
  }).join("")}</tbody>`;
  rows();
}
function rows() {
  $("#frames").onclick = (e) => { if (e.target.closest("a")) return; const k = e.target.closest("tr[data-k]")?.dataset.k; if (k != null) { play(false); show(+k); $("#viewer").scrollIntoView({ behavior: "smooth", block: "nearest" }); } };
}

function header(all) {
  const i = all.indexOf(R), ok = R.status === "confirmed", f = filedAt(R.id), name = `${ok ? "" : "Possible "}${R.group ? `${R.group} ` : ""}comet, ${day(R.first)}`, who = R.endorsed_by || [];
  $("#title").textContent = name; document.title = `${name} · Sky Hunt`;
  $("#sub").textContent = `${R.camera} · ${ut(R.first)} to ${ut(R.last)} UT · ${R.frames} pictures · ${R.id}`;
  $("#head").className = `head ${tone(report(R))}`;
  const url = secure(R.url); if (url) { $("#official").href = url; $("#official").hidden = false; }
  const go = (r, t) => (r ? `<a href="report.html?id=${encodeURIComponent(r.id)}">${t}</a>` : "");
  $("#walk").innerHTML = [go(all[i - 1], "‹ Newer"), `Report ${i + 1} of ${all.length}`, go(all[i + 1], "Older ›")].filter(Boolean).join(" · ");
  const st = [["Spotted", `In SOHO pictures of ${day(R.first, { month: "short", day: "numeric" })}`, true], ["Reported", f ? `By Greg, ${day(f.date, { month: "short", day: "numeric" })}, ${f.time} ET` : "By Greg", true],
    ["Endorsed", who.length ? `By ${who.join(" and ")}` : "Waiting for another comet hunter", who.length > 0 || ok], ["Confirmed", ok ? "By the Sungrazer Project" : "Waiting for the Sungrazer Project", ok]];
  $("#steps").innerHTML = st.map(([t, d, on]) => `<li class="${on ? "on" : ""}"><b>${t}</b><span>${esc(d)}</span></li>`).join("");
}
function facts() {
  $("#family").textContent = FAMILY[R.group] || "It moves like a small comet passing close to the Sun.";
  const m = motion(L), rows = [["Speed", `${big(m.mph)} mph`], ["", `${Math.round(m.kms)} km/s`], ["In the picture", `${m.pxh.toFixed(1)} px/h`], ["Watched for", span(L)], ["Crossed", `${big(m.miles)} miles`], ["Closest here", `${big(m.nearMiles)} miles`],
    ["From the Sun, first", `${m.r0.toFixed(1)} R☉`], ["From the Sun, last", `${m.r1.toFixed(1)} R☉`], ["Search result", `${R.sigma}σ`]];
  rows[1][0] = "Speed, metric";
  $("#facts").innerHTML = rows.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("");
}
function verdicts() {
  const word = { good: "Supports it", care: "Be careful", none: "No help either way" };
  $("#checks").innerHTML = checks(R).map(([s, t, d, u]) => `<li class="${s in word ? s : "none"}"><i aria-hidden="true">${s === "good" ? "✓" : s === "care" ? "!" : "–"}</i><div><b>${esc(t)}</b><small>${word[s] || word.none}</small><p>${esc(d)}${secure(u) ? ` <a href="${esc(u)}" target="_blank" rel="noopener">Open that report ↗</a>` : ""}</p></div></li>`).join("");
}

function controls() {
  $("#modes").onclick = (e) => { const m = e.target.closest("[data-m]")?.dataset.m; if (m) mode(m); };
  $("#play").onclick = () => play(!S.on); $("#prev").onclick = () => step(-1); $("#next").onclick = () => step(1);
  $("#pos").max = N - 1; $("#pos").oninput = (e) => { play(false); show(+e.target.value); };
  for (const s of ["#ring", "#path", "#zoom", "#contrast"]) $(s).oninput = draw;
  const t0 = Date.parse(L.t[0]); $("#ticks").innerHTML = L.t.map((t, i) => `<i class="hit" style="left:${(i / (N - 1)) * 100}%" title="${ut(t)} UT, ${Math.round((Date.parse(t) - t0) / 6e4)} min"></i>`).join("");
  addEventListener("keydown", (e) => {
    if (e.target.matches("input,select,textarea,button,a") || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === " ") play(!S.on); else if (e.key === "ArrowRight") step(1); else if (e.key === "ArrowLeft") step(-1); else return;
    e.preventDefault();
  });
  cv.onpointermove = (e) => {
    const b = cv.getBoundingClientRect(), x = ((e.clientX - b.left) / b.width) * cv.width, y = ((e.clientY - b.top) / b.height) * cv.height, p = panes().find((q) => x >= q.x && x <= q.x + q.w && y >= q.y && y <= q.y + q.h);
    $("#hud").hidden = !p || LEVEL === "free"; if (!p) return;
    const px = p.sx + ((x - p.x) / p.w) * p.sw, py = p.sy + ((y - p.y) / p.h) * p.sh;
    $("#hud").textContent = `x ${px.toFixed(0)}  y ${py.toFixed(0)}\n${sunDist(L, px, py).toFixed(2)} R☉`;
  };
  cv.onpointerleave = () => { $("#hud").hidden = true; };
  $("#copy").onclick = async (e) => { try { await navigator.clipboard.writeText(lines(L)); e.target.textContent = "Copied"; } catch { e.target.textContent = "Copy was blocked"; } setTimeout(() => { e.target.textContent = "Copy filed positions"; }, 1800); };
}

async function start() {
  const res = await fetch("submitted/reports.json", { cache: "no-cache" });
  if (!res.ok) throw new Error(res.status);
  const all = (await res.json()).reports.slice().sort((a, b) => Date.parse(b.last) - Date.parse(a.last)), id = new URLSearchParams(location.search).get("id");
  R = id ? all.find((r) => r.id === id) : all[0];
  if (!R) { $("#title").textContent = "This report is not on the list"; $("#sub").textContent = "It may have been withdrawn. Go back to all reports to see the current ones."; return; }
  header(all);
  if (!R.lapse) {
    $("#plain").hidden = false;
    $("#plain").innerHTML = `<div class="rep-cols">${[[R.track, "The path in the original picture"], [R.image, "All pictures added together, following the dot"]].filter(([s]) => s).map(([s, t]) => `<figure class="card"><img src="${esc(s)}" alt="${t}"><figcaption class="muted">${t}</figcaption></figure>`).join("")}</div><p class="muted">The time-lapse for this report has not been made yet.</p>`;
    return;
  }
  L = R.lapse; N = L.t.length;
  $("#body").hidden = false;
  controls(); verdicts(); facts(); chart(); table(); play(S.on); mode("raw"); requestAnimationFrame(tick);
  for (const k of ["clean", "wide", "add"]) sheet(k).catch(() => {});
}
start().catch(() => { $("#title").textContent = "The report could not be loaded"; $("#sub").textContent = "Reload the page to try again."; });
