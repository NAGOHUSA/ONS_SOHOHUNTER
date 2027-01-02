const test = require("node:test"), assert = require("node:assert"), http = require("node:http");
const { createApp } = require("../lib/app");
const NOW = Date.parse("2026-12-27T22:30:00Z"), SITE = "https://comets.ournightsky.us", KEY = "k".repeat(40);
const FILES = { "status.json": {}, "detections.json": { detections: [1, 2] }, "deepsky/registry.json": {}, "strips/a.png": 1, "planets/registry.json": {} };
const PIC = "public/img/0123456789abcdef.webp", LEADPIC = "public/img/ffffffffffffffff.webp";
const STREAM = { comets: { frames: [{ img: "0123456789abcdef.webp" }], leads: [{ camera: "C2", score: 91, n: 8, speed: 12, flags: ["stacked"], strip: { img: "ffffffffffffffff.webp" } }] },
  deepsky: { leads: [{ archive: "ZTF", score: 80 }], known: [] },
  next: { totals: { you: 1, auto: 0, others: 1 }, steps: [
    { program: "comets", owner: "you", count: 1, title: "Possible comet in SOHO C2, score 91", why: "Seen in 8 frames, closing in on the Sun.", action: "Blink the frames." },
    { program: "comets", owner: "others", count: 1, title: "Possible comet of Jan 1", why: "Filed with the Sungrazer Project.", action: "Nothing to do." }] },
  reports: [{ id: "filed", lapse: { t: [1] }, image: "submitted/x.webp" }] };
const PLANETS = { totals: { lead: 1 }, leads: [{ period: 3.3, depth_ppm: 900, found: "2026-12-28T04:30:00Z" }] };
const OPEN = ["public/planets.json", "public/stream.json", PIC];

const sha = (x) => require("node:crypto").createHash("sha256").update(x).digest("hex");
function world({ files = FILES, cfg = {} } = {}) {
  const members = {}, clock = { t: NOW }, log = [], activity = [], views = {}, mails = [], errors = [], broken = new Set();
  const store = {
    touchMember: async (u, p) => { const isNew = !members[u]; members[u] = { ...members[u], ...p }; return isNew; }, member: async (u) => (members[u] ? { ...members[u], uid: u } : null),
      members: async () => Object.entries(members).map(([uid, m]) => ({ ...m, uid })), setMember: async (u, c) => { Object.assign(members[u], c); },
      config: async () => ({ ...cfg }), setConfig: async (c) => { Object.assign(cfg, c); }, release: async (id, on) => { cfg.released = [...(cfg.released || []).filter((x) => x !== id), ...(on ? [id] : [])]; },
      addLog: async (e) => { log.push(e); }, log: async () => log ,
      addActivity: async (e) => { if (broken.has("activity")) throw new Error("x"); activity.push(e); }, activity: async () => activity,
      countView: async (uid, day, page) => { if (broken.has("usage")) throw new Error("x"); const r = (views[`${day}_${uid}`] ||= { day, uid, views: {}, at: clock.t }); r.views[page] = (r.views[page] || 0) + 1; }, usage: async () => Object.values(views) };

  const app = createApp({
    mail: { ready: async () => !broken.has("nomail"), send: async (s, t) => { if (broken.has("mail")) throw new Error("x"); mails.push([s, t]); } },
    auth: { verifySessionCookie: async (c) => { if (!members[c]) throw 1; return { uid: c, email: members[c].email || "g@x", email_verified: members[c].verified !== false, firebase: { sign_in_provider: "google.com" } }; },
      verifyIdToken: async (t) => { const [uid, prov, age] = t.split("|"); if (!uid) throw 1; return { uid, email: "g@x", auth_time: NOW / 1000 - Number(age || 0), firebase: { sign_in_provider: prov, identities: { "google.com": ["sub1"] } } }; },
      createSessionCookie: async (t) => t.split("|")[0] },
    store,
    admins: [sha("owner@x")],
    files: { read: async (p) => (p === "public/stream.json" ? Buffer.from(JSON.stringify(STREAM)) : p === "public/planets.json" ? Buffer.from(JSON.stringify(PLANETS)) : p === PIC || p === LEADPIC || p === "public/img-used.json" ? Buffer.from("webp") : p in files ? Buffer.from(JSON.stringify(files[p])) : null) }, sites: [SITE], monitorKey: () => KEY,
    pages: { welcome: "TEASER", index: "<body>APP", free: "FREE", "free-planets": "FREE", "free-deepsky": "FREE", admin: "ADMIN", detections: "DET", deepsky: "DEEP", planets: "PLANETS", report: "REPORT" }, now: () => clock.t, log: { info() {}, error: (...a) => errors.push(a) } });
  return { app, members, cfg, clock, log, activity, views, mails, errors, broken };
}
async function call(handler, path, { method = "GET", headers = {}, body } = {}) {      // real HTTP, same res helpers as Cloud Functions
  const srv = http.createServer(async (req, res) => {
    let raw = ""; for await (const c of req) raw += c;
    req.path = req.url.split("?")[0]; try { req.body = JSON.parse(raw); } catch { req.body = {}; }
    res.status = (c) => { res.statusCode = c; return res; }; res.set = (k, v) => { res.setHeader(k, v); return res; }; res.send = (b) => { res.end(b); return res; };
    await handler(req, res);
  });
  await new Promise((r) => srv.listen(0, r));
  const r = await fetch(`http://127.0.0.1:${srv.address().port}${path}`, { method, headers, body });
  const text = await r.text(); srv.close();
  return { code: r.status, text, headers: r.headers };
}
const as = (u) => ({ headers: { cookie: `x=1; __session=${u}` } });
const login = (idToken, origin = SITE) => ({ method: "POST", headers: { origin, "content-type": "application/json" }, body: JSON.stringify({ idToken }) });

test("signed out or forged cookie: teaser page, every data file refused", async () => {
  const w = world();
  for (const p of ["/", "/detections", "/deepsky.html", "/planets", "/report?id=report_gh_1", "/report.html"]) assert.equal((await call(w.app, p)).text, "TEASER");
  for (const p of Object.keys(FILES)) { assert.equal((await call(w.app, `/data/${p}`)).code, 401, p); assert.equal((await call(w.app, `/data/${p}`, as("forged"))).code, 401, p); }
});
test("sign in, use everything, sign out", async () => {
  const w = world({ cfg: { holdLeads: false } });
  const r = await call(w.app, "/api/login", login("n|google.com"));
  assert.equal(r.code, 200); assert.match(r.headers.get("set-cookie"), /^__session=n;.*HttpOnly; Secure; SameSite=Lax/);
  assert.equal(w.members.n.googleSub, "sub1");
  assert.equal((await call(w.app, "/", as("n"))).text, '<body data-level="full">APP'); assert.equal((await call(w.app, "/deepsky", as("n"))).text, "DEEP"); assert.equal((await call(w.app, "/report?id=report_gh_1", as("n"))).text, "REPORT");
  for (const p of Object.keys(FILES)) { const d = await call(w.app, `/data/${p}`, as("n")); assert.equal(d.code, 200, p); assert.equal(d.text, JSON.stringify(FILES[p])); assert.match(d.headers.get("cache-control"), /private/); }
  assert.equal(JSON.parse((await call(w.app, "/api/me", as("n"))).text).signedIn, true);
  assert.match((await call(w.app, "/api/logout", login(""))).headers.get("set-cookie"), /Max-Age=0/);
});
test("login refuses other providers, stale sign-ins and other sites", async () => {
  const w = world();
  assert.equal((await call(w.app, "/api/login", login("n|password"))).code, 403);
  assert.equal((await call(w.app, "/api/login", login("n|google.com|900"))).code, 401);
  assert.equal((await call(w.app, "/api/login", login("n|google.com", "https://evil.example"))).code, 403);
  assert.deepEqual(w.members, {});
});
test("path tricks, missing files, monitor key", async () => {
  const w = world({ cfg: { holdLeads: false } }); w.members.p = {};
  for (const p of ["%2e%2e%2fsecret", "a%2f..%2f..%2fb", "a%00b", "%zz", "a//b"]) assert.equal((await call(w.app, `/data/${p}`, as("p"))).code, 400, p);
  assert.equal((await call(w.app, "/data/none.json", as("p"))).code, 404);
  const mon = (k) => ({ headers: { authorization: `Bearer ${k}` } });
  assert.equal((await call(w.app, "/data/detections.json", mon(KEY))).code, 200);
  assert.equal((await call(w.app, "/data/detections.json", mon("z".repeat(40)))).code, 401);
});
test("the stream's summaries are open to all, its neighbours are not", async () => {
  const w = world();
  for (const p of OPEN) { const r = await call(w.app, `/data/${p}`); assert.equal(r.code, 200, p); assert.equal(r.headers.get("access-control-allow-origin"), "*"); }
  for (const p of ["public/other.json", "public/img-used.json", "public/img/x.webp", "public/img/0123456789abcdef.webp.json", "x/public/stream.json", "strips/a.png", "public/planets.json/x", "planets/registry.json", "public%2f..%2fstatus.json"]) assert.notEqual((await call(w.app, `/data/${p}`)).code, 200, p);
  w.members.p = {}; assert.equal((await call(w.app, "/planets", as("p"))).text, "PLANETS");
  assert.equal((await call(w.app, "/data/status.json", as("p"))).headers.get("access-control-allow-origin"), null);
});
test("public summaries hide open-lead pictures and details, and keep filed reports", async () => {
  const w = world();
  const stream = JSON.parse((await call(w.app, "/data/public/stream.json")).text);
  assert.deepEqual(stream.comets.leads, []); assert.deepEqual(stream.deepsky.leads, []);
  assert.equal(stream.comets.frames[0].img, "0123456789abcdef.webp");
  assert.equal(stream.reports[0].lapse.t[0], 1); assert.equal(stream.next.steps[1].title, "Possible comet of Jan 1");
  const you = stream.next.steps[0];
  assert.equal(you.title, "Open comet lead"); assert.ok(!/C2|score|frames|Sun|stacked/.test(JSON.stringify(you)));
  assert.ok(!JSON.stringify(stream).includes("ffffffffffffffff"));
  assert.equal((await call(w.app, `/data/${PIC}`)).code, 200);
  assert.equal((await call(w.app, `/data/${LEADPIC}`)).code, 404);
  const planets = JSON.parse((await call(w.app, "/data/public/planets.json")).text);
  assert.deepEqual(planets.leads, []); assert.equal(planets.totals.lead, 1);
});

// ---- levels and held leads ---------------------------------------------------
const ago = (h) => new Date(NOW - h * 36e5).toISOString();
const det = (id, o) => ({ id, class: "candidate", look: false, last: ago(3), score: 50, instrument: "C3", ...o });
const DATA = {
  "status.json": { generated_at: ago(0), secret_note: "SECRET", instruments: { C3: { ok: true, frames: 5, strong: 1, source_errors: ["SECRET"] } } },
  "index.json": { instruments: { C3: { latest: "reports/C3/r1.json", runs: [{ path: "reports/C3/r1.json", strong: 1, odd: "SECRET" }] } }, sweeps: [{ id: "SECRET" }] },
  "detections.json": { detections: [det("SECRET-live", { look: true, score: 93 }), det("SECRET-early", { early: 3 }), det("old-early", { early: 3, last: ago(30) }), det("ruled-out"),
    det("filed", { class: "reported", same_as: { id: "SECRET-live" } })] },
  "latest_C3.json": { frames: [{ url: "frames/C3/a.webp" }], stacked_search: { watch: ["SECRET"] }, known: [{ x: 1 }],
    candidates: [{ id: "SECRET-live", class: "candidate" }, { id: "SECRET-weak", class: "candidate" }, { id: "ruled-out", class: "candidate" }, { id: "filed", class: "reported" }] },
  "reviews.json": { reviews: { "SECRET-live": {}, filed: {} } }, "next_steps.json": { steps: ["SECRET"] }, "sweeps/s/summary.json": { a: "SECRET" },
  "deepsky/registry.json": { candidates: [{ id: "SECRET-sky", class: "UNCATALOGED_CANDIDATE", score: 9 }, { id: "ceres", class: "KNOWN_SOLAR_SYSTEM_BODY", score: 5 }] },
  "deepsky/held.json": { held: [{ id: "SECRET-held", class: "UNCATALOGED_CANDIDATE", score: 3, held: "x" }] }, "deepsky/tiles.json": { tiles: [{ id: "t1", candidates: "SECRET" }] }, "deepsky/status.json": { cursor: { tiles_done: 7 } },
  "planets/registry.json": { items: [{ id: "SECRET-lead", class: "lead", star: { tic: 1 }, found: ago(1) }, { id: "SECRET-wait", class: "held", star: { tic: 2 }, found: ago(1) }, { id: "wasp", class: "planet", star: { tic: 3 }, found: ago(1) }] },
  "planets/status.json": { totals: { stars: 100, planet: 2 } }, "planets/signals.json": ["SECRET"], "planets/proof/index.json": { a: "SECRET" },
  "strips/SECRET-live.png": 1, "strips/ruled-out.png": 1, "deepsky/strips/SECRET-sky.webp": 1, "deepsky/strips/ceres.webp": 1, "planets/curves/SECRET-lead.json": {}, "planets/curves/wasp.json": {}, "frames/C3/a.webp": 1 };
const setup = (cfg) => { const w = world({ files: DATA, cfg }); w.members.boss = { email: "Owner@x" }; w.members.old = { createdAt: NOW - 9e8 }; w.members.neu = { createdAt: NOW - 1e3 }; return w; };
const post = (u, body, origin = SITE) => ({ method: "POST", headers: { origin, cookie: `__session=${u}`, "content-type": "application/json" }, body: JSON.stringify(body) });

test("missing holdLeads keeps open leads private; only the owner sees them", async () => {
  const w = setup({});
  assert.equal((await call(w.app, "/data/strips/SECRET-live.png", as("neu"))).code, 403);
  assert.equal((await call(w.app, "/data/detections.json", as("neu"))).text.includes("SECRET"), false);
  assert.equal((await call(w.app, "/data/strips/SECRET-live.png", as("boss"))).code, 200);
  assert.equal((await call(w.app, "/data/detections.json", as("boss"))).text, JSON.stringify(DATA["detections.json"]));
});
test("holdLeads off: full members see what they saw before", async () => {
  const w = setup({ holdLeads: false });
  for (const p of Object.keys(DATA)) assert.equal((await call(w.app, `/data/${p}`, as("neu"))).text, JSON.stringify(DATA[p]), p);
});
test("held leads never reach a member, in any file, and reach the owner", async () => {
  const w = setup({ holdLeads: true });
  for (const p of Object.keys(DATA)) {
    const r = await call(w.app, `/data/${p}`, as("neu"));
    if (p === "status.json") continue;                                  // camera health, no detections
    if (p.includes("SECRET")) assert.equal(r.code, 403, p);
    if (p !== "index.json") assert.ok(!r.text.includes("SECRET"), p);
    assert.equal((await call(w.app, `/data/${p}`, as("boss"))).text, JSON.stringify(DATA[p]), p);
  }
  const ids = async (p, k) => JSON.parse((await call(w.app, `/data/${p}`, as("neu"))).text)[k].map((x) => x.id);
  assert.deepEqual(await ids("detections.json", "detections"), ["old-early", "ruled-out", "filed"]);
  assert.deepEqual(await ids("latest_C3.json", "candidates"), ["ruled-out", "filed"]);
  assert.deepEqual(await ids("planets/registry.json", "items"), ["wasp"]);
  for (const p of ["strips/ruled-out.png", "deepsky/strips/ceres.webp", "planets/curves/wasp.json", "frames/C3/a.webp"]) assert.equal((await call(w.app, `/data/${p}`, as("neu"))).code, 200, p);
});
test("the owner releases a lead", async () => {
  const w = setup({ holdLeads: true });
  assert.equal((await call(w.app, "/data/strips/SECRET-live.png", as("neu"))).code, 403);
  assert.equal((await call(w.app, "/api/admin/lead", post("boss", { id: "SECRET-live", release: true }))).code, 200);
  assert.equal((await call(w.app, "/data/strips/SECRET-live.png", as("neu"))).code, 200);
  assert.match(w.log[0].change, /Released lead/);
});
test("free accounts: pictures and counts, no ids, no coordinates; joining early gives nothing, given access does", async () => {
  const w = setup({ levels: true, levelsSince: NOW - 1e6, holdLeads: false });
  assert.equal((await call(w.app, "/", as("neu"))).text, '<body data-level="free">APP'); assert.equal((await call(w.app, "/planets", as("neu"))).text, "FREE");
  for (const p of Object.keys(DATA)) { const r = await call(w.app, `/data/${p}`, as("neu")); assert.ok(!/SECRET|ruled-out|filed|ceres|wasp/.test(r.text), p); }
  const run = JSON.parse((await call(w.app, "/data/latest_C3.json", as("neu"))).text);
  assert.equal(run.frames.length, 1); assert.deepEqual([run.candidates, run.known], [[], []]);
  const o = await call(w.app, "/api/overview", as("neu"));
  assert.ok(!o.text.includes("SECRET")); assert.deepEqual([JSON.parse(o.text).comets.open, JSON.parse(o.text).comets.best], [1, 93]);
  assert.equal((await call(w.app, "/api/overview")).code, 401);
  assert.equal((await call(w.app, "/planets", as("old"))).text, "FREE");
  await call(w.app, "/api/admin/member", post("boss", { uid: "neu", field: "comp", value: true }));
  assert.equal((await call(w.app, "/planets", as("neu"))).text, "PLANETS");
});
test("every page says which level it was sent to, and free members get their own pages", async () => {
  const names = ["welcome", "index", "detections", "deepsky", "planets", "report", "free", "free-planets", "free-deepsky", "admin"];
  const members = { neu: { email: "n@x" }, boss: { email: "owner@x" } };
  const app = createApp({ auth: { verifySessionCookie: async (c) => ({ uid: c, email: members[c].email, email_verified: true, firebase: { sign_in_provider: "google.com" } }) },
    store: { member: async (u) => members[u], config: async () => ({ levels: true }), countView: async () => {}, addActivity: async () => {} }, files: { read: async () => null }, sites: [SITE], admins: [sha("owner@x")], monitorKey: () => "", log: { error() {} },
    pages: Object.fromEntries(names.map((n) => [n, `<body class="x">${n}`])) });
  for (const [u, p, level, name] of [["neu", "/", "free", "index"], ["neu", "/detections", "free", "free"], ["neu", "/planets", "free", "free-planets"], ["neu", "/deepsky", "free", "free-deepsky"], ["neu", "/report", "free", "report"], ["neu", "/account", "free", "welcome"],
    ["boss", "/planets", "admin", "planets"], ["boss", "/admin", "admin", "admin"], [null, "/", "out", "welcome"], [null, "/planets", "out", "welcome"], [null, "/account", "out", "welcome"]])
    assert.equal((await call(app, p, u ? as(u) : undefined)).text, `<body data-level="${level}" class="x">${name}`, `${u} ${p}`);
});
test("admin is for the owner's verified account only, and refuses other sites and bad input", async () => {
  const w = setup({});
  w.members.fake = { email: "owner@x", verified: false };
  for (const u of ["neu", "fake", "nobody"]) {
    assert.notEqual((await call(w.app, "/admin", as(u))).text, "ADMIN"); assert.equal((await call(w.app, "/api/admin", as(u))).code, 404);
    assert.equal((await call(w.app, "/api/admin/setting", post(u, { field: "levels", value: true }))).code, 404);
  }
  assert.equal((await call(w.app, "/admin", as("boss"))).text, "ADMIN");
  const d = JSON.parse((await call(w.app, "/api/admin", as("boss"))).text);
  assert.equal(d.members.length, 4); assert.deepEqual(d.leads.map((l) => l.id).sort(), ["SECRET-early", "SECRET-held", "SECRET-lead", "SECRET-live", "SECRET-sky", "SECRET-wait"]);
  assert.equal((await call(w.app, "/api/admin/setting", post("boss", { field: "levels", value: true }, "https://evil.example"))).code, 403);
  for (const [p, b] of [["member", { uid: "neu", field: "email", value: true }], ["member", { uid: "a/b", field: "comp", value: true }], ["setting", { field: "levelsSince", value: true }], ["lead", { id: "../x", release: true }]])
    assert.equal((await call(w.app, `/api/admin/${p}`, post("boss", b))).code, 400, p);
  assert.deepEqual(w.cfg, {});
});
test("levels on: everyone who does not pay is free; blocking stops a member", async () => {
  const w = setup({});
  await call(w.app, "/api/admin/setting", post("boss", { field: "levels", value: true }));
  assert.deepEqual(w.cfg, { levels: true });
  for (const u of ["neu", "old"]) assert.equal((await call(w.app, "/planets", as(u))).text, "FREE");
  await call(w.app, "/api/admin/member", post("boss", { uid: "neu", field: "blocked", value: true }));
  assert.equal((await call(w.app, "/", as("neu"))).text, "TEASER"); assert.equal((await call(w.app, "/data/status.json", as("neu"))).code, 403);
});

// ---- activity, use, mail --------------------------------------------------------
test("a sign-up is logged and mailed once; later sign-ins are logged only", async () => {
  const w = world();
  for (let i = 0; i < 2; i++) assert.equal((await call(w.app, "/api/login", login("n|google.com"))).code, 200);
  await call(w.app, "/api/logout", { method: "POST", headers: { origin: SITE, cookie: "__session=n" } });
  assert.deepEqual(w.activity.map((a) => a.what), ["Signed up", "Signed in", "Signed out"]);
  assert.equal(w.mails.length, 1); assert.match(w.mails[0][0], /New sign-up/); assert.match(w.mails[0][1], /g@x/);
});
test("broken mail, log or counter never keeps a member out", async () => {
  const w = world(); w.broken.add("mail");
  assert.equal((await call(w.app, "/api/login", login("n|google.com"))).code, 200);
  assert.match(w.activity.at(-1).what, /^E-mail to you failed/);
  w.broken.add("activity"); w.broken.add("usage");
  assert.equal((await call(w.app, "/api/login", login("m|google.com"))).code, 200); assert.equal((await call(w.app, "/", as("n"))).text, '<body data-level="full">APP');
  assert.ok(w.errors.length >= 3);
});
test("usage: members are counted per page and day, the owner is not, and only the owner sees it", async () => {
  const w = setup({});
  for (const [p, u] of [["/", "neu"], ["/", "neu"], ["/planets", "old"], ["/", "boss"]]) await call(w.app, p, as(u));
  w.clock.t += 864e5; await call(w.app, "/", as("neu"));
  await call(w.app, "/admin", as("neu"));
  const d = JSON.parse((await call(w.app, "/api/admin", as("boss"))).text);
  assert.deepEqual([d.usage.today, d.usage.week, d.usage.weekViews, d.usage.pages], [1, 2, 4, { index: 3, planets: 1 }]);
  assert.deepEqual([d.usage.members.neu.views, d.usage.members.neu.days, d.usage.members.boss], [3, 2, undefined]);
  assert.equal(d.usage.days.length, 30); assert.deepEqual(d.usage.days.slice(0, 2).map((x) => [x.day, x.people, x.views]), [["2026-12-28", 1, 1], ["2026-12-27", 2, 3]]);
  assert.deepEqual(d.activity.map((a) => [a.kind, a.what]), [["security", "Tried to open the admin page"]]);
});
test("test mail: only the owner, and it says when mail is not set up or fails", async () => {
  const w = setup({}), go = (u) => call(w.app, "/api/admin/mailtest", post(u, {}));
  assert.equal((await go("neu")).code, 404); assert.equal((await go("boss")).code, 200); assert.equal(w.mails.length, 1);
  w.broken.add("mail"); assert.equal((await go("boss")).code, 502); w.broken.add("nomail"); assert.equal((await go("boss")).code, 409);
});
