const test = require("node:test"), assert = require("node:assert"), http = require("node:http");
const { createApp } = require("../lib/app");
const NOW = Date.parse("2026-12-27T22:30:00Z"), SITE = "https://comets.ournightsky.us", KEY = "k".repeat(40);
const FILES = { "status.json": {}, "detections.json": { detections: [1, 2] }, "deepsky/registry.json": {}, "strips/a.png": 1, "planets/registry.json": {} };
const PIC = "public/img/0123456789abcdef.webp", OPEN = ["public/planets.json", "public/stream.json", PIC];

function world() {
  const members = {};
  const app = createApp({
    auth: { verifySessionCookie: async (c) => { if (!members[c]) throw 1; return { uid: c, email: "g@x" }; },
      verifyIdToken: async (t) => { const [uid, prov, age] = t.split("|"); if (!uid) throw 1; return { uid, email: "g@x", auth_time: NOW / 1000 - Number(age || 0), firebase: { sign_in_provider: prov, identities: { "google.com": ["sub1"] } } }; },
      createSessionCookie: async (t) => t.split("|")[0] },
    store: { touchMember: async (u, p) => { members[u] = { ...members[u], ...p }; } },
    files: { read: async (p) => (OPEN.includes(p) || p === "public/img-used.json" ? Buffer.from("{}") : p in FILES ? Buffer.from(JSON.stringify(FILES[p])) : null) }, sites: [SITE], monitorKey: () => KEY,
    pages: { welcome: "TEASER", index: "APP", detections: "DET", deepsky: "DEEP", planets: "PLANETS" }, now: () => NOW, log: { info() {}, error() {} } });
  return { app, members };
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
  for (const p of ["/", "/detections", "/deepsky.html", "/planets"]) assert.equal((await call(w.app, p)).text, "TEASER");
  for (const p of Object.keys(FILES)) { assert.equal((await call(w.app, `/data/${p}`)).code, 401, p); assert.equal((await call(w.app, `/data/${p}`, as("forged"))).code, 401, p); }
});
test("sign in, use everything, sign out", async () => {
  const w = world();
  const r = await call(w.app, "/api/login", login("n|google.com"));
  assert.equal(r.code, 200); assert.match(r.headers.get("set-cookie"), /^__session=n;.*HttpOnly; Secure; SameSite=Lax/);
  assert.equal(w.members.n.googleSub, "sub1");
  assert.equal((await call(w.app, "/", as("n"))).text, "APP"); assert.equal((await call(w.app, "/deepsky", as("n"))).text, "DEEP");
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
  const w = world(); w.members.p = {};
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
