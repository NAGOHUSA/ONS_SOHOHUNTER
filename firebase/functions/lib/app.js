// HTTP layer: session, pages, gated data. Dependencies are passed in so tests can fake them.
"use strict";
const zlib = require("node:zlib");
const crypto = require("node:crypto");
const A = require("./access");
const B = require("./billing");

// The only data anyone may read: two summaries written for the live stream, and the pictures they name.
const OPEN = /^public\/(?:(?:planets|stream)\.json|img\/[0-9a-f]{16}\.webp)$/;
const FREE_NOTE = '<p class="free-note">You have a free account: watch the pictures here. <a href="/detections">See today\'s activity and filed reports</a></p>';
const SESSION_DAYS = 14;                 // Firebase's maximum for a session cookie
const TYPES = { json: "application/json", png: "image/png", webp: "image/webp", jpg: "image/jpeg", jpeg: "image/jpeg" };

const KEEP_MS = 60e3;                   // settings, member records and the lead lists are re-read once a minute
const PAGES = { "/": "index", "/index.html": "index", "/detections": "detections", "/detections.html": "detections",
  "/deepsky": "deepsky", "/deepsky.html": "deepsky", "/planets": "planets", "/planets.html": "planets", "/report": "report", "/report.html": "report", "/admin": "admin" };

/** deps: connect() (Stripe, see lib/billing.js), auth (firebase-admin Auth), store, files, pages, sites, admins (SHA-256 of e-mails), monitorKey(), now(), log */
function createApp(deps) {
  const { auth, store, files, pages, sites, admins, monitorKey, log } = deps;
  const now = deps.now || Date.now;

  // The only cookie Firebase Hosting forwards to a function is the one named __session.
  const cookie = (req) => (/(?:^|;\s*)__session=([^;]+)/.exec(req.headers.cookie || "") || [])[1];
  const sessionCookie = (v, maxAge) => `__session=${v}; Max-Age=${maxAge}; Path=/; HttpOnly; Secure; SameSite=Lax`;

  // ---- middleware: is there a signed-in member? -------------------------
  async function currentUser(req) {
    const c = cookie(req);
    if (!c) return null;
    try { return await auth.verifySessionCookie(c); } catch { return null; }
  }
  // ---- short-lived memory, so a page with 40 pictures costs one database read, not 40 ----
  const kept = new Map();
  function keep(key, load) {
    const hit = kept.get(key);
    if (hit && now() - hit.at < KEEP_MS) return hit.value;
    if (kept.size > 2000) kept.clear();
    const value = Promise.resolve().then(load);
    kept.set(key, { at: now(), value });
    value.catch(() => kept.delete(key));          // a failure is never remembered
    return value;
  }
  const config = () => keep("config", async () => ({ levels: false, holdLeads: false, levelsSince: null, released: [], ...(await store.config()) }));
  const readJson = async (p) => { const b = await files.read(p); return b ? JSON.parse(b) : null; };
  const lists = () => keep("lists", async () => {
    const [detections, registry, held, planets] = await Promise.all(["detections.json", "deepsky/registry.json", "deepsky/held.json", "planets/registry.json"].map(readJson));
    return { detections, registry, held, planets };
  });

  const connect = deps.connect || (async () => null);
  const billing = B.createBilling({ connect, store, now, onChange: (uid) => kept.delete(`m:${uid}`) });
  const memberOf = (uid) => keep(`m:${uid}`, () => store.member(uid));

  /** {user, level, cfg}. level: null (signed out), blocked, free, full, admin. */
  async function access(req) {
    const user = await currentUser(req);
    if (!user) return { user: null, level: null };
    const cfg = await config();
    if (A.isAdmin(user, admins)) return { user, cfg, level: "admin" };
    return { user, cfg, level: A.levelFor(await memberOf(user.uid), cfg, now()) };
  }
  function isMonitor(req) {
    const want = Buffer.from(`Bearer ${monitorKey() || ""}`), got = Buffer.from(req.headers.authorization || "");
    return want.length > 30 && want.length === got.length && crypto.timingSafeEqual(want, got);
  }

  const json = (res, code, body) => res.status(code).set("Content-Type", "application/json").send(JSON.stringify(body));
  const sameOrigin = (req) => sites.includes(req.headers.origin);

  // ---- pages: "/", "/detections", "/deepsky", "/planets", "/report" show the app to members, the teaser to everyone else
  async function page(req, res, path) {
    res.set("Cache-Control", "private, no-store").set("Content-Type", "text/html; charset=utf-8");
    if (path === "/account") return res.status(200).send(pages.welcome);
    const name = PAGES[path];
    if (!name) return res.status(404).send("Not found");
    const { level } = await access(req);
    if (!level || level === "blocked") return res.status(200).send(pages.welcome);
    if (name === "admin") return level === "admin" ? res.status(200).send(pages.admin) : res.status(404).send("Not found");
    if (level === "free") return res.status(200).send(name === "index" ? pages.index.replace("<body>", `<body data-level="free">${FREE_NOTE}`) : pages.free);
    return res.status(200).send(level === "admin" ? pages[name].replace("</nav>", '<a href="/admin">Admin</a></nav>') : pages[name]);
  }

  // ---- data: every request is checked here --------------------------------
  async function data(req, res, raw) {
    res.set("Cache-Control", "private, no-store");
    const path = A.cleanPath(raw);
    if (!path) return json(res, 400, { error: "bad_path" });
    const open = OPEN.test(path);
    let rule = true;
    if (!open && !isMonitor(req)) {
      const { level, cfg } = await access(req);
      if (!level) return json(res, 401, { error: "sign_in" });
      if (level === "blocked") return json(res, 403, { error: "blocked" });
      if (path.startsWith("private/") && level !== "admin") return json(res, 403, { error: "held" });
      if (level === "free") rule = A.freeRule(path);
      else if (level === "full" && cfg.holdLeads) rule = A.fullRule(path, A.visibleIds(await lists(), cfg.released, now()));
      if (!rule) return json(res, 403, { error: level === "free" ? "supporters_only" : "held" });
    }
    let body = await files.read(path);
    if (!body) return json(res, 404, { error: "not_found" });
    if (typeof rule === "function") body = Buffer.from(JSON.stringify(rule(JSON.parse(body))));
    const ext = path.split(".").pop();
    res.set("Content-Type", TYPES[ext] || "application/octet-stream").set("X-Content-Type-Options", "nosniff");
    if (ext !== "json") res.set("Cache-Control", "private, max-age=86400");
    if (open) res.set("Cache-Control", ext === "json" ? "public, max-age=600" : "public, max-age=86400").set("Access-Control-Allow-Origin", "*");
    if (ext === "json" && /\bgzip\b/.test(req.headers["accept-encoding"] || "")) { body = zlib.gzipSync(body); res.set("Content-Encoding", "gzip"); }
    return res.status(200).send(body);
  }

  // ---- session ------------------------------------------------------------
  async function login(req, res) {
    let t;
    try { t = await auth.verifyIdToken(String(req.body?.idToken || "")); } catch { return json(res, 401, { error: "bad_token" }); }
    if (t.firebase?.sign_in_provider !== "google.com") return json(res, 403, { error: "google_only" });
    if (now() / 1000 - t.auth_time > 300) return json(res, 401, { error: "sign_in_again" });
    await store.touchMember(t.uid, { googleSub: t.firebase.identities?.["google.com"]?.[0] || null, email: t.email || null, displayName: t.name || null });
    const ms = SESSION_DAYS * 864e5;
    res.set("Set-Cookie", sessionCookie(await auth.createSessionCookie(req.body.idToken, { expiresIn: ms }), ms / 1000));
    return json(res, 200, { ok: true });
  }

  async function me(req, res) {
    const [{ user, level }, cfg, stripe] = [await access(req), await config(), await connect().catch(() => null)];
    const site = { levels: cfg.levels, open: Boolean(cfg.levels && stripe?.live) };
    if (!user) return json(res, 200, { signedIn: false, ...site });
    const b = (await memberOf(user.uid))?.billing, mine = b?.status && stripe && b.live === stripe.live;
    return json(res, 200, { signedIn: true, email: user.email || null, name: user.name || null, level, ...site, canBuy: mayBuy(level, cfg, stripe),
      billing: mine ? { paid: b.paid, status: b.status, plan: b.plan, until: b.until, ending: b.ending, test: !b.live } : null });
  }

  // ---- paying. In Stripe's test mode only the owner can, and it opens nothing. ----
  const mayBuy = (level, cfg, stripe) => Boolean(stripe && (level === "admin" || (level === "free" && cfg.levels && stripe.live)));
  async function pay(req, res, path) {
    const { user, level, cfg } = await access(req);
    if (!user || level === "blocked") return json(res, 401, { error: "sign_in" });
    let r;
    if (path === "/api/billing/checkout") r = mayBuy(level, cfg, await connect()) ? await billing.checkout(user, req.body?.plan, req.headers.origin) : { code: 409, error: level === "full" ? "already_full" : "not_open" };
    else if (path === "/api/billing/portal") r = await billing.portal(user, req.headers.origin);
    else if (path === "/api/billing/refresh") r = await billing.refresh(user);
    else r = { code: 404, error: "not_found" };
    const { code, ...body } = r;
    return json(res, code, body);
  }

  async function overview(req, res) {
    const { level } = await access(req);
    if (!level || level === "blocked") return json(res, 401, { error: "sign_in" });
    const [L, status, planetStatus, skyStatus] = await Promise.all([lists(), ...["status.json", "planets/status.json", "deepsky/status.json"].map(readJson)]);
    return json(res, 200, A.overview({ ...L, status, planetStatus, skyStatus }, now()));
  }

  // ---- admin: every call checks the owner's account again --------------------
  async function admin(req, res, path) {
    const { user, level, cfg } = await access(req);
    if (level !== "admin") return json(res, 404, { error: "not_found" });
    const b = req.body || {};
    if (path === "/api/admin" && req.method === "GET") {
      const [members, L, log, stripe] = await Promise.all([store.members(), lists(), store.log(), connect().catch(() => null)]);
      const live = Boolean(stripe?.live);
      return json(res, 200, { config: cfg, log, stripe: { mode: stripe ? (live ? "live" : "test") : null, webhook: Boolean(stripe?.webhookSecret), ...B.income(members, live, now()) }, leads: A.openLeads(L, now()).map((l) => ({ ...l, released: cfg.released.includes(l.id) })),
        members: members.map((m) => ({ uid: m.uid, name: m.displayName || null, email: m.email || null, createdAt: m.createdAt || null, lastLoginAt: m.lastLoginAt || null,
          comp: Boolean(m.comp), blocked: Boolean(m.blocked), founder: A.isFounder(m, cfg), owner: A.isAdmin({ email: m.email, email_verified: true, firebase: { sign_in_provider: "google.com" } }, admins),
          billing: m.billing?.status && m.billing.live === live ? { customer: m.billing.customer, paying: m.billing.paid, status: m.billing.status, plan: m.billing.plan, until: m.billing.until, ending: m.billing.ending, live } : null,
          level: A.levelFor(m, cfg, now()) })) });
    }
    if (req.method !== "POST") return json(res, 405, { error: "method" });
    let change;
    if (path === "/api/admin/member") {
      if (typeof b.uid !== "string" || !/^[A-Za-z0-9]{1,128}$/.test(b.uid) || !["comp", "blocked"].includes(b.field) || typeof b.value !== "boolean") return json(res, 400, { error: "bad_request" });
      const m = await store.member(b.uid);
      if (!m) return json(res, 404, { error: "no_such_member" });
      await store.setMember(b.uid, { [b.field]: b.value });
      kept.delete(`m:${b.uid}`);
      change = `${b.field === "comp" ? (b.value ? "Gave full access to" : "Took back given access from") : b.value ? "Blocked" : "Unblocked"} ${m.email || b.uid}`;
    } else if (path === "/api/admin/setting") {
      if (!["levels", "holdLeads"].includes(b.field) || typeof b.value !== "boolean") return json(res, 400, { error: "bad_request" });
      // The date of the first switch-on is kept for good: everyone who joined before it keeps full access.
      await store.setConfig({ [b.field]: b.value, ...(b.field === "levels" && b.value && !cfg.levelsSince && { levelsSince: now() }) });
      kept.delete("config");
      change = `${b.field === "levels" ? "Free and supporter levels" : "Keep open leads private"}: ${b.value ? "on" : "off"}`;
    } else if (path === "/api/admin/lead") {
      if (typeof b.id !== "string" || !/^[A-Za-z0-9_.:+-]{1,160}$/.test(b.id) || typeof b.release !== "boolean") return json(res, 400, { error: "bad_request" });
      await store.release(b.id, b.release);
      kept.delete("config");
      change = `${b.release ? "Released" : "Held back"} lead ${b.id}`;
    } else return json(res, 404, { error: "not_found" });
    await store.addLog({ by: user.email, change });
    return json(res, 200, { ok: true });
  }

  async function handle(req, res) {
    const path = req.path;
    try {
      if (path.startsWith("/data/")) return req.method === "GET" ? await data(req, res, path.slice(6)) : json(res, 405, {});
      if (path.startsWith("/api/")) {
        res.set("Cache-Control", "private, no-store");
        if (path === "/api/me" && req.method === "GET") return await me(req, res);
        if (path === "/api/overview" && req.method === "GET") return await overview(req, res);
        if (path === "/api/admin" && req.method === "GET") return await admin(req, res, path);
        if (req.method !== "POST") return json(res, 405, { error: "method" });
        if (path === "/api/stripe") {                  // from Stripe's servers: checked by signature, not by origin
          const { code, ...body } = await billing.webhook(req.rawBody, req.headers["stripe-signature"]);
          return json(res, code, body);
        }
        if (!sameOrigin(req)) return json(res, 403, { error: "origin" });
        if (path === "/api/login") return await login(req, res);
        if (path === "/api/logout") { res.set("Set-Cookie", sessionCookie("", 0)); return json(res, 200, { ok: true }); }
        if (path.startsWith("/api/billing/")) return await pay(req, res, path);
        if (path.startsWith("/api/admin")) return await admin(req, res, path);
        return json(res, 404, { error: "not_found" });
      }
      return await page(req, res, path);
    } catch (e) {
      log.error("request failed", { path, error: String(e && e.message) });
      return json(res, 500, { error: "server" });
    }
  }
  return handle;
}

module.exports = { createApp };
