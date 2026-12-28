// HTTP layer: session, pages, gated data. Dependencies are passed in so tests can fake them.
"use strict";
const zlib = require("node:zlib");
const crypto = require("node:crypto");
const A = require("./access");

// The only data anyone may read: two summaries written for the live stream, and the pictures they name.
const OPEN = /^public\/(?:(?:planets|stream)\.json|img\/[0-9a-f]{16}\.webp)$/;
const SESSION_DAYS = 14;                 // Firebase's maximum for a session cookie
const TYPES = { json: "application/json", png: "image/png", webp: "image/webp", jpg: "image/jpeg", jpeg: "image/jpeg" };

/** deps: auth (firebase-admin Auth), store, files, pages, sites, monitorKey(), now(), log */
function createApp(deps) {
  const { auth, store, files, pages, sites, monitorKey, log } = deps;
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
  function isMonitor(req) {
    const want = Buffer.from(`Bearer ${monitorKey() || ""}`), got = Buffer.from(req.headers.authorization || "");
    return want.length > 30 && want.length === got.length && crypto.timingSafeEqual(want, got);
  }

  const json = (res, code, body) => res.status(code).set("Content-Type", "application/json").send(JSON.stringify(body));
  const sameOrigin = (req) => sites.includes(req.headers.origin);

  // ---- pages: "/", "/detections", "/deepsky", "/planets" show the app to members, the teaser to everyone else
  async function page(req, res, path) {
    res.set("Cache-Control", "private, no-store").set("Content-Type", "text/html; charset=utf-8");
    if (path === "/account") return res.status(200).send(pages.welcome);
    const name = { "/": "index", "/index.html": "index", "/detections": "detections", "/detections.html": "detections",
      "/deepsky": "deepsky", "/deepsky.html": "deepsky", "/planets": "planets", "/planets.html": "planets" }[path];
    if (!name) return res.status(404).send("Not found");
    return res.status(200).send((await currentUser(req)) ? pages[name] : pages.welcome);
  }

  // ---- data: every request is checked here --------------------------------
  async function data(req, res, raw) {
    res.set("Cache-Control", "private, no-store");
    const path = A.cleanPath(raw);
    if (!path) return json(res, 400, { error: "bad_path" });
    const open = OPEN.test(path);
    if (!open && !isMonitor(req) && !(await currentUser(req))) return json(res, 401, { error: "sign_in" });
    let body = await files.read(path);
    if (!body) return json(res, 404, { error: "not_found" });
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
    const user = await currentUser(req);
    if (!user) return json(res, 200, { signedIn: false });
    return json(res, 200, { signedIn: true, email: user.email || null, name: user.name || null });
  }

  async function handle(req, res) {
    const path = req.path;
    try {
      if (path.startsWith("/data/")) return req.method === "GET" ? await data(req, res, path.slice(6)) : json(res, 405, {});
      if (path.startsWith("/api/")) {
        res.set("Cache-Control", "private, no-store");
        if (path === "/api/me" && req.method === "GET") return await me(req, res);
        if (req.method !== "POST") return json(res, 405, { error: "method" });
        if (!sameOrigin(req)) return json(res, 403, { error: "origin" });
        if (path === "/api/login") return await login(req, res);
        if (path === "/api/logout") { res.set("Set-Cookie", sessionCookie("", 0)); return json(res, 200, { ok: true }); }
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
