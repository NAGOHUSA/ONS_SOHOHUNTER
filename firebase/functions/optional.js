/**
 * OPTIONAL Cloud Functions (Blaze plan only). The site and pipeline work without them.
 *
 *  frameProxy     CORS-enabled, cached pass-through for coronagraph frames, so the
 *                 browser can read pixels of ARCHIVAL frames (the live window is
 *                 already mirrored by the pipeline). Strict allow-list: it cannot be
 *                 used as an open proxy.
 *  dispatchSweep  Starts the "Archive sweep" GitHub workflow the moment a reviewer
 *                 queues a request, instead of waiting for the hourly poll.
 *
 * Cost guardrails: maxInstances caps concurrency (and therefore spend), responses are
 * cached for a year at the CDN/browser (frames are immutable), payloads are size-capped.
 */
const { onRequest } = require("firebase-functions/v2/https");
const { onDocumentCreated } = require("firebase-functions/v2/firestore");
const { defineSecret, defineString } = require("firebase-functions/params");
const logger = require("firebase-functions/logger");

const ALLOWED_ORIGINS = ["https://comets.ournightsky.us", "http://localhost:8765", "http://localhost:5000"];
// host -> path pattern. Only dated LASCO JPEGs and Helioviewer JP2 lookups by numeric id.
const ALLOWED = {
  "soho.nascom.nasa.gov": /^\/data\/REPROCESSING\/Completed\/\d{4}\/c[23]\/\d{8}\/\d{8}_\d{4}_c[23]_(512|1024)\.jpg$/,
  "api.helioviewer.org": /^\/v2\/getJP2Image\/$/,
};
const MAX_BYTES = 3 * 1024 * 1024;

exports.frameProxy = onRequest(
  { region: "us-central1", memory: "256MiB", timeoutSeconds: 30, maxInstances: 3, concurrency: 40, cors: ALLOWED_ORIGINS },
  async (req, res) => {
    if (req.method !== "GET") return res.status(405).send("GET only");
    let target;
    try { target = new URL(String(req.query.u || "")); } catch { return res.status(400).send("bad url"); }
    const rule = ALLOWED[target.hostname];
    const idOk = target.hostname !== "api.helioviewer.org" || /^\?id=\d{1,12}$/.test(target.search);
    if (target.protocol !== "https:" || !rule || !rule.test(target.pathname) || !idOk ||
        (target.hostname === "soho.nascom.nasa.gov" && target.search)) {
      return res.status(403).send("not an allowed frame url");
    }
    try {
      const ctl = new AbortController();
      const timer = setTimeout(() => ctl.abort(), 20000);
      const up = await fetch(target, { signal: ctl.signal, headers: { "User-Agent": "ONS_SOHOHUNTER-proxy/2.0 (+https://comets.ournightsky.us)" } });
      clearTimeout(timer);
      if (!up.ok) return res.status(up.status === 404 ? 404 : 502).send(`upstream ${up.status}`);
      const len = Number(up.headers.get("content-length") || 0);
      if (len > MAX_BYTES) return res.status(413).send("too large");
      const buf = Buffer.from(await up.arrayBuffer());
      if (buf.length > MAX_BYTES) return res.status(413).send("too large");
      res.set("Content-Type", up.headers.get("content-type") || "image/jpeg");
      res.set("Cache-Control", "public, max-age=31536000, s-maxage=31536000, immutable");
      return res.status(200).send(buf);
    } catch (e) {
      logger.warn("frameProxy failed", { url: target.href, error: String(e) });
      return res.status(504).send("upstream timeout");
    }
  });

const GITHUB_PAT = defineSecret("GITHUB_PAT");            // fine-grained token: Actions read+write on this one repo
const GITHUB_REPO = defineString("GITHUB_REPO", { default: "NAGOHUSA/ONS_SOHOHUNTER" });

exports.dispatchSweep = onDocumentCreated(
  { document: "sweepRequests/{id}", region: "us-central1", maxInstances: 1, secrets: [GITHUB_PAT], retry: false },
  async (event) => {
    const d = event.data && event.data.data();
    if (!d || d.status !== "queued") return;
    const start = Date.parse(d.start), end = Date.parse(d.end);
    if (!["C2", "C3", "CCOR1", "CCOR2"].includes(d.instrument) || !(end > start) || end - start > 7 * 864e5) {
      await event.data.ref.update({ status: "failed", result: { error: "invalid window (max 7 days)" } });
      return;
    }
    // Ask the workflow to drain the queue now. The request stays "queued": the workflow's
    // own transactional claim flips it to "running", so if this dispatch fails the hourly
    // poll still picks it up and nothing is lost or run twice.
    const r = await fetch(`https://api.github.com/repos/${GITHUB_REPO.value()}/actions/workflows/sweep.yml/dispatches`, {
      method: "POST",
      headers: { Authorization: `Bearer ${GITHUB_PAT.value()}`, Accept: "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28" },
      body: JSON.stringify({ ref: "main", inputs: { queue: "true" } }),
    });
    if (r.status !== 204) logger.error("workflow dispatch failed", { status: r.status, body: (await r.text()).slice(0, 300) });
  });
