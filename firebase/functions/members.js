// Wires lib/app.js to Firebase. Exported from index.js.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const { onRequest } = require("firebase-functions/v2/https");
const { defineSecret, defineString } = require("firebase-functions/params");
const logger = require("firebase-functions/logger");
const { initializeApp, getApps } = require("firebase-admin/app");
const { getAuth } = require("firebase-admin/auth");
const { getFirestore, FieldValue } = require("firebase-admin/firestore");
const { getStorage } = require("firebase-admin/storage");
const { createApp } = require("./lib/app");

if (!getApps().length) initializeApp();

const MONITOR_KEY = defineSecret("MONITOR_KEY");            // long random string for your own scheduled checks
const DATA_BUCKET = defineString("DATA_BUCKET");            // private bucket the pipeline writes to
// The site's own addresses. Sign-in and sign-out are refused from anywhere else.
const SITES = ["https://comets.ournightsky.us", "https://nagoh-comethunter.web.app"];

const db = () => getFirestore();

const store = {
  async touchMember(uid, profile) {
    const ref = db().doc(`members/${uid}`);
    await db().runTransaction(async (t) => {
      const isNew = !(await t.get(ref)).exists;
      t.set(ref, { ...profile, lastLoginAt: FieldValue.serverTimestamp(), ...(isNew && { createdAt: FieldValue.serverTimestamp() }) }, { merge: true });
    });
  },
};
const files = {
  async read(p) {
    try { return (await getStorage().bucket(DATA_BUCKET.value()).file(`data/${p}`).download())[0]; }
    catch (e) { if (e.code === 404) return null; throw e; }
  },
};

let app;
exports.members = onRequest(
  { region: "us-central1", serviceAccount: "comethunter-web@nagoh-comethunter.iam.gserviceaccount.com", memory: "512MiB", timeoutSeconds: 30, maxInstances: 5, concurrency: 40, secrets: [MONITOR_KEY] },
  (req, res) => {
    if (!app) {
      const read = (n) => fs.readFileSync(path.join(__dirname, "pages", `${n}.html`), "utf8");
      app = createApp({ auth: getAuth(), store, files, sites: SITES, monitorKey: () => MONITOR_KEY.value(), log: logger,
        pages: { welcome: read("welcome"), index: read("index"), detections: read("detections"), deepsky: read("deepsky"), planets: read("planets") } });
    }
    return app(req, res);
  });
