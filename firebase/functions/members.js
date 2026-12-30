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

// Owner accounts that may open /admin: SHA-256 of the Google address in lower case (this repository is public).
//   printf %s name@example.com | sha256sum
const ADMINS = ["0b1ef142b6957abdc401cc3456a8a57403ef4a310e3692db1e2088a44f726a6f", "672e0e084ba5544d49c938cd211e7030c488c0ae71fb0d70f75453469df6e1d8"];

const db = () => getFirestore();
const ms = (t) => t?.toMillis?.() ?? null;
const record = (d) => ({ ...d.data(), uid: d.id, createdAt: ms(d.get("createdAt")), lastLoginAt: ms(d.get("lastLoginAt")) });

const store = {
  async touchMember(uid, profile) {
    const ref = db().doc(`members/${uid}`);
    await db().runTransaction(async (t) => {
      const isNew = !(await t.get(ref)).exists;
      t.set(ref, { ...profile, lastLoginAt: FieldValue.serverTimestamp(), ...(isNew && { createdAt: FieldValue.serverTimestamp() }) }, { merge: true });
    });
  },
  async member(uid) { const d = await db().doc(`members/${uid}`).get(); return d.exists ? record(d) : null; },
  async members() { return (await db().collection("members").orderBy("createdAt", "desc").limit(1000).get()).docs.map(record); },
  setMember: (uid, change) => db().doc(`members/${uid}`).update(change),
  async config() { return (await db().doc("site/config").get()).data() || {}; },
  setConfig: (change) => db().doc("site/config").set(change, { merge: true }),
  release: (id, on) => db().doc("site/config").set({ released: on ? FieldValue.arrayUnion(id) : FieldValue.arrayRemove(id) }, { merge: true }),
  addLog: (entry) => db().collection("admin_log").add({ ...entry, at: FieldValue.serverTimestamp() }),
  async log() { return (await db().collection("admin_log").orderBy("at", "desc").limit(50).get()).docs.map((d) => ({ by: d.get("by"), change: d.get("change"), at: ms(d.get("at")) })); },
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
      app = createApp({ auth: getAuth(), store, files, sites: SITES, admins: ADMINS, monitorKey: () => MONITOR_KEY.value(), log: logger,
        pages: { welcome: read("welcome"), index: read("index"), detections: read("detections"), deepsky: read("deepsky"), planets: read("planets"), free: read("free"), admin: read("admin") } });
    }
    return app(req, res);
  });
