// Wires lib/app.js to Firebase. Exported from index.js.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const { onRequest } = require("firebase-functions/v2/https");
const { defineSecret, defineString } = require("firebase-functions/params");
const logger = require("firebase-functions/logger");
const { initializeApp, getApps, applicationDefault } = require("firebase-admin/app");
const Stripe = require("stripe");
const nodemailer = require("nodemailer");
const { getAuth } = require("firebase-admin/auth");
const { getFirestore, FieldValue, Timestamp } = require("firebase-admin/firestore");
const { getStorage } = require("firebase-admin/storage");
const { createApp } = require("./lib/app");

if (!getApps().length) initializeApp();

const MONITOR_KEY = defineSecret("MONITOR_KEY");            // long random string for your own scheduled checks
const DATA_BUCKET = defineString("DATA_BUCKET");            // private bucket the pipeline writes to
// The site's own addresses. Sign-in and sign-out are refused from anywhere else.
const SITES = ["https://comets.ournightsky.us", "https://nagoh-comethunter.web.app"];

// The owner account that may open /admin (support@), as SHA-256 of the Google address in lower case. Greg's second account is an
// ordinary free member on purpose, so he can see what members see (2026-12-30).
//   printf %s name@example.com | sha256sum
const ADMINS = ["672e0e084ba5544d49c938cd211e7030c488c0ae71fb0d70f75453469df6e1d8"];

// Stripe's two secrets are read while running, not at deploy: the site works without them, and payments stay closed until
// scripts/setup_stripe.sh has stored them. Looked up again every 5 minutes, so a new key needs no deploy.
let stripe = { at: 0, value: null };
async function secret(name) {
  const project = process.env.GCLOUD_PROJECT || process.env.GOOGLE_CLOUD_PROJECT, { access_token } = await applicationDefault().getAccessToken();
  const r = await fetch(`https://secretmanager.googleapis.com/v1/projects/${project}/secrets/${name}/versions/latest:access`, { headers: { Authorization: `Bearer ${access_token}` } });
  if (r.status === 403 || r.status === 404) return null;        // not set up yet
  if (!r.ok) throw new Error(`secret ${name}: HTTP ${r.status}`);
  return Buffer.from((await r.json()).payload.data, "base64").toString("utf8").trim();
}
function connect() {
  if (Date.now() - stripe.at > 3e5) {
    const value = (async () => {
      const [key, webhookSecret] = await Promise.all([secret("STRIPE_SECRET_KEY"), secret("STRIPE_WEBHOOK_SECRET")]);
      return key ? { api: new Stripe(key, { maxNetworkRetries: 2, timeout: 15000 }), live: /^(?:sk|rk)_live_/.test(key), webhookSecret } : null;
    })();
    stripe = { at: Date.now(), value };
    value.catch(() => { stripe.at = 0; });
  }
  return stripe.value;
}

// Mail to the owner goes through his own Google account. scripts/setup_email.sh stores {user, pass} (an app password); until then no mail is sent.
let box = { at: 0, value: null };
function mailbox() {
  if (Date.now() - box.at > 3e5) {
    const value = secret("ALERT_MAIL").then((s) => (s ? JSON.parse(s) : null));
    box = { at: Date.now(), value };
    value.catch(() => { box.at = 0; });
  }
  return box.value;
}
const mail = {
  ready: async () => Boolean(await mailbox()),
  async send(subject, text) {
    const { user, pass } = await mailbox();
    const t = nodemailer.createTransport({ host: "smtp.gmail.com", port: 465, secure: true, auth: { user, pass }, connectionTimeout: 6000, greetingTimeout: 6000, socketTimeout: 8000 });
    await t.sendMail({ from: { name: "Sky Hunt", address: user }, to: user, subject: subject.replace(/\s+/g, " ").slice(0, 150), text });
  },
};

const db = () => getFirestore();
const ms = (t) => t?.toMillis?.() ?? null;
const record = (d) => ({ ...d.data(), uid: d.id, createdAt: ms(d.get("createdAt")), lastLoginAt: ms(d.get("lastLoginAt")) });

const store = {
  /** Returns true when this is a new member. */
  async touchMember(uid, profile) {
    const ref = db().doc(`members/${uid}`);
    return db().runTransaction(async (t) => {
      const isNew = !(await t.get(ref)).exists;
      t.set(ref, { ...profile, lastLoginAt: FieldValue.serverTimestamp(), ...(isNew && { createdAt: FieldValue.serverTimestamp() }) }, { merge: true });
      return isNew;
    });
  },
  async member(uid) { const d = await db().doc(`members/${uid}`).get(); return d.exists ? record(d) : null; },
  async memberByCustomer(id) { const q = await db().collection("members").where("billing.customer", "==", id).limit(1).get(); return q.empty ? null : record(q.docs[0]); },
  async members() { return (await db().collection("members").orderBy("createdAt", "desc").limit(1000).get()).docs.map(record); },
  setMember: (uid, change) => db().doc(`members/${uid}`).update(change),
  /** Swaps the billing record and returns the one before it. */
  setBilling: (uid, billing) => db().runTransaction(async (t) => { const ref = db().doc(`members/${uid}`), before = (await t.get(ref)).get("billing") || null; t.update(ref, { billing }); return before; }),
  addActivity: ({ expireAt, ...e }) => db().collection("activity").add({ ...e, at: FieldValue.serverTimestamp(), expireAt: Timestamp.fromMillis(expireAt) }),
  async activity() { return (await db().collection("activity").orderBy("at", "desc").limit(500).get()).docs.map((d) => ({ kind: d.get("kind"), who: d.get("who"), what: d.get("what"), at: ms(d.get("at")) })); },
  countView: (uid, day, page, expireAt) => db().doc(`usage/${day}_${uid}`).set({ day, uid, views: { [page]: FieldValue.increment(1) }, at: FieldValue.serverTimestamp(), expireAt: Timestamp.fromMillis(expireAt) }, { merge: true }),
  async usage(since) { return (await db().collection("usage").where("day", ">=", since).orderBy("day", "desc").limit(5000).get()).docs.map((d) => ({ day: d.get("day"), uid: d.get("uid"), views: d.get("views"), at: ms(d.get("at")) })); },
  async config() { return (await db().doc("site/config").get()).data() || {}; },
  setConfig: (change) => db().doc("site/config").set(change, { merge: true }),
  release: (id, on) => db().doc("site/config").set({ released: on ? FieldValue.arrayUnion(id) : FieldValue.arrayRemove(id) }, { merge: true }),
  addLog: (entry) => db().collection("admin_log").add({ ...entry, at: FieldValue.serverTimestamp() }),
  async log() { return (await db().collection("admin_log").orderBy("at", "desc").limit(200).get()).docs.map((d) => ({ by: d.get("by"), change: d.get("change"), at: ms(d.get("at")) })); },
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
      app = createApp({ auth: getAuth(), store, files, sites: SITES, admins: ADMINS, connect, mail, monitorKey: () => MONITOR_KEY.value(), log: logger,
        pages: { welcome: read("welcome"), index: read("index"), detections: read("detections"), deepsky: read("deepsky"), planets: read("planets"), report: read("report"), free: read("free"), admin: read("admin") } });
    }
    return app(req, res);
  });
