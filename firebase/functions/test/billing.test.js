const test = require("node:test"), assert = require("node:assert"), http = require("node:http"), Stripe = require("stripe");
const { createApp } = require("../lib/app"), { billingState, isPaying, income } = require("../lib/billing");
const NOW = Date.parse("2026-12-30T15:00:00Z"), S = NOW / 1000, DAY = 86400, SITE = "https://comets.ournightsky.us", WH = "whsec_test";
const sha = (x) => require("node:crypto").createHash("sha256").update(x).digest("hex");
const sub = (o = {}) => ({ id: "sub_1", status: "active", created: S - 9, metadata: { app: "sky-hunt" }, cancel_at: null, items: { data: [{ current_period_start: S - 9, current_period_end: S + 30 * DAY, price: { unit_amount: 500, recurring: { interval: "month" } } }] }, ...o });

function world({ live = true, connected = true, cfg = { levels: true, levelsSince: NOW - 1e9 } } = {}) {
  const w = { members: { free: { createdAt: NOW }, early: { createdAt: NOW - 2e9 }, boss: { email: "owner@x" }, bad: { createdAt: NOW, blocked: true } }, subs: {}, calls: [], open: [], n: 0, activity: [], mails: [] };
  const rec = (name, r) => async (...a) => { w.calls.push([name, ...a]); return r(...a); };
  const api = { webhooks: Stripe.webhooks, customers: { create: rec("customer", () => ({ id: `cus_${++w.n}` })) }, subscriptions: { list: async ({ customer }) => ({ data: w.subs[customer] || [] }) },
    prices: { list: async ({ lookup_keys: [k] }) => ({ data: [{ id: `price_${k}`, unit_amount: 500 }] }) },
    checkout: { sessions: { list: async () => ({ data: w.open }), expire: rec("expire", () => ({})), create: rec("checkout", () => ({ url: "https://checkout.stripe.com/x" })) } },
    billingPortal: { configurations: { list: async () => ({ data: [{ id: "bpc_other", metadata: {} }, { id: "bpc_ours", metadata: { app: "sky-hunt" } }] }) }, sessions: { create: rec("portal", () => ({ url: "https://billing.stripe.com/x" })) } } };
  w.clock = NOW;
  w.app = createApp({ auth: { verifySessionCookie: async (c) => { if (!w.members[c]) throw 1; return { uid: c, email: w.members[c].email || `${c}@x`, email_verified: true, firebase: { sign_in_provider: "google.com" } }; } },
    store: { member: async (u) => (w.members[u] ? { ...w.members[u], uid: u } : null), members: async () => Object.entries(w.members).map(([uid, m]) => ({ ...m, uid })), setMember: async (u, c) => { Object.assign(w.members[u], c); },
      setBilling: async (u, b) => { const before = w.members[u].billing || null; w.members[u].billing = b; return before; }, addActivity: async (e) => { w.activity.push(e); }, activity: async () => w.activity, countView: async () => {}, usage: async () => [],
      memberByCustomer: async (id) => { const e = Object.entries(w.members).find(([, m]) => m.billing?.customer === id); return e ? { ...e[1], uid: e[0] } : null; }, config: async () => cfg, log: async () => [] },
    mail: { ready: async () => true, send: async (s) => { w.mails.push(s); } },
    files: { read: async () => null }, pages: { index: "<body>", planets: "PLANETS", free: "FREE", "free-planets": "FREE", "free-deepsky": "FREE", welcome: "TEASER", admin: "ADMIN" }, sites: [SITE], admins: [sha("owner@x")], monitorKey: () => "", now: () => w.clock, log: { error() {} },
    connect: async () => (connected ? { api, live, webhookSecret: WH } : null) });
  w.req = async (path, { user, body, headers = {}, raw } = {}) => {
    const srv = http.createServer(async (req, res) => { let b = ""; for await (const c of req) b += c; req.rawBody = Buffer.from(b); req.path = req.url.split("?")[0]; try { req.body = JSON.parse(b); } catch { req.body = {}; }
      res.status = (c) => { res.statusCode = c; return res; }; res.set = (k, v) => { res.setHeader(k, v); return res; }; res.send = (x) => { res.end(x); return res; }; await w.app(req, res); });
    await new Promise((r) => srv.listen(0, r));
    const post = body || raw !== undefined;
    const r = await fetch(`http://127.0.0.1:${srv.address().port}${path}`, { method: post ? "POST" : "GET", body: raw ?? (body && JSON.stringify(body)), headers: { origin: SITE, ...(user && { cookie: `__session=${user}` }), ...headers } });
    const text = await r.text(); srv.close(); let j; try { j = JSON.parse(text); } catch { /* a page */ } return { code: r.status, text, j };
  };
  w.event = (customer, o = {}) => { const raw = JSON.stringify({ id: "evt", object: "event", type: "customer.subscription.updated", livemode: live, data: { object: { customer } }, ...o });
    return w.req("/api/stripe", { raw, headers: { origin: "https://stripe.com", "stripe-signature": Stripe.webhooks.generateTestHeaderString({ payload: raw, secret: WH }) } }); };
  return w;
}
const names = (w) => w.calls.map((c) => c[0]);

test("pay, get access, renew, cancel, lose access", async () => {
  const w = world();
  assert.equal((await w.req("/planets", { user: "free" })).text, "FREE");
  const r = await w.req("/api/billing/checkout", { user: "free", body: { plan: "year" } });
  assert.equal(r.j.url, "https://checkout.stripe.com/x");
  const c = w.calls.find((x) => x[0] === "checkout")[1];
  assert.equal(c.line_items[0].price, "price_sky_hunt_supporter_year"); assert.equal(c.customer, "cus_1"); assert.equal(c.subscription_data.metadata.app, "sky-hunt");
  assert.ok(!("client_reference_id" in c) && !JSON.stringify(w.calls).includes("firebaseUid"), "another site on this Stripe account would take the payment for its own");
  assert.equal((await w.req("/planets", { user: "free" })).text, "FREE", "no access before paying");
  w.subs.cus_1 = [sub()]; assert.equal((await w.event("cus_1")).code, 200);
  assert.equal((await w.req("/planets", { user: "free" })).text, "PLANETS");
  assert.equal((await w.req("/api/billing/checkout", { user: "free", body: { plan: "month" } })).code, 409, "cannot pay twice");
  w.subs.cus_1 = [sub({ cancel_at: S + 30 * DAY })]; await w.event("cus_1");
  assert.equal((await w.req("/api/me", { user: "free" })).j.billing.ending, true); assert.equal((await w.req("/planets", { user: "free" })).text, "PLANETS");
  w.subs.cus_1 = [sub({ status: "canceled", ended_at: S })]; await w.event("cus_1");
  assert.equal((await w.req("/planets", { user: "free" })).text, "FREE");
  await w.event("cus_1");
  assert.deepEqual(w.activity.map((a) => a.what.replace(/\d{4}-.*/, "DATE")), ["Became a supporter, $5.00 a month", "Canceled, access until DATE", "Membership ended"]);
  assert.deepEqual(w.mails, ["New supporter: free"]);
});
test("an open payment page in another tab is closed before a new one opens", async () => {
  const w = world(); w.members.free.billing = { customer: "cus_9", live: true }; w.open = [{ id: "cs_old" }];
  await w.req("/api/billing/checkout", { user: "free", body: { plan: "month" } });
  assert.deepEqual(names(w), ["expire", "checkout"]);
});
test("messages: forged, for another project, wrong mode", async () => {
  const w = world(); w.members.free.billing = { customer: "cus_1", live: true }; w.subs.cus_1 = [sub()];
  assert.equal((await w.req("/api/stripe", { raw: "{}", headers: { "stripe-signature": "t=1,v1=bad" } })).code, 400); assert.equal((await w.req("/api/stripe", { raw: "{}" })).code, 400);
  assert.equal((await w.event("cus_danielle")).code, 200); assert.equal((await w.event("cus_1", { livemode: false })).code, 200);
  assert.equal(w.members.free.billing.paid, undefined);
});
test("who can buy: free members in live mode; only the owner in test mode; nobody before Stripe is connected or while levels are off", async () => {
  const buy = (w, user, plan = "month", o) => w.req("/api/billing/checkout", { user, body: { plan }, ...o });
  for (const [o, u, code] of [[{}, "free", 200], [{}, "early", 200], [{}, "bad", 401], [{}, undefined, 401], [{ live: false }, "free", 409], [{ live: false }, "boss", 200], [{ connected: false }, "free", 409], [{ cfg: { levels: false } }, "free", 409]]) assert.equal((await buy(world(o), u)).code, code, `${u} ${JSON.stringify(o)}`);
  assert.equal((await buy(world(), "free", "toString")).code, 400);
  assert.equal((await buy(world(), "free", "month", { headers: { origin: "https://evil.example" } })).code, 403);
});
test("test payments never open anything, and a test customer is not reused live", async () => {
  assert.equal(isPaying(billingState([sub()], false, NOW), NOW), false);
  const w = world(); w.members.free.billing = { customer: "cus_test", live: false, paid: true, status: "active", until: NOW + 1e9 };
  assert.equal((await w.req("/planets", { user: "free" })).text, "FREE");
  await w.req("/api/billing/checkout", { user: "free", body: { plan: "month" } }); assert.equal(w.members.free.billing.customer, "cus_1");
});
test("membership page uses our own settings, and only for someone with a subscription", async () => {
  const w = world(); assert.equal((await w.req("/api/billing/portal", { user: "free", body: {} })).code, 404);
  w.members.free.billing = { customer: "cus_1", live: true }; await w.req("/api/billing/portal", { user: "free", body: {} });
  assert.equal(w.calls.at(-1)[1].configuration, "bpc_ours");
});
test("states: failed payment has 14 days, other projects' subscriptions do not count, best one wins", () => {
  const st = (L, t = NOW) => isPaying(billingState(L, true, t), t);
  assert.deepEqual(["active", "trialing", "past_due", "unpaid", "canceled", "incomplete", "paused"].map((status) => st([sub({ status })])), [true, true, true, false, false, false, false]);
  assert.equal(st([sub({ status: "past_due" })], NOW + 18 * DAY * 1e3), false); assert.equal(st([sub({ metadata: {} })]), false);
  assert.equal(st([sub({ status: "canceled", created: S }), sub({ created: S - 99 })]), true);
});
test("admin sees the money", async () => {
  const w = world(); const b = (o) => ({ customer: "c", ...billingState([sub(o)], true, NOW) });
  w.members.free.billing = b(); w.members.early.billing = { ...b(), plan: "year", amount: 4000 };
  const d = (await w.req("/api/admin", { user: "boss" })).j;
  assert.equal(d.stripe.mode, "live"); assert.equal(d.stripe.monthly, 833); assert.equal(d.stripe.supporters, 2);
  assert.equal(income([{ billing: { ...b(), live: false } }], true, NOW).supporters, 0);
  assert.equal((await w.req("/api/admin", { user: "free" })).code, 404);
});
