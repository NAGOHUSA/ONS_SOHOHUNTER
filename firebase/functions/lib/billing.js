// Supporter memberships through Stripe. The Stripe account is shared with other projects, so everything here is
// tied to customers this site created itself; events about anyone else are ignored.
"use strict";
const APP = "sky-hunt";
const PLANS = { month: "sky_hunt_supporter_month", year: "sky_hunt_supporter_year" };        // price lookup keys, made by scripts/setup_stripe.sh
const DAY = 864e5, GRACE = 14 * DAY, LEEWAY = 3 * DAY;

/** One record from all of a customer's subscriptions: the best one wins. Times in ms. */
function billingState(subs, live, now) {
  const L = subs.filter((s) => s.metadata?.app === APP && !["incomplete", "incomplete_expired"].includes(s.status)).map((s) => {
    const it = s.items.data[0], start = (it.current_period_start || 0) * 1e3, end = (it.current_period_end || 0) * 1e3, late = s.status === "past_due";
    const paid = ["active", "trialing"].includes(s.status) || (late && now < start + GRACE);
    return { paid, status: s.status, plan: it.price.recurring?.interval || null, amount: it.price.unit_amount || 0, until: late ? start + GRACE : end,
      ending: Boolean(s.cancel_at || s.cancel_at_period_end), started: s.created * 1e3, ended: s.ended_at ? s.ended_at * 1e3 : null, subscription: s.id };
  });
  L.sort((a, b) => b.paid - a.paid || b.started - a.started);
  return { live, checked: now, ...(L[0] || { paid: false, status: null }) };
}
/** Test payments never open anything. The leeway covers a renewal message that arrives late. */
const isPaying = (b, now) => Boolean(b?.live && b.paid && b.until + LEEWAY > now);

/** Totals for the admin page, from the member records of the mode that is switched on. */
function income(members, live, now) {
  const B = members.map((m) => m.billing).filter((b) => b?.status && b.live === live), on = B.filter((b) => b.paid && b.until + LEEWAY > now);
  return { supporters: on.length, monthly: Math.round(on.reduce((n, b) => n + (b.plan === "year" ? b.amount / 12 : b.amount), 0)), late: on.filter((b) => b.status === "past_due").length,
    ending: on.filter((b) => b.ending).length, started: B.filter((b) => b.started > now - 30 * DAY).length, ended: B.filter((b) => b.ended > now - 30 * DAY).length };
}

/** deps: connect() -> {api, live, webhookSecret} or null, store, now(), onChange(uid, before, after) */
function createBilling({ connect, store, now, onChange }) {
  async function sync(uid, customer, { api, live }) {
    const subs = await api.subscriptions.list({ customer, status: "all", limit: 20 });
    const state = { customer, ...billingState(subs.data, live, now()) };
    // Stripe sends several messages at once: the swap is atomic, so only one of them sees the change and reports it.
    await onChange(uid, await store.setBilling(uid, state), state);
    return state;
  }
  const customerOf = (m, s) => (m?.billing?.customer && m.billing.live === s.live ? m.billing.customer : null);

  async function checkout(user, plan, site) {
    const s = await connect();
    if (!s) return { code: 503, error: "not_open" };
    if (!Object.hasOwn(PLANS, plan)) return { code: 400, error: "bad_request" };
    const { api } = s, m = await store.member(user.uid);
    let customer = customerOf(m, s);
    if (customer) {
      if ((await sync(user.uid, customer, s)).paid) return { code: 409, error: "already_supporter" };
      for (const o of (await api.checkout.sessions.list({ customer, status: "open", limit: 10 })).data) await api.checkout.sessions.expire(o.id);     // a second tab must not pay twice
    } else {
      customer = (await api.customers.create({ email: user.email, metadata: { app: APP, uid: user.uid } }, { idempotencyKey: `${APP}-${s.live}-${user.uid}` })).id;
      await store.setMember(user.uid, { billing: { customer, live: s.live, paid: false, status: null } });      // saved before paying, so the payment message finds the member
      await onChange(user.uid);
    }
    const price = (await api.prices.list({ lookup_keys: [PLANS[plan]], active: true, limit: 1 })).data[0];
    if (!price) return { code: 503, error: "not_open" };
    const each = `$${(price.unit_amount / 100).toFixed(2)} every ${plan}`;
    // No client_reference_id: another site on this Stripe account takes any value in that field for one of its own members.
    const session = await api.checkout.sessions.create({ mode: "subscription", customer, line_items: [{ price: price.id, quantity: 1 }],
      subscription_data: { metadata: { app: APP, uid: user.uid } }, success_url: `${site}/account?paid=1`, cancel_url: `${site}/account`,
      custom_text: { submit: { message: `Renews at ${each} until you cancel. Cancel any time on your Sky Hunt account page. Terms: ${site}/terms` } } });
    return { code: 200, url: session.url };
  }

  async function portal(user, site) {
    const s = await connect(), customer = s && customerOf(await store.member(user.uid), s);
    if (!customer) return { code: 404, error: "no_subscription" };
    const conf = (await s.api.billingPortal.configurations.list({ active: true, limit: 100 })).data.find((c) => c.metadata?.app === APP);
    if (!conf) return { code: 503, error: "not_open" };
    return { code: 200, url: (await s.api.billingPortal.sessions.create({ customer, configuration: conf.id, return_url: `${site}/account` })).url };
  }

  /** Called when someone comes back from paying, in case Stripe's message is still on its way. */
  async function refresh(user) {
    const s = await connect(), customer = s && customerOf(await store.member(user.uid), s);
    return { code: 200, paid: customer ? (await sync(user.uid, customer, s)).paid : false };
  }

  /** Stripe's messages can come twice or out of order, so each one only triggers a fresh look at the subscriptions. */
  async function webhook(raw, signature) {
    const s = await connect();
    if (!s?.webhookSecret) return { code: 503, error: "not_open" };
    let e;
    try { e = s.api.webhooks.constructEvent(raw, signature, s.webhookSecret); } catch { return { code: 400, error: "bad_signature" }; }
    const c = e.data.object.customer, id = typeof c === "string" ? c : c?.id;
    const m = id && e.livemode === s.live ? await store.memberByCustomer(id) : null;
    if (m) await sync(m.uid, id, s);
    return { code: 200, ok: true };
  }
  return { checkout, portal, refresh, webhook };
}
module.exports = { APP, PLANS, billingState, isPaying, income, createBilling };
