// What the owner's dashboard shows about use: pages opened per member and day, and a log of who did what.
// No IP addresses, no positions, no lead ids. Kept 400 days (expireAt, see firestore.indexes.json), as the privacy page says.
"use strict";
const DAY = 864e5, KEEP = 400 * DAY;
const dayOf = (() => { const f = new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York", year: "numeric", month: "2-digit", day: "2-digit" }); return (t) => f.format(new Date(t)); })();
const money = (b) => `$${(b.amount / 100).toFixed(2)} a ${b.plan}`;

/** What changed between two billing records, in words, or null. Renewals and repeated messages say nothing. */
function billingChange(before, after) {
  const was = Boolean(before?.paid && before.live === after.live), date = () => dayOf(after.until), test = after.live ? "" : "Test: ";
  if (!was) return after.paid ? `${test}Became a supporter, ${money(after)}` : null;
  if (!after.paid) return `${test}Membership ended`;
  if (before.status !== "past_due" && after.status === "past_due") return `${test}Payment failed, access until ${date()}`;
  if (!before.ending && after.ending) return `${test}Canceled, access until ${date()}`;
  if (before.ending && !after.ending) return `${test}Took back the cancellation`;
  if (before.plan !== after.plan) return `${test}Changed plan to ${money(after)}`;
  return null;
}

/** rows: [{day, uid, views: {page: n}, at}] of the last 30 days -> totals, one line per day, pages, and per member. */
function usage(rows, now) {
  const today = dayOf(now), week = dayOf(now - 6 * DAY), days = new Map(), pages = {}, members = {};
  for (let i = 0; i < 30; i++) days.set(dayOf(now - i * DAY), { people: 0, views: 0 });
  const seen = { today: new Set(), week: new Set(), month: new Set() };
  let weekViews = 0;
  for (const r of rows) {
    const d = days.get(r.day); if (!d) continue;
    const n = Object.values(r.views || {}).reduce((a, b) => a + b, 0);
    d.people++; d.views += n; seen.month.add(r.uid);
    if (r.day === today) seen.today.add(r.uid);
    if (r.day >= week) { seen.week.add(r.uid); weekViews += n; }
    for (const [p, v] of Object.entries(r.views || {})) pages[p] = (pages[p] || 0) + v;
    const m = (members[r.uid] ||= { views: 0, days: 0, last: 0 });
    m.views += n; m.days++; m.last = Math.max(m.last, r.at || 0);
  }
  return { today: seen.today.size, week: seen.week.size, month: seen.month.size, weekViews, pages, members, days: [...days].map(([day, v]) => ({ day, ...v })) };
}
module.exports = { DAY, KEEP, dayOf, billingChange, usage };
