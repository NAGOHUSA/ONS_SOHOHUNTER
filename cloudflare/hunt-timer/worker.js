/**
 * ons-hunt-timer: a Cloudflare Worker that starts ONS_SOHOHUNTER's GitHub workflows on a
 * timer, because GitHub's own scheduler stopped firing for this repository (no scheduled
 * run since 2026-10-30, while manual and push runs work).
 *
 * Cron triggers (set in wrangler.toml or the dashboard) map to workflows below. Each tick
 * calls GitHub's workflow_dispatch API with a fine-grained token that can only touch
 * Actions on this one repository (secret GH_TOKEN).
 *
 * GET /        -> JSON health: last run of each workflow (read-only, no secrets shown).
 * POST /run?w=hunt.yml with header "X-Run-Key: <RUN_KEY secret>" -> start one now (optional).
 */
const REPO = "NAGOHUSA/ONS_SOHOHUNTER";
const REF = "main";

// cron expression (exactly as configured) -> workflows to start
const SCHEDULE = {
  "17 */4 * * *": ["hunt.yml"],                 // live hunt, every 4 h
  "41 */3 * * *": ["deep_sky_tile_scan.yml"],   // deep-sky tiles, every 3 h
  "29 6 * * 1": ["accuracy.yml"],               // weekly injection-recovery check
};
const ALLOWED = new Set(Object.values(SCHEDULE).flat());

async function gh(env, path, init = {}) {
  return fetch(`https://api.github.com/repos/${REPO}${path}`, {
    ...init,
    headers: {
      Authorization: `Bearer ${env.GH_TOKEN}`,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "ons-hunt-timer",
      ...(init.headers || {}),
    },
  });
}

async function dispatch(env, workflow) {
  const r = await gh(env, `/actions/workflows/${workflow}/dispatches`, {
    method: "POST",
    body: JSON.stringify({ ref: REF }),
  });
  // 204 = accepted. Anything else is logged (visible in the Worker's Logs tab).
  if (r.status !== 204) {
    console.error(`dispatch ${workflow} failed: HTTP ${r.status} ${(await r.text()).slice(0, 300)}`);
    return { workflow, ok: false, status: r.status };
  }
  console.log(`dispatched ${workflow}`);
  return { workflow, ok: true };
}

async function health(env) {
  const out = {};
  for (const w of ALLOWED) {
    const r = await gh(env, `/actions/workflows/${w}/runs?per_page=1`);
    if (!r.ok) { out[w] = { error: `HTTP ${r.status}` }; continue; }
    const run = (await r.json()).workflow_runs?.[0];
    out[w] = run ? { event: run.event, status: run.status, conclusion: run.conclusion, started: run.run_started_at, url: run.html_url } : null;
  }
  return out;
}

export default {
  async scheduled(event, env, ctx) {
    const workflows = SCHEDULE[event.cron] || [];
    if (!workflows.length) console.warn(`no workflow mapped to cron "${event.cron}"`);
    ctx.waitUntil(Promise.all(workflows.map((w) => dispatch(env, w))));
  },

  async fetch(request, env) {
    const url = new URL(request.url);
    const json = (body, status = 200) => new Response(JSON.stringify(body, null, 1), {
      status, headers: { "content-type": "application/json", "cache-control": "no-store" },
    });
    if (!env.GH_TOKEN) return json({ error: "GH_TOKEN secret is not set" }, 500);
    if (request.method === "POST" && url.pathname === "/run") {
      const w = url.searchParams.get("w") || "hunt.yml";
      if (!env.RUN_KEY || request.headers.get("X-Run-Key") !== env.RUN_KEY) return json({ error: "forbidden" }, 403);
      if (!ALLOWED.has(w)) return json({ error: "unknown workflow" }, 400);
      return json(await dispatch(env, w));
    }
    if (request.method === "GET" && url.pathname === "/") {
      return json({ repo: REPO, schedule: SCHEDULE, now: new Date().toISOString(), last_runs: await health(env) });
    }
    return json({ error: "not found" }, 404);
  },
};
