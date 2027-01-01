# Firebase (hosting, members, Firestore)

The live site is Firebase Hosting and the **members** Cloud Function in project
`nagoh-comethunter`. The custom domain is `comets.ournightsky.us`. Pipeline files sit in a
private Cloud Storage bucket. Firestore holds members, reviews, logs, and admin settings.

A local checkout can still run the hunter and a static copy of `web/` without Firebase.
The public site cannot: pages and `/data` go through the members function, and GitHub
Pages was switched off on 30 December 2026.

**Plan:** Cloud Functions need the **Blaze** plan. The live site uses them. Firestore and
Authentication still have the usual daily quotas. The older `frameProxy` and
`dispatchSweep` functions are extras and are not deployed unless `OPTIONAL_FUNCTIONS=1`
is set (see `firebase/functions/index.js`).

## 1. Collections

| Path | Written by | Contents |
|---|---|---|
| `candidates/{id}` | pipeline → `auto` map; reviewers → `review` map | `auto`: score, tier, class, flags, motion, group, match, evidence, breakdown, runId, strip, sungrazerLines. `review`: `{status, note, by, byName, at}`. Top level: `instrument`, `firstSeen`, `updatedAt`. |
| `annotations/{autoId}` | reviewers (append-only) | every verdict ever given: `candidateId, status, note, uid, byName, createdAt, score, tier` |
| `runs/{runId}` | pipeline | window, summary, calibration, known-check results |
| `sweepRequests/{id}` | reviewers create; pipeline updates | `instrument, start, end, note, status (queued/running/done/failed), uid, byName, createdAt, result` |
| `knownObjects/{id}` | reviewers | `name, instrument, ref, note, positions:[{t,x,y}]`; exported to `config/known_objects.json` each run |
| `meta/horizons` | admin | `bodies: {"DES=96P;CAP": "96P/Machholz"}`: extra bodies to look up from SOHO each run |
| `users/{uid}` | user creates own; Firestore `role` set in the console or by a Firestore admin | `displayName, role (viewer/reviewer/admin)`. This role is for Firestore review tools. It does **not** open `/admin`. |
| `users/{uid}/bookmarks/{id}` | owner | saved candidates / windows |
| `members/{uid}` | members function at sign-in; owner changes `comp` / `blocked` on `/admin` | membership record used by the site |
| `site/config` | members function, from `/admin` | site settings (`levels`, `holdLeads`, released lead ids). Client reads and writes are denied. |
| `admin_log/{id}` | members function | owner changes from `/admin` |
| `activity/{id}` | members function | sign-ups, sign-ins, and similar events; deleted after 400 days |
| `usage/{day_uid}` | members function | pages opened per member and day; deleted after 400 days |

Candidate ids are stable across overlapping runs (`C3-YYYYMMDD-HHMM-xxxx-yyyy` of the
first detection, inherited when a later run sees the same object), so a verdict stays
attached to the object.

`/admin` is granted in code, not in `users/{uid}`. `isAdmin` in
`firebase/functions/lib/access.js` hashes the verified Google address and looks it up in
the `ADMINS` list in `firebase/functions/members.js`. To add or remove an owner, change
that list and deploy. Check those two files if the page refuses a sign-in you expected
to work.

## 2. Security rules in one paragraph

`firebase/firestore.rules`. Nobody reads anything without signing in, and every list
query is capped, so anonymous traffic cannot spend your read quota. Reviewers may write
only the `review` map of a candidate (never `auto`), append annotations in their own name
with a server timestamp, queue sweep requests with validated fields, and edit known
objects. Firestore `role` can only be changed by a Firestore admin or in the console.
`site/config` and `admin_log` are server-only. Everything else is denied.
The pipeline uses a service account, which bypasses rules.

If you change the rules, run them through the emulator before trusting them:

```bash
cd firebase && npx firebase-tools emulators:start --only firestore
```

and try, signed in as a `viewer`: writing a review (must fail), reading a candidate
(must work); as a `reviewer`: writing a review (works), changing `auto` (fails),
setting your own role (fails). There is also `firebase/functions/test/rules.mjs`. CI
currently runs the members unit tests, not that file.

## 3. Read / write budget

| Actor | Per event | Per day (typical) | Spark quota |
|---|---|---|---|
| Pipeline `sync` | 1 run doc + ≤ 30 candidate upserts per camera; 1 query to export reviews (≤ a few hundred docs) | ~300 writes, ~1,500 reads | 20,000 writes, 50,000 reads |
| Signed-in reviewer | 1 role read + ≤ 60 candidate reads per run opened; 2 writes per verdict | a few hundred | |
| Anonymous visitor | 0 | 0 | |

There are no realtime listeners and no polling of Firestore anywhere in the web app.
The members function does read Firestore for the signed-in session, membership, and
`site/config`. Those reads are separate from the table above.

## 4. Setup

The project is already `nagoh-comethunter`. One-time Google Cloud steps are in
`scripts/setup_gcp.sh`. If you rebuild from scratch:

1. **Create the project.** Enable **Authentication → Google**, **Firestore**
   (production mode, a US region), Hosting, Cloud Functions, and Cloud Storage.
   Functions need Blaze. Set a budget alert before you turn Blaze on.
2. **Authentication → Settings → Authorized domains:** add `comets.ournightsky.us`.
3. **Members sign-in** loads the web config from Hosting (`/__/firebase/init.json` on
   the welcome page). The older in-browser review layer still reads `web/config.js`.
   Those keys are empty in the repository today. If you expect shared Firestore
   verdicts in the comet or deep-sky pages, check `web/config.js`. The values are
   public by design.
4. **Keyless CI auth** (Workload Identity Federation; no service-account key):
   * a service account for GitHub Actions. `scripts/setup_gcp.sh` creates
     `github-comethunter@….iam.gserviceaccount.com` and grants Datastore, rules,
     indexes, Hosting, Functions, and related roles. Check the repository variable
     `GCP_SERVICE_ACCOUNT` for the account actually in use;
   * allow the provider principal for `NAGOHUSA/ONS_SOHOHUNTER` to impersonate it
     (`roles/iam.workloadIdentityUser`), restricted to that repository.
5. **Repository variables** (Settings → Secrets and variables → Actions → Variables):
   `FIREBASE_PROJECT_ID`, `GCP_WORKLOAD_IDENTITY_PROVIDER`
   (`projects/NUMBER/locations/global/workloadIdentityPools/POOL/providers/PROVIDER`),
   `GCP_SERVICE_ACCOUNT`, `MEMBERS_BUCKET`, `MEMBERS_ENV` (must include `DATA_BUCKET=…`
   for the members function), and `PUBLISH_PAGES`. Until `FIREBASE_PROJECT_ID` exists,
   every Firebase step is skipped. Do not put the bucket name or other secrets in git.
6. `firebase/.firebaserc` names `nagoh-comethunter` as the default project for local
   Firebase tools. `firebase.yml` does not read that file: it deploys with
   `--project` set from `FIREBASE_PROJECT_ID`.
7. A push to `main` that touches `web/**`, `firebase/**`, or `scripts/build_members.sh`
   runs **Firebase deploy**. On that push it deploys Firestore rules and indexes,
   Hosting, and the members function. You can also run the workflow by hand.
8. `/admin` opens for the owner accounts listed in `members.js`. Site settings are
   edited on that page and stored in `site/config`. A Firestore reviewer is still
   `users/<uid>.role = "reviewer"` (or `"admin"`) if you use the older review tools.
9. Run **Hunt (live)**. The summary should show the sync step when
   `FIREBASE_PROJECT_ID` is set. `data/reviews.json` carries team verdicts for people
   who can read that file.
10. The hourly `schedule:` block in `.github/workflows/sweep.yml` is still commented
    out. Queued sweeps wait until that is enabled, or until someone runs the workflow
    with the queue option. Check the workflow file before you rely on the queue.

## 5. Hosting

`comets.ournightsky.us` points at Firebase Hosting (GoDaddy CNAME to
`nagoh-comethunter.web.app`, changed 27 December 2026). `firebase/firebase.json` sends
`/`, the tool pages, `/account`, `/admin`, `/api/**`, and `/data/**` to the members
function. Other files come from the Hosting `_site` folder built by
`scripts/build_members.sh`. That build never copies pipeline `data/` into Hosting.

The members function reads pipeline files from the private bucket named by
`DATA_BUCKET` in `MEMBERS_ENV`. Hunt, sweep, deep-sky, and planet publish jobs copy
`data/` there when `MEMBERS_BUCKET` is set. Confirm those two variables name the same
bucket if a signed-in page cannot load frames.

GitHub Pages is off (`PUBLISH_PAGES=false`, 30 December 2026). The publish action can
still assemble a Pages artifact if that variable is turned back on. The live domain
does not use Pages.

## 6. Other Blaze modules

The members function is already deployed on every matching push to `main`. These
extras are not:

| Module | Gives you | Guardrails |
|---|---|---|
| `functions: frameProxy` | pixel read-back on archival frames (set `frameProxy` in `web/config.js` to the function URL) | allow-list of two hosts and exact path patterns, GET only, 3 MB cap, `maxInstances: 3`, year-long immutable cache |
| `functions: dispatchSweep` | queued sweeps start immediately | needs secret `GITHUB_PAT` (fine-grained token, **Actions: read and write** on this repository only); `maxInstances: 1`; request stays queued if the dispatch fails |
| `storage.rules` | long-term curated strips / reviewer uploads | public read only under `curated/`; uploads ≤ 2 MB images, own folder |

`index.js` loads `frameProxy` and `dispatchSweep` only when `OPTIONAL_FUNCTIONS=1`.
Keep a **budget alert** and the `maxInstances` values. A manual **Firebase deploy**
run can still tick *functions* or *storage*; a normal push already deploys the members
function with Hosting.
