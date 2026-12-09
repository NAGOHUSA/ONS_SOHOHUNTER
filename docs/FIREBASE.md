# Firebase layer (optional)

The site and the pipeline run without Firebase. Add it when you want verdicts shared
between people and devices, an audit trail, and an archive-sweep queue fed from the web app.

**Plan:** everything in sections 1–5 works on the no-cost **Spark** plan (Firestore +
Authentication, optionally Hosting). Cloud Functions and Cloud Storage need **Blaze** and
are separate, optional modules (section 6).

## 1. Collections

| Path | Written by | Contents |
|---|---|---|
| `candidates/{id}` | pipeline → `auto` map; reviewers → `review` map | `auto`: score, tier, class, flags, motion, group, match, evidence, breakdown, runId, strip, sungrazerLines. `review`: `{status, note, by, byName, at}`. Top level: `instrument`, `firstSeen`, `updatedAt`. |
| `annotations/{autoId}` | reviewers (append-only) | every verdict ever given: `candidateId, status, note, uid, byName, createdAt, score, tier` |
| `runs/{runId}` | pipeline | window, summary, calibration, known-check results |
| `sweepRequests/{id}` | reviewers create; pipeline updates | `instrument, start, end, note, status (queued/running/done/failed), uid, byName, createdAt, result` |
| `knownObjects/{id}` | reviewers | `name, instrument, ref, note, positions:[{t,x,y}]`; exported to `config/known_objects.json` each run |
| `meta/horizons` | admin | `bodies: {"DES=96P;CAP": "96P/Machholz"}`: extra bodies to look up from SOHO each run |
| `users/{uid}` | user creates own; admin sets `role` | `displayName, role (viewer/reviewer/admin)` |
| `users/{uid}/bookmarks/{id}` | owner | saved candidates / windows |

Candidate ids are stable across overlapping runs (`C3-YYYYMMDD-HHMM-xxxx-yyyy` of the
first detection, inherited when a later run sees the same object), so a verdict stays
attached to the object.

## 2. Security rules in one paragraph

`firebase/firestore.rules`. Nobody reads anything without signing in, and every list
query is capped, so anonymous traffic cannot spend your read quota. Reviewers may write
only the `review` map of a candidate (never `auto`), append annotations in their own name
with a server timestamp, queue sweep requests with validated fields, and edit known
objects. Roles can only be changed by an admin or in the console. Everything else is denied.
The pipeline uses a service account, which bypasses rules.

The rules have **not** been run through the emulator yet. Before trusting them:

```bash
cd firebase && npx firebase-tools emulators:start --only firestore
```

and try, signed in as a `viewer`: writing a review (must fail), reading a candidate
(must work); as a `reviewer`: writing a review (works), changing `auto` (fails),
setting your own role (fails).

## 3. Read / write budget

| Actor | Per event | Per day (typical) | Spark quota |
|---|---|---|---|
| Pipeline `sync` | 1 run doc + ≤ 30 candidate upserts per camera; 1 query to export reviews (≤ a few hundred docs) | ~300 writes, ~1,500 reads | 20,000 writes, 50,000 reads |
| Signed-in reviewer | 1 role read + ≤ 60 candidate reads per run opened; 2 writes per verdict | a few hundred | |
| Anonymous visitor | 0 | 0 | |

There are no realtime listeners and no polling of Firestore anywhere in the web app.

## 4. Setup

1. **Create the project** (Spark). Enable **Authentication → Google** and **Firestore**
   (production mode, a US region).
2. **Authentication → Settings → Authorized domains:** add `comets.ournightsky.us`.
3. **Web app config:** Project settings → Your apps → Web → copy `apiKey`, `authDomain`,
   `projectId`, `appId` into `web/config.js`. These values are public by design.
4. **Keyless CI auth** (same Workload Identity Federation pattern as your other repos; no
   service-account key):
   * service account, e.g. `hunter-ci@PROJECT.iam.gserviceaccount.com`, with roles
     **Cloud Datastore User** (pipeline sync) and, for the deploy workflow,
     **Firebase Rules Admin** + **Cloud Datastore Index Admin** (add **Firebase Hosting
     Admin** / **Cloud Functions Admin** only if you use those options);
   * allow the provider principal for `NAGOHUSA/ONS_SOHOHUNTER` to impersonate it
     (`roles/iam.workloadIdentityUser`), restricted to that repository.
5. **Repository variables** (Settings → Secrets and variables → Actions → Variables):
   `FIREBASE_PROJECT_ID`, `GCP_WORKLOAD_IDENTITY_PROVIDER`
   (`projects/NUMBER/locations/global/workloadIdentityPools/POOL/providers/PROVIDER`),
   `GCP_SERVICE_ACCOUNT`. Until `FIREBASE_PROJECT_ID` exists, every Firebase step is skipped.
6. Set the project id in `firebase/.firebaserc`, then run the **Firebase deploy** workflow
   (rules + indexes).
7. Sign in on the site once, then in the console set `users/<your uid>.role = "admin"`.
   Add reviewers the same way (`"reviewer"`).
8. Run **Hunt (live)**. The summary should show the sync step; `data/reviews.json` now
   carries team verdicts to signed-out visitors.
9. Uncomment the `schedule:` block in `.github/workflows/sweep.yml` so queued sweep
   requests are drained every hour.

## 5. Hosting the shell on Firebase (optional)

Set repository variable `DATA_BASE_URL` to the Pages data URL
(`https://nagohusa.github.io/ONS_SOHOHUNTER/data/` once the custom domain has moved, or
any URL that serves the `data/` tree), run **Firebase deploy** with *hosting* ticked, and
point `comets.ournightsky.us` at Firebase Hosting. Only the ~125 KB shell is hosted there;
frames stay on Pages because Hosting's no-cost transfer is 360 MB/day.

## 6. Blaze-only extras

| Module | Gives you | Guardrails |
|---|---|---|
| `functions: frameProxy` | pixel read-back on archival frames (set `frameProxy` in `web/config.js` to the function URL) | allow-list of two hosts and exact path patterns, GET only, 3 MB cap, `maxInstances: 3`, year-long immutable cache |
| `functions: dispatchSweep` | queued sweeps start immediately | needs secret `GITHUB_PAT` (fine-grained token, **Actions: read and write** on this repository only); `maxInstances: 1`; request stays queued if the dispatch fails |
| `storage.rules` | long-term curated strips / reviewer uploads | public read only under `curated/`; uploads ≤ 2 MB images, own folder |

Before enabling Blaze, set a **budget alert** (Billing → Budgets, e.g. USD 5) and keep the
`maxInstances` values. Deploy with the **Firebase deploy** workflow, ticking *functions*
and/or *storage*.
