# ONS_SOHOHUNTER v2: upgrade plan and what was built

Prepared 2026-12-09 for `comets.ournightsky.us` / `NAGOHUSA/ONS_SOHOHUNTER`.

Everything marked **Verified** was checked that day against the real repository, the live
NASA / JPL / Sungrazer services, or by running the new code. Everything marked
**Assumption** or **Not yet run** is called out so you know exactly what still needs a
first real execution on your accounts.

---

## 1. Where things stand (audit)

| Finding | Status |
|---|---|
| The pipeline's last commit is 2026-11-29 01:00 UT. NASA has kept publishing frames without a break (frames up to 2026-12-09 21:42 UT were downloaded during this work). The outage is on the GitHub side, not upstream. | Verified |
| All six v1 workflows, including "SOHO Comet Hunter (detect)", were in state `disabled_manually` (switched off by hand, not by GitHub). | Verified (Actions API) |
| The repository history is very large: GitHub reports 15.97 GB, and the workflow's own comment says a full clone is ~16 GB; the current tree holds 5,562 files under `detections/` (2,644 PNG, 1,322 MP4, 1,322 GIF, 179 JPG); a 50-commit shallow clone is 441 MB. GitHub recommends < 1 GB and strongly recommends < 5 GB. | Verified |
| The last report lists **1,445 candidates from one 6-hour window, 479 of them labelled "comet"**. | Verified |
| Those 1,445 candidates point at only **15 distinct crop files**: crops are named by wall-clock second, so every track written in the same second overwrites the previous one. The review images do not show the candidate they are attached to. | Verified |
| The first candidate in that report moves 2.5 px per 12 min along +x with constant y. That is exactly the sidereal drift of a background star in C2. The old detector has no star rejection. | Verified |
| Other detector problems: the "occulter guard" (0.18 of the half-width) lies *inside* the C2 occulter; frames are "stabilised" with ECC although LASCO products are already Sun-registered; the Sun is assumed to be at the image centre (it is at (512.5, 518.7) in C2 and (505.5, 530.2) in C3); frames are taken from the "latest" page rather than a time window. | Verified |
| The site lists data through the unauthenticated GitHub contents API (60 requests/hour per visitor IP) and serves images from `raw.githubusercontent.com`. | Verified |
| The "NASA catalogue" URL the page loads (`comet.nrl.navy.mil/nrlsoho/cometdb.txt`) did not respond from here; the Sungrazer Project now lives at `sungrazer.nrl.navy.mil` with a different report format. | Verified unreachable from the build machine |
| `Ads.txt` is capitalised. Ad crawlers request `/ads.txt` and GitHub Pages paths are case-sensitive, so the current file is probably not being found. v2 ships `web/ads.txt`. | Likely; check in AdSense |

**Conclusion.** Restarting the old workflow would bring back a detector that floods the page
with stars and noise and a repository that keeps growing. v2 replaces the detector, stops
committing data, and moves state to where it belongs.

---

## 2. Architecture: GitHub for code and compute, static files for reading, Firebase for people

```
                 every 4 h (GitHub Actions, public repo, free standard runner)
 NASA SOHO archive ──▶ hunter (Python) ──▶ data/  ──▶ GitHub Pages artifact  ──▶ visitors
 JPL Horizons      ──▶  detect/track/score        (no git commits)              (static JSON + WebP, zero DB reads)
 Sungrazer reports ──▶  cross-check          │
                                             ├──▶ Firestore: candidates.auto, runs      (optional, ~300 writes/day)
 reviewers (Google sign-in) ── verdicts ────▶│◀── Firestore: candidates.review, annotations, sweepRequests
                                             └──▶ data/reviews.json (exported each run, so the public reads it for free)
```

### Decision matrix

| Capability | Where | Why |
|---|---|---|
| Source, tests, workflows, small config, group/star tables (≈ 130 KB) | **Git** | The only things that benefit from history. CI rejects any tracked file > 400 KB and any imagery. |
| Detection, tracking, scoring, archival sweeps | **GitHub Actions** | Needs minutes of CPU and NumPy/SciPy; free on a public repo; no cold starts; no per-invocation billing to run away. |
| Frames mirror (rolling 48 per camera), reports (30 days), cut-out strips | **Pages artifact** built by the workflow | Regenerable, bulky, public, cacheable. 1 GB site limit and 100 GB/month soft bandwidth fit comfortably (see budget). Never enters git. |
| Blink / difference / rock viewer, measuring, score display, filters | **Browser only** | Pure presentation of static files. Canvas compositing, no server. |
| Review verdicts, notes, audit trail, sweep queue, hand-entered known objects, roles | **Firestore + Auth (Spark)** | The only data that is small, human-written, must persist and must be shared. |
| Personal bookmarks and verdicts when not signed in | **localStorage** | Works with Firebase switched off entirely; exportable as CSV/JSON. |
| Public display of review state | **Static `reviews.json`** exported from Firestore each run | Anonymous visitors cost zero Firestore reads. |
| App shell on Firebase Hosting | **Optional** (`firebase.yml`, input `hosting`) | Only the ~125 KB shell moves; data stays on Pages because of the Hosting transfer cap below. |
| Pixel access to *archival* frames (centroids, values) | **Cloud Function `frameProxy` (Blaze, optional)** | NASA serves no CORS headers. Without it archival frames still blink and difference; only read-back is unavailable. |
| Instant sweep start | **Cloud Function `dispatchSweep` (Blaze, optional)** | Without it, queued sweeps start on the hourly poll. |
| Long-term curated imagery | **Cloud Storage (Blaze, optional)** | Not needed for the 30-day rolling window. Rules are included for when you want it. |

**Rule of thumb:** if it can be recomputed from NASA, it is a static file. If a person typed
it, it goes to Firestore. If it needs a secret or pixels from a host without CORS, it is a
function, and it is optional.

### Why data stays on GitHub Pages even if the shell moves to Firebase Hosting

One 8-hour C3 window is ~35 lossless frames ≈ 20 MB; C2 ≈ 14 MB. Firebase Hosting on the
no-cost plan allows 360 MB/day of transfer, which is roughly a dozen people playing
through a window. GitHub Pages' soft limit is 100 GB/month. GitHub Pages also answers with
`Access-Control-Allow-Origin: *` (checked today on a github.io-served page), so a shell on
another origin can still read pixels.

Judgment call that is yours: the site carries AdSense and a tip link. GitHub Pages is not
meant for sites that are primarily commercial. A free citizen-science tool with an ad is a
grey area, not a clear violation, and your own rule has been "commercial sites go to
Firebase Hosting". `firebase.yml` moves the shell in one click if you want to be on the
safe side; nothing else changes.

### Quotas and guardrails

| Limit (verified 2026-12-09) | v2 usage | Guardrail |
|---|---|---|
| Git repo: < 1 GB recommended, files > 100 MiB blocked | ~0.6 MB, 82 files | `.gitignore` for all outputs; CI fails on files > 400 KB or imagery |
| Pages site ≤ 1 GB; deployment must finish within 10 min | ~40 MB after one run; ~150 MB steady state (48 frames/camera, 30 days of reports + strips, 12 sweeps) | `prune()` every run; publish step refuses to deploy above 700 MB |
| Pages bandwidth 100 GB/month (soft) | a full C3 play-through ≈ 20 MB | frames load lazily (current ± 1, or the selected track's span) |
| Actions: free for standard runners on public repos; scheduled workflows are disabled after 60 days without repository activity | 6 runs/day × ~3 min | workflow re-enables itself each run (`gh api … /enable`); `concurrency: site` serialises all writers |
| NASA / Horizons / Sungrazer are free public services | ~75 frame GETs + ~10 API calls per run | identifying User-Agent, ≥ 150 ms between requests per host, ETag/disk cache, exponential back-off with jitter, stale-cache fallback |
| Firestore (Spark): 1 GiB stored, 50K reads, 20K writes, 20K deletes per day | pipeline ≈ 2 + ≤ 30 writes/run; a reviewer session ≈ 1 + ≤ 60 reads | no listeners, no polling; public never reads; every list rule is capped (`limit <= 60`); machine fields isolated under `auto` |
| Hosting (Spark): 10 GB stored, 360 MB/day transfer | shell only (~125 KB) | data excluded from the hosting deploy |
| Cloud Storage, Cloud Functions: not available on Spark | unused by default | optional modules; functions have `maxInstances` 1–3, strict URL allow-list, 3 MB cap, year-long cache headers |
| Browser polling | status + index every 10 min | stops while the tab is hidden; a new run is announced, never auto-loaded mid-inspection |

Sources: GitHub docs "About large files on GitHub", "GitHub Pages limits", "Usage limits,
billing, and administration"; Firebase pricing page.

---

## 3. The detection pipeline (`hunter/`)

Per camera and window (default 8 h, ~35 frames):

1. **Fetch** (`sources/`) by *time window* from the NASA archive directory listing; frames
   are immutable so they are cached forever, listings for 5 min.
2. **Calibrate** (`imaging.py`, `preprocess.py`): colour-mapped JPEG → intensity; Sun centre
   from the white limb ring NASA draws on each frame (voting + circle fit), falling back to
   measured defaults; cadence and every gap > 1.8× nominal are recorded.
3. **Mask**: pixels with zero temporal variance (occulter, corners, painted areas), the
   timestamp box, and per-frame telemetry drop-out blocks. A drop-out is not counted as a
   missed detection later.
4. **Background and filtering**: subtract the temporal median (static corona, hot pixels,
   vignetting), then a PSF-matched filter minus a 3.5 px Gaussian (removes CME fronts and
   streamer motion), normalised by a *local* robust noise map (32 px tiles) → SNR map.
5. **Detect** local maxima ≥ 4.5σ; measure sub-pixel centroid, flux, elongation, concentration.
6. **Stars**: the mode of pairwise velocities gives the star-drift vector for that run.
   Detections that reappear along it in ≥ 3 other frames are set aside (63 % of C3 detections).
   No catalogue and no assumption about spacecraft roll.
7. **Clutter**: sky cells that are over-dense in *each third* of the window (pylon edge,
   narrow streamer rays) are masked. A comet cannot do that, however slow.
8. **Link** (`tracking.py`): seed pairs limited by solar escape speed at that projected
   distance → vectorised third-point confirmation → forward/backward extension with a
   gate of centroid noise + the curvature solar gravity could produce; up to 2 consecutive
   misses; linear fit, constant-acceleration fit when ≥ 6 points clearly prefer it;
   duplicate paths merged.
9. **Score** (`scoring.py`) 0–100 as a sum the UI shows bar by bar:

   | Component | Max | Evidence |
   |---|---|---|
   | Persistence | 22 | detections and how completely they cover the span |
   | Path fit | 18 | RMS about the fitted path |
   | Gap signal | 15 | forced photometry at the predicted position in frames with *no* detection |
   | Point-like | 15 | concentration (real comets 0.74–0.80; coronal blobs 0.46–0.65 on real data) |
   | Brightness | 10 | median single-frame SNR |
   | Not chance | 10 | expected number of noise alignments of that length in that local density |
   | Physics | 10 | speed ≤ escape speed; smooth speed |

   Multipliers for radial outflow (CME material, streamer blobs), motion far slower than
   free fall (drifting coronal structure), dense clutter, near-sidereal motion, degraded
   frames. Bonus for agreement with a comet-group corridor.
10. **Group geometry** (`geometry.py`): Kreutz / Meyer / Marsden / Kracht corridors are
    propagated from real member orbits (elements fetched from JPL Horizons) and projected
    from SOHO's position for the date. A track is "Kreutz-like" if both its position and
    its velocity fit.
11. **Known-object layer** (`catalog/`), pluggable and fail-soft: planets and any listed
    bodies from **JPL Horizons with SOHO as the observer**; **reports already filed with the
    Sungrazer Project** (live listing, or the site's date-range filter for archival
    windows); bright ecliptic stars (labels); hand-entered objects. Each report states which
    checks ran, so "unmatched" is never silently unchecked.
12. **Publish** (`report.py`, `store.py`): JSON report, a cut-out strip per reviewable
    candidate that *follows the fitted path* plus a co-add, lossless WebP mirror of the
    frames, index, status. Candidate ids are inherited across overlapping runs so a verdict
    sticks to the object.

### Measured behaviour (all on real frames, 2026-12-09)

| Test | Result |
|---|---|
| Star drift, C3 | measured 2.723 px/h; model 2.70–2.72 |
| Star drift, C2 | measured 12.52–12.59 px/h; model 12.72 (the C2 JPEG scale is ~1.5 % off the nominal 11.9″/px) |
| Six bright stars predicted from Horizons-from-SOHO geometry | land within ~3 px in C3 |
| Group model vs JPL Horizons ephemerides of 7 real group comets as seen from SOHO | right group every time, match 0.83–1.00 |
| **Real comet in C3**, 2026-12-09 (Sungrazer report `report_wb_20261209003445`) | rank 1 of 19, score 83; next best 59; auto-labelled "reported", 3.1 px from the reported positions |
| **Same comet in C2** (report `report_wb_20261209110241`) | rank 1, score 89–96; picked up at 14:12 UT, an hour before the first reported C2 position |
| **Archive sweep** C3 2025-07-23 18:00 → 07-25 06:00 (190 frames, 6 windows, 3 min) | two Kreutz comets recovered at score 100 with 34 and 21 detections, each matched to its filed Sungrazer report at 0.2 and 0.5 px; 1 strong + 34 possible unexplained tracks in 36 h |
| Four comet-free windows (C2 ×2, C3 ×2, Dec 8–9) | 0 strong; 0–1 possible per C2 window, 4–7 per C3 window |
| Old detector on a comparable window | 1,445 candidates, 479 "comets" |
| Runtime, both cameras, including downloads | ~80–100 s |

**Injection-recovery** (synthetic point-source comets added to real frames, 12 per SNR bin
per camera; small sample, treat as ±15 %):

| Single-frame SNR | C3 found (≥ possible) | C3 strong | C2 found | C2 strong |
|---|---|---|---|---|
| 4 | 33 % | 25 % | 8 % | 0 % |
| 5 | 92 % | 83 % | 83 % | 33 % |
| 6 | 100 % | 100 % | 92 % | 83 % |
| 8 | 92 % | 83 % | 100 % | 92 % |
| 12 | 92 % | 83 % | 100 % | 100 % |

### What it will not do (say this on the site, too)

* It works on the public 8-bit JPEGs. Comets fainter than ~5σ per frame, the ones expert
  hunters find by eye in level-0.5 FITS, are mostly missed.
* Anything that moves with the stars, or more slowly than ~45″/h, is absorbed by the
  background model or the star filter.
* A comet crossing the pylon or a persistent streamer ray is lost while it is there.
* In C3 inside ~8 R☉ the corona itself produces compact moving blobs; several "possible"
  tracks per window there is normal. They are why a person reviews before anything is reported.
* The score ranks leads. It is not a probability, and "unmatched" means "not in the checks
  that ran", not "new". Confirmation belongs to the Sungrazer Project.

---

## 4. Archival engine

`python -m hunter sweep --instrument C3 --start … --end …` (or the **Archive sweep**
workflow form, or a queued request from the web app):

* splits the range into overlapping 8-hour windows (2 h overlap), max 7 days per sweep;
* runs the same pipeline per window against the same NASA archive tree (1996 → today);
* cross-checks every window with Horizons-from-SOHO and the Sungrazer reports filed for
  those dates;
* inherits ids across windows, merges segments of the same object, and writes
  `sweeps/<id>/summary.json`: **ranked unexplained candidates**, explained ones, per-window
  frame counts and gaps, errors, and a seven-step follow-up checklist (blink, confirmation
  lists, transits, corridor, FITS, second instrument, report format);
* deletes downloaded archive frames as it goes.

Limits to know: the Sungrazer report database was checked for 2025 dates; how far back it
reaches is not documented. For older years the positional "already reported" check may
return nothing, and the yearly Sungrazer tables become the manual check (it is on the
checklist).

---

## 5. What is in the box

```
hunter/               detection pipeline (NumPy, SciPy, Pillow only)
  sources/            lasco_nascom (live + archive), local (fixtures), helioviewer (experimental)
  catalog/            horizons, sungrazer reports, bright stars, manual list
  geometry.py         ephemeris, projection, star drift, escape gate, group corridors
  preprocess.py detect.py drift.py clutter.py tracking.py scoring.py report.py pipeline.py
  inject.py           injection-recovery accuracy harness
  synthetic.py        deterministic test scene (stars, cosmic rays, hot pixel, clutter, drop-out, gap, comets)
  store.py cli.py     published tree, index, pruning; hunt / sweep / sweep-queue / inject / sync / selftest
  firebase_sync.py    optional Firestore bridge (keyless auth)
web/                  static app, no build step: index.html, styles.css, config.js, js/{app,viewer,data,reviews,firebase}.js
firebase/             firestore.rules, firestore.indexes.json, storage.rules, firebase.json, functions/
.github/workflows/    ci.yml, hunt.yml, sweep.yml, accuracy.yml, firebase.yml  (+ actions/setup, actions/publish)
config/               hunter.toml (every threshold), known_objects.json
tests/                77 tests, no network (real fixtures for the Horizons and Sungrazer parsers)
scripts/              demo.py (offline site), smoke.sh (post-deploy), migrate_repo.sh (one-time history reset)
docs/                 this file, FIREBASE.md, TUNING.md
```

---

## 6. Rollout

### Phase 1: restore and stabilise (about an hour, no Firebase)

1. **Try it offline first.** `pip install -r requirements-dev.txt && python -m pytest &&
   python scripts/demo.py && python -m http.server 8765 -d _site`. You should see two
   strong candidates on a synthetic C3 window.
2. **Try it against NASA.** `python -m hunter hunt --out data --cache .cache`, then copy
   `web/` and `data/` into one folder and serve it. ~90 s.
3. **Replace the repository contents.** Done 2026-12-09 (see the deployment log).
   `scripts/migrate_repo.sh` remains as a record of the procedure.
4. **Settings → Pages → Source: GitHub Actions.** Keep the custom domain
   `comets.ournightsky.us`; DNS does not change.
5. **Actions → "Hunt (live)" → Run workflow.** Then enable the schedule if GitHub shows it
   as disabled.
6. **Smoke check:** `scripts/smoke.sh https://comets.ournightsky.us`.

Exit criteria: status pill "Live"; newest frame < 2 h old; star drift measured within 8 %
of expected for both cameras; repository size on a fresh clone < 2 MB.

### Phase 2: Firebase persistence and the archive queue (an evening)

Follow `docs/FIREBASE.md`: project on Spark, Google sign-in, Firestore, Workload Identity
Federation for the repo, three repository variables, paste the web config into
`web/config.js`, make yourself `admin`. Run "Firebase deploy", then "Hunt (live)".

Exit criteria: a verdict set in one browser appears in another after sign-in; after the
next run it appears for signed-out visitors (from `reviews.json`); a queued sweep is
processed within the hour.

### Phase 3: scoring and tuning (ongoing, an hour a week at first)

Review the "possible" list for two weeks and mark verdicts. Read `docs/TUNING.md`. Change
one threshold at a time in `config/hunter.toml`, re-run `python -m hunter inject` for both
cameras, and keep the change only if recall at SNR 5–6 holds and unmatched candidates do
not climb. The weekly **Accuracy check** workflow repeats this automatically and fails if
bright-comet recall drops below 60 %.

### Phase 4: live hunting workflow

Add `ALERT_WEBHOOK_URL` (Slack or Discord) to be pinged on strong unexplained candidates.
For each lead: blink → difference → rock the track → check the strip and co-add → read
the known-object line → measure by hand if needed (Measure tool) → copy positions → the
Sungrazer report form (minimum 2 positions in C2, 3 in C3; they need 6–7 frames to
confirm). Mark the verdict so the next run and the next person see it.

---

## 7. Verification and troubleshooting

**Automated:** `ci.yml` (77 tests, self-test, JS parse, config validity, no-binaries
check), `accuracy.yml` (weekly injection-recovery on real frames), `scripts/smoke.sh`.

| Symptom | Likely cause | What to do |
|---|---|---|
| Pill says "Pipeline stalled" | workflow disabled or failing | Actions tab; "Enable workflow"; read the run summary table |
| "Feed delayed", `only N frames in window` | upstream gap (SOHO keyholes, safe mode, DSN) | nothing: the run exits 0, publishes an honest status and recovers by itself. Gaps are drawn red on the scrubber. |
| `source_errors` list HTTP 5xx / timeouts | NASA archive slow | retried 4× with back-off; stale cache is used; opt-in fallback `--source lasco_nascom,helioviewer` (experimental geometry) |
| Star drift "not measurable" or off by > 8 % | too few frames, a roll manoeuvre, or NASA changed the product | look at a frame; if the image is rotated the measured roll absorbs it, if the scale changed update `plate_scale` in `hunter/config.py` |
| Sun centre source "default" | the limb ring was not found (product changed) | update `sun_center` defaults; everything still runs |
| `known_checks` shows `failed:` for horizons or sungrazer_reports | service down or HTML changed | the run continues; the UI warns that "unmatched" is weaker; fix the parser in `catalog/sungrazer.py` (fixtures in `tests/fixtures`) |
| Frames show but "pixel values need mirrored frames" | viewing an older run or an archive sweep (frames come straight from NASA, no CORS) | expected; enable `frameProxy` if you want read-back there |
| Blank viewer, console shows CORS errors on `data/…` | shell and data on different origins with a wrong `dataBase` | set `dataBase` in `web/config.js` (or the `DATA_BASE_URL` variable) to the Pages `…/data/` URL |
| Sign-in popup closes immediately | domain not authorised | Firebase console → Authentication → Settings → Authorized domains: add `comets.ournightsky.us` |
| "Missing or insufficient permissions" when saving a verdict | your `users/{uid}.role` is not `reviewer`/`admin` | set it in the console; the verdict was kept locally meanwhile |
| Firestore `RESOURCE_EXHAUSTED` | daily quota | the site keeps working from static files; check for an accidental loop; quotas reset at midnight Pacific |
| Publish step fails "Published tree is N MB" | retention too generous | lower `--keep-frames` / `--keep-days` in `hunt.yml` |
| Sweep queued but nothing happens | no Firebase variables on the repo, or WIF mis-bound | run the sweep from the Actions form meanwhile; see FIREBASE.md §4 |

---

## 8. Deployment log

**2026-12-09, v2 went live.**

* v2 was first committed on top of `main`, then, at the owner's request the same evening,
  **the v1 history was purged**: `main` was replaced by a single parentless commit
  (`18c2287`). There were no other branches, tags, pull requests or forks, so nothing
  references the old objects any more. A full fresh clone is 336 KB (1 commit, 82 files).
  GitHub's own size counter still reads ~16 GB until its next garbage collection; GitHub
  Support can run that on request. Any existing local clone must be deleted and re-cloned.
* Pages source switched to **GitHub Actions**. Removing the root `CNAME` file in the push
  cleared the custom domain (with branch deploys the file *is* the setting); it was
  re-entered in Settings → Pages as `comets.ournightsky.us`, DNS check passed, HTTPS enforced.
* **CI** passed on its first run on GitHub. **Hunt (live)** passed on its first run
  (3.5 min) and deployed; `scripts/smoke.sh https://comets.ournightsky.us` passes.
* First production run: C2 found the day's reported comet at 94 (auto-labelled
  "reported"); C3 raised one strong unexplained lead (70.3, five detections at 21 R☉)
  and seven possibles for review.
* **Archive sweep** passed on its first run on GitHub (C3, 2025-07-23 18:00 → 07-25 06:00)
  and is published: both Kreutz comets at score 100, each matched to its Sungrazer report.
* **Accuracy check** passed on its first run on GitHub. Found (≥ possible) at SNR 4 / 5 / 6 /
  8 / 12: C3 33 / 83 / 100 / 100 / 67 %, C2 17 / 67 / 100 / 100 / 100 % (6 injections per bin).
* The hourly sweep schedule is commented out until Firebase is configured.
* **One-click Sungrazer reports** added: "Report to Sungrazer…" on every candidate and on
  hand measurements opens a dialog (name remembered, sighting type, group, editable
  positions, validation against the project's minimums), then opens the official form;
  `web/js/sungrazer-fill.js` (via the userscript or the bookmarklet on `/sungrazer.html`)
  fills every field and adds the position rows. Tested on the live form: 5 of 5 rows and all
  fields filled; the math question, the honeypot and Save are deliberately left to the person.
  Nothing was submitted during testing.

**2026-12-10, timer moved to Cloudflare.** GitHub's scheduler has not started a single
scheduled run in this repository since 2026-10-30 (all workflows, including Deep-sky; manual
and push runs always work; settings checked). Cloudflare Worker `ons-hunt-timer`
(`cloudflare/hunt-timer/`, account support@nagoh.us) now calls `workflow_dispatch` on cron:
hunt every 4 h at :17, deep-sky every 3 h at :41, accuracy Sundays 06:29 UTC. It needs the
secret `GH_TOKEN` (fine-grained PAT, this repo only, Actions read/write, expires after a
year: renew it). Health: `https://ons-hunt-timer.round-surf-f7de.workers.dev/`. The GitHub
`schedule:` blocks are left in place; if GitHub ever fires them too, the `site` concurrency
group just queues the duplicate.

**2026-12-10, real cause of the missing scheduled runs found and fixed.** GitHub runs a
schedule as the account that last changed its cron line; those commits were credited to the
outside account `claude` (via `noreply@anthropic.com`), which has no access here, so every
slot was skipped. With Greg's approval the cron lines were re-committed as NAGOHUSA
(`351b1ec`, `d22b9e0`) and moved two minutes: hunt `19 */4`, deep-sky `43 */3`, accuracy
Mondays 06:31 UTC. `CLAUDE.md` now tells future sessions to commit cron changes as the owner.
The Cloudflare timer has no token and stays inert as a spare.

**2026-12-10, the cron re-commit did not help.** The 12:19, 12:43, 15:43 and 16:19 UTC slots
still did not fire, so authorship was not (or not the only) cause; the real cause is unknown.
With Greg's approval (he is away for over a week), `timer.yml` keeps things running without
any token: each run queues its successor, starts hunt + deep-sky (+ accuracy when 7 days
old), then sleeps 180 min. It stops itself after 2026-12-27 (`STOP_AFTER`). Longer-term
fix: add `GH_TOKEN` to the Cloudflare Worker and delete `timer.yml`.

**2026-12-12, CCOR-1 and CCOR-2 added.** NOAA's two compact coronagraphs (GOES-19 and
SOLAR-1/SWFO-L1) now run in every hunt beside C2/C3 and have their own tabs, sweeps, accuracy
checks and Sungrazer report conversion (2048x1920 pixel frame). Source: NOAA SWPC FITS, reduced
on download; reduced frames are carried in the Actions cache (`.cache/frames/CCOR*`). New
dependency: astropy (FITS reader only). On real frames the pipeline recovered a comet reported
from CCOR-1 on 2026-12-08 at rank 1 and did not detect a faint Kreutz comet reported from CCOR-2
on 2026-12-11 (~1.4σ per frame). Details, measurements and limits: `docs/CCOR.md`. Also in this
change, for all cameras: a candidate is matched to a filed report up to 4 h past the report's
last position, and the newest 100 (was 60) reports are read.

**2026-12-14, live stream card.** The workbench shows the Our Night Sky 24/7 YouTube live stream in a card under the frame inspector (`#liveCard`, embed by channel ID so it follows each new broadcast). Player kept at least 356x200 so embedded plays count on YouTube.

**2026-12-17, "Comets you can see right now" card.** Under the live stream card (`#visCard`, `web/js/visible-comets.js`): known comets in reach of a telescope tonight, with a finder chart. The list (`data/comets-now.json`, rebuilt daily) and the chart code come from live.ournightsky.us (repo ONSLIVE, see its CLAUDE.md); nothing is added to this pipeline. The card stays hidden when that list cannot be reached or is over 4 days old. These are known comets, not leads from this workbench.

**2026-12-17, stacked search, all-detections page, Deep-Sky cut-out fix.** Faint Kreutz comets are now searched for by adding CCOR frames along comet paths (`docs/CCOR.md` has the measurements). `detections.html` lists every camera's detections of the last 30 days on one page from `data/detections.json` (`hunter/triage.py`): "worth a look", "already reported or known", "probably not comets" with the reason. Each run re-checks that list against the current Sungrazer log, so reports filed later are picked up. Deep-Sky blink cut-outs grow to hold the whole path (a 161 px cap left the first dot of ds-ztf-654d025a3c outside its picture); older records are redrawn when their tile is scanned again.

**2026-12-17, hourly hunts.** `timer.yml` now ticks every 60 minutes (was 180); deep-sky scans keep their 3-hour pace. The `19 */4` schedule stays as a backup. The timer stops itself after `STOP_AFTER` (Greg extended it from 2026-12-27 to 2027-03-31 the same day); after that only the backup runs. Reports older than 3 days are thinned to one per 3.5 h and camera, except runs with a reported, known or stacked object. Triage also rejects tracks whose dot comes from a single bright frame (cosmic rays).

**2026-12-27, members area added (not switched on yet).** Free Google sign-in in front of the
site, on Firebase project `nagoh-comethunter`: `firebase/functions/members.js`, `lib/app.js`.
Results are also copied to the private bucket `nagoh-comethunter-data` once the repository
variable `MEMBERS_BUCKET` is set. `PUBLISH_PAGES=false` stops the public GitHub Pages copy.
Google Cloud setup: `scripts/setup_gcp.sh`.

## 9. Not yet run, and assumptions

* **On GitHub so far:** `ci.yml`, `hunt.yml`, `sweep.yml` and `accuracy.yml` have all run
  green by manual dispatch. Not yet exercised there: the first *scheduled* hunt with its
  keep-alive step, the queue-draining path of `sweep.yml`, and `firebase.yml` (all three
  Firebase-dependent paths wait for a Firebase project).
* **Firestore rules** have not been run through the emulator. **Cloud Functions** are
  syntax-checked only. **`hunter sync` / `sweep-queue`** have not talked to a real project.
* **Helioviewer adapter**: listing, download and JPEG2000 decoding work; geometric
  equivalence with the NASA product is unverified, so it is opt-in.
* **Horizons frame**: longitudes for a spacecraft observer are treated as J2000-ecliptic.
  This is empirical (it puts six stars within ~3 px; the of-date alternative misses by 24 px).
* **Bright-star table**: 37 stars; six were checked on real frames.
* **Roll**: the NASA JPEGs were ecliptic-north-up on the test dates. The pipeline measures
  roll from the star drift each run instead of trusting that.

- 2026-12-12: C2 star drift went unmeasured all day (a bright streamer gave many near-stationary pairs, so the drift mode locked on zero). The mode is now searched only at plausible sidereal speeds; 4 windows re-run (Dec 10–12) all measure within 3%. Regression test added. Timer chain healthy: hunt + deep-sky every 3 h since Dec 10, all succeeded.

- 2026-12-18: Reports with a single position ("Known Comet Now Entering" usually has one) are now matched. They were skipped, so C2-20261218-0136-0156-0924 stayed "strong" although report_wb_20261217212551 had named it the evening before. Matches found after a run are also written back into that run's report, so the run menu, status counts and alert agree with the list, and a match survives the report scrolling off the newest-100 log.

- 2026-12-20: Buy Me a Coffee added to the three main pages (`web/js/support.js`): a strip with link and QR code above the footer, and a popup shown once per browser on the first visit. The address is `links.support` in `web/config.js`; `web/support-qr.svg` encodes the same address.

- 2026-12-21: Deep-Sky false leads fixed. Same-night tracks are now checked against fixed stars (other nights' template and Gaia); a track with more than half its points on stars is rejected, and its old record is withdrawn from the registry unless a person reviewed it. Replayed on the real ZTF images: ds-ztf-654d025a3c, -b03f3dc458 and -50ca4df2fd are gone, asteroid 10900 Folkner is still found. If a star catalogue fails to download, nothing from that tile is published as uncataloged and the tile is re-queued. The scan job now restores the cache with the same path list the publish job saves; before, it found no cache and rescanned the first 4 tiles every time. Leads ruled out by hand go in `config/deepsky_withdrawn.json`; every publish removes them.
- 2026-12-22: Deep-Sky page cleaned by hand at Greg's request: 93 records checked against their pictures, Pan-STARRS and Gaia, and withdrawn (`config/deepsky_withdrawn.json` has the reason for each). 70 of them came from two sky patches in one run. Left for follow-up: ds-ps1-1725e49fb7 and ds-neowise-a1f5df70da.
- 2026-12-22: the deep-sky scanner ignores detections next to image seams (where the number of stacked exposures changes) and on detector columns/rows, judges noise per template depth, and distrusts nights that produce swarms of tracks. Replayed on the real ZTF images: 41, 29 and 6 false movers became 0; all five known asteroids are still found. The Pan-STARRS part could not be replayed (their image server answered "FITS file not found").
- 2026-12-22: ds-ps1-1725e49fb7 withdrawn too (Greg's OK): probable camera glitch, not found on two later nights. Only ds-neowise-a1f5df70da is left of the hand-checked leads.
- 2026-12-22: CCOR-1 flood fixed. NOAA re-pointed the camera from 21:45 to 02:00 UT (Sun centre 110 px away, counts 4x lower). Windows mixed both pointings, the star drift was read at right angles, and 60 stars were listed as strong candidates. A window now uses frames of one pointing only (`steady_frames`), and a CCOR drift that contradicts the header is refused. Replayed on the same NOAA frames: 60 strong became 0 strong, 2 possible.
- 2026-12-23: 11 deep-sky leads from the first four scans with the seam filter (16 tiles) checked by hand and withdrawn: one known asteroid (182118), one catalogued star, nine image artifacts.
- 2026-12-23 (merged with Greg's OK): (1) Deep-sky: diffuse light (star glow, smears) is no longer a "new source", and slow or mis-joined known asteroids are matched. (2) CCOR-2 early watch: a faint Kreutz path seen in two hourly runs (5.0 sigma twice, 5.5 once) is followed and listed as "early watch", not as "worth a look". On 141 hourly windows of 2026-12-03..21: about one false alarm a day; the 2026-12-20 comet flagged on data to 17:15 UT, reported 23:43 UT. (3) `scripts/alert_leads.py` opens an issue assigned to the owner for each new lead (needs `issues: write`). Note: the time in a Sungrazer report id is US Eastern, not UT (checked on about 370 reports, it shifts by an hour with daylight saving).
- 2026-12-23: six more Deep-Sky false leads withdrawn with Greg's OK: three pieces of one streak, three made of fixed Pan-STARRS stars.
- 2026-12-23: Deep-Sky, the four fixes from the hand check of 12-23. A same-night track point is ruled out when a source of about its brightness stands at that spot in the night's other frames (a fixed star or galaxy the other nights' template misses), when it is sharper on the unblurred frame than that frame's stars (cosmic ray), or when its light runs on along a line (knot on a satellite trail, bleed or glare flare); a track with more than half its points ruled out is dropped. Of two tracks through one spot only the better is kept. A lone new spot on a Pan-STARRS DR2 source seen 10+ times is a known, changing source (KNOWN_VARIABLE), not uncataloged. Replayed on 8 real ZTF tiles: all 6 hand-rejected leads gone or reclassified, all 8 known-asteroid detections kept; of 23 planted asteroids found, none wrongly rejected.
- 2026-12-23: Deep-Sky, root cause of the red "movers" (added to the four fixes above). The coadd of a night with g and r frames is the fainter of the two, so red stars and galaxies were nearly missing from the reference and every r frame of another night "found" them as new light. When the other nights mix filters, a frame is now compared with exposures in its own filter, and a lone spot equally bright on other nights in its filter is dropped (two leads that only looked like changing variables go with it). Cosmic rays and bad pixels are also judged on the untouched exposure. On 13 real ZTF tiles: all known asteroids kept, detections on the worst night 102 -> 5. Planted asteroids, 126 in 7 tiles: 98 found (99 before), every one brighter than mag 18.5 found before is still found. Not tested on Pan-STARRS images (its cutout server could not be reached from the session). One NEOWISE lead withdrawn.
- 2026-12-23: Comet tracker false alarms cut (replaces the undeployed `comet-hunter-false-alarm-fix.patch` of 12-17). Two new measures per track, shown in the report's evidence as `reused_spots` and `edge_fraction`: the share of its points whose pixel holds a detection in 2+ other frames while the track puts the object elsewhere (hot pixels, pylon bands, the CCOR-2 x~640 coronal patch, CCOR-1 inner glare), and the share within 3 px of the edge of usable sky. 30 %+ reused spots (flag `reused_spots`) or half its points on the edge (flag `hugs_mask_edge`) multiplies the score by 0.6. Replay of 24 CCOR windows, 2026-12-15..23: strong false tracks 64 -> 4; all 8 real comet detections (including 3 stacked) keep their scores and stay strong. Fake-comet injection (10 trials, one window per camera): 2 of about 150 planted comets that scored strong now score possible, none lost; false candidates on the untouched windows fell from 4 strong + 12 possible to 2 + 0 (CCOR-2) and from 8 + 47 to 0 + 0 (CCOR-1). The C2 Kreutz comet of 12-18 is unchanged (93.6). The new flags lower the score only; they do not veto "worth a look".
- 2026-12-24: Comet leads go straight to Greg's phone (ntfy app) and/or e-mail through `scripts/notify.py`, because GitHub's notifications got lost among others. Secrets: `NTFY_TOPIC`; `ALERT_EMAIL` + `ALERT_EMAIL_APP_PASSWORD`. The issue stays as the record of what was announced and pings him only if no direct channel delivered. Test with the "Test comet alert" workflow.

**2026-12-25, missed comets used to improve detection.** Replayed a month of filed Sungrazer reports. C2 now
searches out to 8.6 solar radii and masks only the timestamp's strokes; noise is measured per pixel; a new
faint-comet search (`hunter/fieldsearch.py`) runs on C2 and, at full resolution, on CCOR-2. Numbers and limits:
`docs/CCOR.md`. New dependency: numba. The first hunt after deployment downloads all CCOR-2 frames of the window
again, and a hunt takes one to two minutes longer.

**2026-12-26, archive wipes stopped.** The published archive kept resetting (12-18, 12-20, 12-26) because raw
downloads were never removed from `.cache/http`: it passed GitHub's 10 GB cache limit and was evicted together with
`data/`. Responses over 2 MB are no longer kept, cached images go after a day and pages after 14. To put a lost
archive back, run "Hunt (live)" with `restore_artifact` = the id of the last good `github-pages` artifact (kept for
one day); `scripts/restore_archive.py` adds what is missing and never overwrites newer files.

**2026-12-26, "Submitted and watching".** The home page and All detections list the reports Greg has filed with the
Sungrazer Project, each linked to the official report. The list is `web/submitted/reports.json`, edited by hand: add
a report when it is filed, update `status` and `checked`, and remove it if the report is retracted.

**2026-12-26, follow-up scans.** Before anything is called "worth a look" (and before it can raise an alert),
`hunter/followup.py` fetches the original frames again and adds up the light along its path in every frame, not only
where something was detected. It needs 5 sigma (4 for a stacked find), more than the sky beside the path, and a signal
without the two best frames. Checked on real frames: 9 of 9 endorsed C2 reports passed, and so did every endorsed
CCOR-2 comet the detector itself marked (weakest 5.4 sigma); C2-20261225-1326-0213-0969 (glare edge above the date, 3.3
sigma) failed. Of 8 endorsed C3 reports 3 passed, but the detector does not find any of those 8, so the scan costs
nothing there. CCOR-1 comets were not checked. Verdicts are kept in `data/followup.json` and repeated until the
frames are 6 h old. When frames cannot be fetched the label stays and the card says the scan is still to come.

**2026-12-27, deep-sky proof gate.** All 27 uncataloged leads on the site were unproven: one was asteroid 58957 whose
JPL check had been skipped, one a real one-night source ZTF had already recorded (ZTF21aalwtie), the rest noise and glare.
Uncataloged leads now need proof of motion and a finished JPL check (`pipeline/deep_sky/confirm.py`), skipped checks are
retried, and ZTF exposures are spread over the night. See DEEP_SKY_PIPELINE.md, section 4.

**2026-12-27, JSON copy for scheduled checks.** Every publish also keeps a `site-data` artifact (the JSON of `data/`, no
pictures, 2 days), because the site's own `/data` needs a sign-in. The scheduled comet check reads the newest one with
`gh`. The repository is public, so anyone with a GitHub account could download it too.

**2026-12-27, members site switched on.** `comets.ournightsky.us` is now Firebase Hosting (project `nagoh-comethunter`):
GoDaddy CNAME `comets` changed from `nagohusa.github.io` to `nagoh-comethunter.web.app` at 00:48 UT on 12-28, about 7
minutes of certificate warnings. Pages, sign-in and locked `/data` checked. `live` was not touched. The site's two
addresses are listed in `firebase/functions/members.js`; the `SITE_URL` line left in the `MEMBERS_ENV` variable is unused.
GitHub Pages is still published as the way back: point the CNAME to `nagohusa.github.io` again. Once the new site has run
well for a day or two, set the repository variable `PUBLISH_PAGES` to `false` and unpublish Pages in Settings.

**2026-12-27, Planet Hunter.** New section `/planets`: a search of NASA TESS light curves for planets around other stars
(`docs/PLANET_HUNTER.md`), 1,200 stars four times a day through `timer.yml`. One new file, `data/public/planets.json`, is
readable without a sign-in, for the live stream. `hunter/http.py` now also retries downloads that are cut off half-way.

**2026-12-28, public summary for the stream.** The member login had locked out the stream's comet and Deep Sky Hunter screens. `scripts/public_summary.py`
now writes `data/public/stream.json` and `data/public/img/` on every publish; with `planets.json` they are the only data readable without
a sign-in (`OPEN` in `firebase/functions/lib/app.js`). A lead is listed without its time, position, id or star field; ruled-out detections only as counts.

**2026-12-28, one work list and a public dashboard.** `scripts/next_steps.py` (run by `public_summary.py` on every publish) sorts everything open in the
three searches into needs a person, with the software, waiting on the experts. Full list: `data/next_steps.json`, shown on top of `/detections`. Public
version without ids, times or positions: `next` in `data/public/stream.json`, shown on live.ournightsky.us/hunt/ (repo ONSLIVE). Faint watched paths close
after 24 h. Work found by hand goes in `config/open_items.json`; never put a date or position there, this repository is public.

**2026-12-28, one link.** live.ournightsky.us is the only address Greg shares. Its `/hunt/` page now explains the hunt with examples and possible finds and
leads to the sign-in here. The "Dashboard" menu link became "Our Night Sky live", and the welcome page warns people inside app web views, where Google blocks sign-in.

**2026-12-28, alerts are private.** `scripts/alert_leads.py` no longer opens GitHub issues or prints lead ids (issues and logs are public). What was
announced is kept in its own Actions cache (`alerts-*`); an alert no channel delivered is retried on the next run. A slow track within 0.6 px/h of the
star drift is now sorted as a star (`rides_with_stars` in `hunter/triage.py`), after CCOR-2 raised one as a lead. Fork pull requests need approval.

**2026-12-28, kept up to date.** The timer now also checks every hour that the scans and the data behind live.ournightsky.us are fresh
(`scripts/freshness.py`, limits in `CHECKS`) and sends a phone alert, at most once a day per item. It runs to 2027-12-31, and a cron line restarts
the chain if it breaks. "What to check next" is color coded (red look now, amber to do, blue software, violet waiting, green clear) and the menu
shows the number of things to do on every page.

**2026-12-28, one list for everything.** `detections.html` is now the dashboard for all three searches: one filterable list (`web/js/items.js`, tested by
`tests/js/items.test.mjs`) with the tabs Needs you, Watching, Reported, Known, Ruled out and All. Planet dips, unproven deep-sky spots, pending comet
follow-ups and filed reports are single cards in it. The time range only trims finished work, so nothing open drops out by age. The view is in the address
(`#watch/planets`). The menu is the same on every page. Planet results come first, with the explanation and the log in tabs. Pictures of held deep-sky
spots are now kept (`pipeline/deep_sky/store.py`), and `deepsky.html#<id>` opens a held spot under "Waiting for proof". The rules for "you" and "watch"
exist twice, in `items.js` and `scripts/next_steps.py` (menu number, live stream): change both.

**2026-12-28, name.** The public name for all three searches is "Sky Hunt"; the sign-in page uses it too.

**2026-12-28, missing deep-sky pictures.** Held leads found before today lost their blink pictures. `pipeline/deep_sky/redraw.py` draws them again from the
exact exposures named in the record (a new scan of the tile may pick other nights and find other spots). Every tile scan does this for up to 8 minutes at
the end until none are missing; the workflow input `redraw` does only that. It stops after two failures in a row (IRSA's ZTF search answered 502 that day).

**2026-12-28, one color code on every page.** Red look now, amber to do, blue pending, violet with the experts, teal with the experts and
endorsed by another comet hunter (added 2026-12-30), green known or all clear, grey ruled out.
`tone()` in `web/js/items.js` picks it, `.tone` in `styles.css` draws it. New lists should use both; Greg wants the colors kept in any redesign.

**2026-12-28, Planet Hunter gate 5.** The four dips under "Waiting" were a pulsing star, a wave, a published double star and a neighbor's eclipse. New: a wave
check that also catches every third pulse, a pixel check that finds which star dips (`pipeline/planets/locate.py`), a lookup in the AAVSO variable star list, and
a missing star size no longer stops the other checks. Details and test numbers: `docs/PLANET_HUNTER.md`.

**2026-12-28, Team up.** Planet leads get a dated proof report that is never changed, and the Planets page has a Team up tab: last look-ups, who to ask,
ready-written e-mails. The old advice to ask on ExoFOP is gone (closed to unpublished finds). `site-data` no longer holds `data/planets` or
`next_steps.json`, and the `planets-run` artifact is deleted after publishing. Details: `docs/PLANET_HUNTER.md`.

**2026-12-28, Planet Hunter gate 6.** The dip in Team up (TIC 49824041) is two stars, measured by Gaia DR4. Every dip that would be kept is now looked up there.

**2026-12-28, Planet Hunter gate 7.** The first lead after gate 6 was already on ExoFOP with a rough period. Community entries on the same star now match within 2% or without a period.

**2026-12-29, faster comet alerts.** Greg wants to be first, and that day's Kracht comet came up as unreported 8 hours after it was filed. (1) `timer.yml` ticks every
20 minutes (was 60); NOAA posts a CCOR frame every 15 minutes, about 13 minutes late. Runs older than 12 h are thinned to about one an hour (`hunter/store.py`)
and `hunt.yml` keeps only the 6 newest data caches. (2) CCOR-2 searches the whole picture and the Kracht and Marsden families; see `docs/CCOR.md`.
(3) Matching: a comet's positions are taken from all runs that saw it, not only the best one, and `same_fall` in `hunter/triage.py` ties a report to a track up to
16 h away or on another camera by checking that the change of speed is the Sun's pull.

**2026-12-30, member levels and admin page (step 1 of paid memberships).** `/admin` opens only for the owner's Google accounts (hashes in `firebase/functions/members.js`).
Two switches, both off at deploy, so nothing changes for members until the owner presses them: *Keep open leads private* (members get no unfiled lead in any file) and
*Free and supporter levels* (new members get pictures, counts and filed reports only; everyone who joined before the first switch-on keeps full access). All rules are in
`firebase/functions/lib/access.js` and are applied on the server. Settings: Firestore `site/config`; log: `admin_log`. Direct Firestore reads of candidates, runs and annotations
are now for reviewers only. Before levels go on: Stripe, and the public `site-data` artifact must stop carrying open leads.

**2026-12-30, Supporter memberships through Stripe (step 2).** Checkout, membership page and webhook live in `firebase/functions/lib/billing.js`; $5 a month or $40 a year.
Closed until `scripts/setup_stripe.sh` has stored the keys in Secret Manager (first a test key, then a live one; no deploy needed). In test mode only the owner can try the
checkout, and test payments open nothing. The Stripe account also serves other projects, so only customers this site created are ever looked at.

**2026-12-30, time-lapses of Greg's own reports.** `python scripts/report_media.py` fetches the original SOHO C2 frames of every report in `web/submitted/reports.json` that has no
`lapse` block yet, writes the picture sheets to `web/submitted/` (also the `-stack` and `-track` pictures if missing) and adds the block: frame times, path, crop, signal after each frame.
The live stream's Comet Time-lapse screen reads it through `stream.json`. **Run it whenever a report is added to the list**, then commit `web/submitted/`. About 1 to 2 minutes a report; C2 only.
It checks the filed positions against `frames` and `first` in the list and stops if they differ. Files stay under the 400 KB CI limit.

**2026-12-30, GitHub Pages copy switched off (Greg said yes).** Repository variable `PUBLISH_PAGES` = `false`, Pages unpublished. The `github-pages` artifact
that `restore_artifact` needs is gone with it, so every publish now compares its archive with the private bucket first and takes a lost one back
(`scripts/heal_from_bucket.sh`).

**2026-12-30, a page for every filed report.** Cards under Reported open `report.html?id=...` (sign-in as on the other pages) instead of the Sungrazer site; the official report is linked at the top.
Viewer with five views of the original frames, zoom, contrast and pointer position, the signal chart, automatic checks (`web/js/lapse.js`), all positions and NASA's original files.
Data: `lapse` (made by `scripts/report_media.py`) and `review` (by hand: `control`, `controls`, `orbit_px`, `notes` as [good | care | none, title, text, link]) in `web/submitted/reports.json`.
`each` is the signal of one frame without a cap; in the sums a frame counts for at most `cap`.

**2026-12-30, cosmic rays in the faint-comet search.** A "LOOK NOW" alert for C2-20261230-0924-0274-0546 owed its last push over the bar to a cosmic ray: 59 sigma
in one frame, clipped to 5, on a path with 1 to 4 sigma elsewhere. A frame with such a speck (`stacked.speck_sigma`) is now left out and the path judged again without it,
in the reversed-motion control too. Replay: the eight C2 comets Greg filed (2026-04-29 to 12-15, two windows each) keep the same lead, score and sigma; the
false one falls from 8.4 to 6.4 and is gone; one other weak lead on 2026-07-26 went as well; CCOR-2 on 2026-12-30 is unchanged.

**2026-12-30, public logs no longer show leads.** Deep-sky and planet runs go to their publish job through the Actions cache instead of a downloadable
artifact, copies to and from the bucket run through `scripts/quiet.sh`, and logs and run summaries give no lead id, star, tile or coordinates
(`tests/test_public_logs.py`).

**2026-12-30, `site-data` is locked.** The artifact is one encrypted file, `site-data.enc` (`scripts/lock_site_data.sh`). The certificate in `config/` can
only lock; the key is in Greg's Claude project (`claude/site-data-key.md`), where the scheduled comet check reads it.

**2026-12-30, follow-up scan, version 2.** The same false lead (C2-20261230-0924-0274-0546) had also passed the follow-up scan, which still counted cosmic rays. Now a frame where the path
crosses one is left out, with the whole streak (everything above 3 sigma joined to a pixel above `stacked.speck_sigma`), and a find under 6 sigma also has to show at least 1.5 sigma in the
hour before or after its own stretch (only with 6 positions or more, and 5 usable frames there with some on each side). Replay on original frames: Greg's eight filed C2 comets pass unchanged (9.2 to 14.0 sigma,
no frame left out), and so do thirteen reported comet tracks of 2026-12-20 to 12-30 in C2, C3, CCOR-1 and CCOR-2 (some are one comet in two cameras; weakest 6.3). The false one falls from 6.5 to 4.7 with 1.2 outside and is rejected. Of the
other eight faint leads one more goes, a C2 one seen in six frames, one of them a cosmic ray. The limits were chosen on these same cases.

**2026-12-30, memberships open.** Stripe runs with a live key of the Our Night Sky account (never the Nagohcreative one) and "Free and supporter levels" is on
(both set by Greg's OK). Members who joined before the switch keep full access. Checked: both live checkout pages show the right price and name; no real payment made.

**2026-12-30, no early members, usage and activity log, sign-up e-mail.** Greg: everyone but support@nagoh.us is on the free level (his second account too, for testing);
only paying or access given on `/admin` opens the rest. `/admin` shows pages opened per member and day (`usage`) and a log of sign-ups, sign-ins, sign-outs, membership changes and
tries to open `/admin` (`activity`), next to his own changes (`admin_log`). Both are deleted after 400 days by Firestore TTL on `expireAt`; no IP addresses are kept.
E-mail to Greg goes out at sign-up and when someone becomes a supporter, once `scripts/setup_email.sh` has stored an app password (secret `ALERT_MAIL`).

**2026-12-30, one menu, one layout, and free pages that show the tool.** Greg asked for a free level that proves the value and the same navigation in every tool.
The menu is Overview, Comets, Planets, Deep sky, with Upgrade / Admin / Account on the right; it and the footer are written into every page by `scripts/shell.py` (CI runs `--check`).
Every tool has the same frame: title and scan light, tabs (Results, extras, Scan log, How it works), work area, one amber main button at the top of an open result.
The server writes `data-level` (out, free, full, admin) on `<body>`; `data-for` shows a part to some levels only. Data is still cut on the server.
Free members get `free.html`, `free-planets.html` and `free-deepsky.html` (demos in `js/demo.js`: a real reported comet, planet or impostor, find the moving dot) and may open the report pages,
where positions are not shown. That is page layout, not a lock: `submitted/reports.json` is public, like the official reports. The `support.js` popup is gone; the coffee link is in the footer.

**2026-12-31, swapped rows in a Sungrazer report.** `report_bb_20261230175550` lists 20:12 before 20:00. The parser took every step back in time for midnight and put the other seven positions
on the next day, so the reported Kracht comet C2-20261230-1824-0714-0333 stayed "new". Now only a step back of more than 6 hours is a new day, and rows are put in time order
(`frame_times` in `hunter/catalog/sungrazer.py`, used by the live check and by both late matchers). Replay on the 1,317 tracks and 100 newest reports of that evening: that one track changes, nothing else.

**2026-12-31, closing an alert by hand.** `config/cleared_comets.json` lists comet alerts a person has checked and closed (by the SHA-256 of the id, because the
repository is public). `clear_checked()` in `hunter/triage.py` takes them off the work list, the menu number and the phone alerts and shows them under Ruled out with the reason.

**2026-12-31, endorsements every hour.** `report_status.yml` (started by the timer) reads the Sungrazer page of every filed report with `scripts/report_status.py`, commits new
endorser names to `web/submitted/reports.json`, deploys, and tells Greg's phone. Confirmations, retractions and new reports stay with the daily check at 9:39 PM Eastern.

**2026-12-31, second camera.** NOAA runs two coronagraphs, CCOR-1 on GOES-19 and CCOR-2 on SOLAR-1. `hunter/twocam.py` takes the path of a stacked CCOR find and adds up the light along it in the
other camera. The header pointing of the two disagrees by several report pixels, so the background stars in pictures of the same minute give the shift first. The path counts as seen at 4 sigma or more
when none of up to 200 parallel paths 9 to 45 px beside it, searched the same way, is as bright. A find that is seen goes on the work list, also from the watch list or after a failed follow-up. **"Not seen"
never counts against a find**: many reported comets are too faint for it or out of view. Results are kept in `data/second_camera.json`. An alert closed by hand stays closed.
Measured on original frames: 13 reports of CCOR comets of Dec 7 to 30 are seen, about half of those with a usable view (several reports are of the same comet); of 66 chance paths with a usable view none is
seen; in simulated noise 2 of 1,000 pass. Limits: the rule was set while looking at one of these comets, so this is not a blind test. SOHO C2 and C3 finds are not checked.

**2026-12-31, archive search.** `archive_search.yml` (manual) runs the C2 sweep, both the normal detector and the stacked family search, over months or years: 15 days per machine
(`scripts/archive_chunk.py`), at most 6 machines at once, on free standard runners. Logs show counts only; each share leaves one locked artifact (`archive-<first day>`, 30 days). It never touches
the site. Before a find is filed: check it by hand, and look for it in the Sungrazer reports and in the SOHO group's messages of its own date.

**2026-12-31, known-comet check.** `scripts/check_find.py` compares a C2 path with every confirmed comet of those image dates (any confirmation year), NRL's measured positions and all filed
reports. Made after a find of January 4, 2012 was filed that was SOHO-3785, confirmed in 2019. SOHO has no C2 pictures from about May 3 to 10, 2012.

**2027-01-01, weekly accuracy check and thin windows.** A camera with too few frames in the 8-hour injection window is marked insufficient data and does not fail the job; if every camera is thin the run is marked and does not pass as green. Injected sample raised from 6 to 20 per SNR (10 trials) so one miss cannot flip the 60% bright-comet gate. Frame floor defaults to 24 for the 8-hour window and is configurable with `--min-frames`.

- 2027-01-01: README, FIREBASE.md and firebase/.firebaserc now describe the live Firebase Hosting site (Pages off since 2026-12-30); default project is nagoh-comethunter.

**2027-01-01, breaking news.** `report_status.py` also writes `endorsed_at`, the time a new endorser was first seen. Until midnight Eastern that day the two Overview pages show the report
in a Breaking news block (`web/js/breaking.js`, rule in `breaking()` of `web/js/items.js`); after that it is an ordinary report again. The same field is in `reports` of `data/public/stream.json`
for the live stream. Always "possible comet": an endorsement is another hunter's opinion, not a confirmation.

**2027-01-01, both NOAA cameras in one search.** `hunter/joint.py` turns CCOR-1's star-free full-size pictures into CCOR-2's pixels (pointing difference fitted on about 3,000 star matches:
cubic over the picture, quadratic in time, 0.4 full-size px left over) and adds them to CCOR-2's picture of the same minute; then the family and any-path searches run on the sum. It runs beside the
single searches, in every second run. Bar 7.0 sigma with at least 3 from each camera; a find waits until a scan with frames an hour newer has it again. Such finds carry `joint` and are not judged by
`followup.py` or `twocam.py`: one camera alone is too weak by design, and "the other camera shows it too" would be circular. Test, 89 windows of 8 h, 2026-12-11 to 2027-01-01: three reported comets
above the bar only together (5.9 to 7.4, 6.5 to 7.4, 6.0 to 7.1), no comet lost, one false find (7.6, gone three hours later). The bar was chosen after seeing that test. It does not help when a comet is in one camera only.

**2027-01-02, open leads stay private.** Public `stream.json`, `planets.json` and `data/public/img/` now carry only counts and generic wording for anything not yet filed. A missing *Keep open leads private* setting holds leads for the owner only.

**2027-01-01, no more lost planet results.** The hunt, sweep, planet and deep-sky jobs wait for one lock, `site`. GitHub kept a single waiting job, so a hunt starting every 20 minutes could cancel
a planet or deep-sky result that was waiting to be published (planet runs of Dec 30, Dec 31 and Jan 1). All four now have `queue: max`: each job waits its turn. Tried first on a throwaway branch with four
jobs on one lock: the old setting cancelled two, the new one none. The comet page also said "sunward" for every find of the faint search; it now says which way the find moves.

**2027-01-01, scans that hang.** Three hunts stopped while fetching the C2 pictures, with no message, until the 40-minute limit ended them. A download only had a limit on the silence between two
bytes, and every picture was tried five times, so a server that answers very slowly could hold a scan for hours. Now a whole answer may take 90 seconds, and a server that has cost a hunt 240 seconds in failed
requests is not asked again in that run: kept copies serve where there are any, and the other cameras go on. Slow answers are written to the log. The Detect step ends after 20 minutes, the job after 35.
Tried with the real hunt and a picture server that drips: the old code was still waiting after 7 minutes, the new one gave the server up after 282 seconds and scanned CCOR-2. That NASA's server
stalled in the three hunts is inferred; their logs say nothing.

- 2027-01-02: Added Greg's six archival C2 reports of 2017-01-06/07, 2017-04-29, 2018-06-19, 2018-09-14 and 2018-12-11 to `web/submitted/reports.json`, with time-lapse pictures.
- 2027-01-02: BRIGHT COMET alert in `scripts/alert_leads.py` (ntfy priority 5, repeats at most every 30 min, up to 3 times) for unreported ordinary-detector tracks with median single-frame SNR ≥ 20 that passed follow-up; stacked finds and catalog matches stay quiet.
