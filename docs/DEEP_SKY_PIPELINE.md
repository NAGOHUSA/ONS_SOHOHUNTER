# Deep-Sky Blink & Outer-System Anomaly Scanner

A second section of `comets.ournightsky.us` (`/deepsky.html`), separate from the SOHO LASCO hunter.
A scheduled job walks the sky in small tiles, pulls every useful epoch of the same patch of sky from
public survey archives, puts them on one WCS grid, matches their photometry, subtracts what does not
change, links what moves, vets every survivor against star catalogues and JPL, and publishes a ranked
**Discovery Candidate Registry** with a blink strip per candidate.

```
pipeline/deep_sky/
  adapters/base.py            HTTP client (per-host pacing, Retry-After, back-off, budget, cache), data classes
  adapters/irsa_neowise.py    WISE 2010 + NEOWISE 2013-2024 single exposures, W1 + W2      (IRSA IBE)
  adapters/irsa_ztf.py        ZTF science images, zg / zr / zi, 2018 ->                     (IRSA IBE)
  adapters/mast_panstarrs.py  Pan-STARRS1 3pi single-epoch warps, grizy, 2009-2014          (STScI MAST)
  adapters/noirlab_legacy.py  Legacy Surveys / unWISE deep coadds (static reference, context JPEGs)
  catalogs.py                 Gaia DR3, AllWISE, CatWISE2020 through IRSA TAP
  vetting.py                  grid, reprojection, normalisation, masks, differencing, detection,
                              tracklet linking, catalogue + JPL SB-Ident / Horizons / SBDB vetting, score
  tiles.py                    deterministic sky tiling, scan priority, scan cursor (file or Firestore)
  store.py                    blink strips (WebP), registry merge/prune, Firestore + Cloud Storage mirror
  run_tile_scan.py            batch worker: scan | merge | all
  config.py                   every threshold
web/deepsky.html, web/js/deepsky.js, web/js/deepsky-report.js     the workbench (no build step)
.github/workflows/deep_sky_tile_scan.yml                           schedule + publish
firebase/firestore.rules                                           deep_sky_candidates, scan_cursors
tests/test_deep_sky.py, tests/js/deepsky-report.test.mjs           offline tests (CI)
```

Run locally:

```bash
pip install -r requirements-deepsky.txt
python -m pipeline.deep_sky.run_tile_scan all --tiles 2                       # next 2 tiles from the cursor
python -m pipeline.deep_sky.run_tile_scan all --at 133.79,-7.245 --archives NEOWISE   # one tile by position
cp -r web _site && mkdir -p _site/data && cp -r data/deepsky _site/data/ && python -m http.server -d _site
```

---

## 1. Survey archive APIs (all public, unauthenticated)

| Archive | Search | Cutout | Notes |
|---|---|---|---|
| **WISE / NEOWISE** (IRSA IBE) | `https://irsa.ipac.caltech.edu/ibe/search/wise/neowiser/p1bm_frm?POS=ra,dec&ct=csv` and `.../wise/allsky/4band_p1bm_frm?...` (2010) | `https://irsa.ipac.caltech.edu/ibe/data/wise/<dataset>/<scangrp>/<scan_id>/<frame:03d>/<scan_id><frame:03d>-w<1\|2>-int-1b.fits?center=ra,dec&size=<N>arcsec&gzip=false` | 2.75″/px, FWHM 6.1″ / 6.4″, MAGZP (Vega) per frame. Rows filtered on `qual_frame >= 5`, `moon_sep >= 12°`, `saa_sep >= 5°`. A frame is used only with both W1 and W2 (simultaneous: colour). |
| **ZTF** (IRSA IBE) | `https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci?POS=ra,dec&ct=csv&COLUMNS=field,ccdid,qid,filtercode,filefracday,imgtypecode,obsjd,maglimit,seeing,infobits` | `https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/<yyyy>/<mmdd>/<fracday>/ztf_<filefracday>_<field:06d>_<filter>_c<ccd:02d>_<imgtype>_q<qid>_sciimg.fits?center=ra,dec&size=<N>arcsec&gzip=false` | 1.01″/px, `SEEING`, `MAGZP`, `SATURATE` in the header. `infobits == 0`, seeing ≤ 3.2″. Cutouts take 5–10 s each on the server, so ≤ 12 per tile, fetched 4 at a time. Dec > −31°. |
| **Pan-STARRS1** (MAST) | `https://ps1images.stsci.edu/cgi-bin/ps1filenames.py?ra=..&dec=..&filters=grizy&type=warp` | `https://ps1images.stsci.edu/cgi-bin/fitscut.cgi?red=<filename>&format=fits&x=ra&y=dec&wcs=1&size=<native px>&output_size=<px>` | Warps are single epochs. **`wcs=1` is required**, otherwise x/y are skycell pixels. `output_size` rebins 0.25″ → 1″/px and rescales the WCS correctly. The human page `ps1cutouts` is built on these two services. Dec > −30.5°. |
| **Legacy Surveys** (NOIRLab/LBNL viewer) | – | `https://www.legacysurvey.org/viewer/fits-cutout?ra=..&dec=..&layer=ls-dr10\|ls-dr9\|unwise-neo7&pixscale=..&size=..&bands=grz\|12`, `.../jpeg-cutout?...` | Deep multi-year **coadds**: no epochs, so not blinked. Used for context thumbnails; the adapter can also return a deep static reference on any grid. |
| **TESS FFIs** (`s3://stpubdata/tess/public/ffi/`) | – | – | **Not implemented.** A sector FFI is 2048² px per camera-CCD and 21″/px; shift-and-stack over a sector does not fit the 30-minute, few-tile budget of this job and needs a different (per-sector, not per-tile) design. Listed here so the gap is explicit. |
| Gaia DR3, AllWISE, CatWISE2020 (IRSA TAP) | `https://irsa.ipac.caltech.edu/TAP/sync?QUERY=<ADQL>&FORMAT=csv` on `gaia_dr3_source`, `allwise_p3as_psd`, `catwise_2020` | – | One cone per tile (radius = tile half-diagonal + margin). Gaia pm in mas/yr at J2016.0; CatWISE pm in ″/yr at MJD 57170. |
| JPL SB-Ident | `https://ssd-api.jpl.nasa.gov/sb_ident.api?mpc-code=..&obs-time=<JD>&fov-ra-center=..&fov-dec-center=..&fov-ra-hwidth=..&fov-dec-hwidth=..&two-pass=true&suppress-first-pass=true` | – | Known small bodies in a field at an instant. **1–3 minutes per call**, so one call per (archive, visit, tile), at most `jpl_budget` (4) per run. WISE (C51) is not in the service's observatory list: geocentric with a 60″ tolerance. |
| JPL Horizons | `https://ssd.jpl.nasa.gov/api/horizons.api` | – | Planet positions (only when astropy's built-in ephemeris puts one within 1°) and WISE's geocentric position (target −163, VECTORS) for MPC/ADES satellite lines. |
| JPL SBDB | `https://ssd-api.jpl.nasa.gov/sbdb.api?sstr=<designation>&phys-par=true` | – | Orbit class, H, NEO/PHA flags of a matched body. |

**Politeness** (`adapters/base.py`): one shared client per run; ≥ 0.35 s between requests to IRSA and
MAST, 0.5 s to the Legacy viewer, 1 s to JPL; on 429/503 the `Retry-After` header is honoured and the
host gets an extra delay that decays on success; other failures back off 2, 4, 8, 16 s (±30 % jitter);
4xx other than 429 are not retried; a hard budget of 2,500 requests per run; the User-Agent names the
project (add a contact through the `DEEPSKY_CONTACT` repository variable). Typical tile: 100–140
requests, 20–40 MB.

---

## 2. Alignment and photometric normalisation

**Common grid.** Per archive and tile, a gnomonic (TAN) projection centred on the tile centre
(α₀, δ₀) at the archive's scale *s* (2.75″ WISE, 1″ ZTF/PS1), north up, east left:

```
CD = [[-s, 0], [0, s]],   CRPIX = ((n+1)/2, (n+1)/2),   n = round((tile + 2·margin) / s)
ξ = -(x - c)·s,  η = (y - c)·s,  c = (n-1)/2   (0-based pixels)
α = α₀ + atan2(ξ, cosδ₀ - η sinδ₀),   δ = atan2(sinδ₀ + η cosδ₀, √(ξ² + (cosδ₀ - η sinδ₀)²))
```

**Reprojection.** The sky coordinates of every grid pixel are pushed through each cutout's *full*
WCS (`all_world2pix`: WISE SIN-SIP, ZTF TPV, PS1 TAN) and the image is sampled bilinearly
(`scipy.ndimage.map_coordinates`). A coverage map is resampled the same way; grid pixels touching a
missing input pixel are NaN. Cutouts with < 50 % coverage are dropped. Checked on real NEOWISE data:
Gaia stars land within 0.0–0.2 px of their predicted positions on the grid in every epoch.

**Background and zero point.** Background = sigma-clipped median (3 × 3σ MAD iterations), noise = MAD.
Each frame is scaled to a common zero point ZP0 = 25:

```
f_norm = (f - bkg) · 10^(-0.4 (ZP - 25))
ZP = median_k( m_cat,k + 2.5 log10 F_ap,k )      catalogue stars, aperture r = 1.5 FWHM, 0.5-mag clip
     W1/W2 frames:  AllWISE w1mpro / w2mpro, 8.5 < m < 14.5   (Vega, exact band)
     optical frames: Gaia G, 14 < G < 19                      (approximate: colour terms ~0.1-0.3 mag)
fallback: header ZP + 2.5 log10((s_grid / s_input)²)          (pixel-area change of the resampling)
```

Because every epoch of a band is calibrated on the same stars, stars cancel in differences even where
the absolute calibration is approximate. Magnitudes of candidates are reported on this scale (Vega for
W1/W2; Gaia-G-tied for optical, labelled approximate).

**Frames and visits.** Exposures taken at the same instant (WISE W1+W2) form one *frame*; the sum is the
detection image, the bands stay separate for photometry. Frames closer than 1.5 d (WISE: 3 d) form a
*visit*. Each visit is coadded (median for ≥ 3 frames, minimum of two for 2 frames, which also rejects a
cosmic ray), and an epoch pixel is kept where at least half of the visit's frames cover it.

**Template and difference.** For epoch *k*, the template is the median of the other epochs in the same
filter(s) when there are at least two, otherwise of all other epochs (leave-one-out, so the object is
never in its own template). `D_k = E_k − T_k`.

**PSF matching.** Each frame's FWHM is measured from catalogue stars (W1 9.5–13, or G 14.5–17;
background-subtracted second moments, corrected for window truncation). Every frame is convolved with a
Gaussian of σ = √(FWHM_t² − FWHM_i²)/2.3548 to the common FWHM_t = min(worst frame, 1.6 × median);
frames worse than that are dropped. Without this a bad-seeing night minus a good-seeing template rings
every star.

**High-pass.** Each difference image has a block-median background (blocks ≈ 10 FWHM, 3×3 median,
bilinear) removed before detection, so moonlight gradients and thin cloud cannot pose as sources.

**Masks.** Saturated cores (≥ 0.8 × `SATURATE`, or a flat top in the highest 0.01 % when there is no
keyword) dilated by 3 FWHM, plus bleed trails along the **input detector's** columns (± 36 FWHM),
both built in the input pixel frame and resampled with nearest neighbour; halos and diffraction spikes
of bright catalogue stars (G < 14: circle r = 8″·10^(−0.2(G−14)), spikes 3r long along N–S and E–W;
W1 < 9.5: circle r = 25″·10^(−0.2(W1−9.5))); edges (1.5 FWHM).

---

## 3. Detection, artifact rejection and linking

**Detection.** `D_k` is filtered with a Gaussian of the PSF width, divided by the robust noise of the
filtered map, and local maxima ≥ 5σ outside the masks are measured: centroid, aperture flux, second-moment
width and elongation.

**Rejection before linking.**

| Artifact | Test |
|---|---|
| Static-source residual (PSF, interpolation, colour) | difference flux < 25 % of the template flux in the same aperture |
| Cosmic ray / hot pixel | width < 0.6 × the width measured the same way on the PSF; median/min coadds remove one-frame hits |
| Bleed trail, diffraction spike | masked (above), elongation > 2.2 flagged |
| Satellite trail, ghost, galaxy residual | width > 1.8 × PSF flagged; brightness gate during linking |

**Linear linking** (`vetting.link`). Detections from different epochs (or frames) are paired; each pair
whose rate lies inside the search window predicts the position in every other epoch/frame; the nearest
detection within the tolerance is taken (k-d tree). A tracklet must:

* cover ≥ *k* distinct epochs (inter-visit: 3, or 4 when ≥ 5 epochs exist; intra-visit: 3, WISE 4),
* pass a least-squares fit `x(t) = x₀ + vₓt`, `y(t) = y₀ + v_yt` with every residual ≤ tol after one refit,
  `tol = max(1.5 px, 0.45 FWHM + σ_floor)`,
* keep its brightness: |m − median| ≤ max(0.8, 3σ_m + 0.3) per point,
* move by at least max(1.5 px, 0.6 FWHM) (inter) / 0.75 FWHM (intra) over its span.

Duplicates sharing ≥ 2 detections are resolved in favour of more points, then smaller RMS.

**Search windows (motion regimes).**

| Regime (UI) | Search | Rates | Baseline | Typical objects |
|---|---|---|---|---|
| Slow / Outer-System | inter-visit, per-visit coadds | 0 – 15 ″/yr (fastest known star ≈ 10 ″/yr) | WISE 2010–2024 (14 yr), PS1 2009–2014, ZTF 2018– | brown dwarfs, nearby / high-velocity stars |
| Slow / Outer-System | intra-visit, single frames | < 1 ″/h | WISE ~1 day, ZTF/PS1 ~1 h | distant solar-system bodies seen by WISE (reflex parallax ≈ 148″/h ÷ d[AU]) |
| Fast / Near-Earth | intra-visit, single frames | 1 – 300 ″/h | WISE ~1 day, ZTF/PS1 ~1 h | main belt (≈ 30″/h), NEAs |
| Stationary Transient | single-epoch difference | 0 | – | flares, novae, variables, slow asteroids near a stationary point; ≥ 7σ, in ≥ half of that visit's frames, S/N ≥ 3 in at least one band, and ≤ 5 per epoch per tile (more = bad subtraction, all dropped) |

A solar-system body cannot stay inside a 9′ tile from one visit to the next (months apart), so
inter-visit tracklets are never sent to JPL; they are checked against proper-motion catalogues.

**Chance alignments.** With *N* detections per epoch on an *n*×*n* grid, the expected number of noise
triplets is ≈ P · E · N π tol² / n², with P seed pairs and E prediction epochs. For WISE (N ≈ 5,
n ≈ 229, tol = 1.5 px, 6 epochs) that is ~1 per tile for 3-point tracklets and ~10⁻³ for 4-point ones,
which is why 4 points are required once 5 epochs exist. Measured on real data (WISE 0855 tile): two
3-point noise tracklets before the change, none after.

---

## 4. Vetting and classification

| Class | Rule |
|---|---|
| `KNOWN_HIGH_PM_STAR` | inter-visit tracklet; a CatWISE2020 or Gaia DR3 source, propagated to each epoch, within max(2″, ½ FWHM) at ≥ 60 % of the epochs and |Δμ| ≤ max(0.35″/yr, 35 %) |
| `KNOWN_SOLAR_SYSTEM_BODY` | intra-visit tracklet or stationary transient near the ecliptic (|β| ≤ 25°): a JPL SB-Ident body within 20″ (ground) / 60″ (geocentric, WISE) and, for tracklets, a rate within max(5″/h, 50 %); or a planet within 60″ by Horizons. Designation stored; SBDB adds orbit class, H, NEO/PHA. |
| `KNOWN_VARIABLE` | stationary transient on a Gaia (optical) / AllWISE (W1/W2) source whose flux changed by ≥ 25 % in the same band. Smaller changes are subtraction residuals and are not registered. |
| `ARTIFACT_SUSPECT` | narrower than the PSF, or score < 30 |
| `UNCATALOGED_CANDIDATE` | everything else, **and** it passes the proof gate below |

A lone spot in a ZTF frame that ZTF's own alert pipeline reported the same night (ALeRCE broker) is real and already
recorded: it becomes `KNOWN_VARIABLE` with its ZTF name. No alert proves nothing, since many real asteroids raised none.

**Proof gate** (`confirm.py`, added 2026-12-27). An uncataloged lead reaches the registry, the site and the alerts only
with at least 4 detections, at 3 or more separate places (>= half a star's width apart along the fitted path, so a pair
of exposures a minute apart counts once), measurable in >= 60 % of the frames, star-shaped, on one line, within 1.5 mag
in one filter, the JPL check completed, and no known body within 60" on the same course. A lone spot on one night never
passes. A person can overrule it by marking the lead confirmed or for follow-up.
Leads that fail go to `held.json` with the reason. A skipped JPL check is retried at the start of the next runs
(`recheck_max`, `recheck_minutes`). The publish step applies the gate to old leads too.

What it costs, measured by pretending JPL did not know the 42 asteroids found by their motion: 22 would be shown (22 of
the 28 with four or more detections). To make up for that, the main ZTF night is now chosen, and its 5 exposures picked,
for separate times (>= 10 min apart) instead of depth alone: 28 of 29 checked tiles can prove motion, 13 before.

Every check that ran is written to the candidate's `vetting_log` (shown as the **exclusion log** in the
workbench), including checks that could not run (budget or service failure): "unmatched" always means
"not matched by the checks listed", never "new".

**Score (0–100)**, shown bar by bar:

| Component | Max | |
|---|---|---|
| Signal | 25 | median S/N, 5σ → 0, 15σ → 25 |
| Epochs / points | 20 | 8 at the minimum, +4 per extra point |
| Path fit | 20 | 1 − RMS / tol |
| PSF & flux | 15 | width ratio near 1, brightness scatter beyond noise |
| Clean field | 10 | 1 − masked fraction |
| Physics | 10 | inter: ≤ 6″/yr (10), red W1−W2 ≥ 0.8 (cold brown dwarf); intra: motion direction within 60° of the ecliptic |

Each warning flag multiplies the score by 0.85. The score ranks leads; it is not a probability.

---

## 5. Sky tiling, priority and the scan cursor

Tiles: declination bands of 0.15° (9′), each split into ⌈360 cos δ / 0.15⌉ RA bricks: **1,833,708
tiles**, 0.0225 sq deg each. Id `t150-<band:04d>-<brick:04d>`. Cutouts add a 45″ margin.

Order: tier 0 |β| ≤ 5°, |b| ≥ 20° → tier 1 |b| ≥ 50° → tier 2 |β| ≤ 15°, |b| ≥ 15° → tier 3 |b| ≥ 25° →
tier 4 |b| ≥ 10° → tier 5 plane; inside a tier, a golden-ratio sequence so consecutive runs are spread
over the sky.

Cursor document (Firestore `scan_cursors/deep_sky_blink`, or `data/deepsky/cursor.json`):

```json
{ "current_tile_id": "t150-0485-1445", "ra_deg": 226.94, "dec_deg": -17.175, "next_index": 2,
  "tiles_done": 2, "area_sq_deg": 0.045, "epoch_windows_checked": 30, "last_run_at": "2026-12-10T03:41:00Z",
  "status": "idle", "tile_deg": 0.15, "order_version": 1,
  "retry": [], "lease": null }
```

`claim(N)` (a Firestore transaction when a project is configured) takes retried positions first, then
`next_index … next_index+N−1`, and sets a one-hour lease; a second worker sees the lease and exits.
`finish()` adds the area, moves failed or unfinished tiles to `retry`, and clears the lease.
Throughput: 4 tiles every 3 hours ≈ 32 tiles ≈ 0.7 sq deg per day. The whole sky is not the goal;
the priority order is.

---

## 6. Storage schema

**Static (served from GitHub Pages; never committed):** `data/deepsky/`

| File | Content |
|---|---|
| `status.json` | cursor fields, last run (tiles, requests, MB, errors), registry counts by class, archives, `schedule.cron` / `schedule.next_run`, published size |
| `registry.json` | `{generated_at, count, candidates[]}`; keeps the best 600 uncataloged, 300 most recent known, 100 artifacts, and anything a person reviewed |
| `tiles.json` | last 400 tiles: per archive frames, epochs, log lines, errors |
| `strips/<id>.webp` | two rows × up to 10 cells: aligned epochs (asinh stretch shared by the row) over differences (±6σ); north up, east left |

**Candidate record** (`registry.json` and Firestore `deep_sky_candidates/{id}.auto`):

```
id                 ds-<archive>-<sha1(archive|kind|ra|dec|mjd)[:10]>   (stable across re-scans)
kind               inter | intra | transient
regime             slow | fast | stationary
class, score, breakdown{signal,points,path_fit,psf_consistency,environment,physics}, flags[]
archive, bands[], obs_code (C51 | I41 | F51), ecliptic_lat
motion             {unit: arcsec/yr|arcsec/h, mu_ra (cos δ included), mu_dec, rate, pa, fit_rms_arcsec, pa_from_ecliptic}
colour             {"W1-W2": ..} or {"g-r": ..}
match              {designation, catalog, sep_arcsec | catalog_pm, pm_diff, V, rate, sbdb{orbit_class,H,neo,pha}}
epochs[]           {mjd, iso, ra, dec, x, y, snr, fwhm_px, elong, mags{band | band_limit}, band, obs_code,
                    sigma_arcsec, frames_detected?, sc_pos_km? (WISE, geocentric, Horizons)}
vetting_log[]      every check, in words
strip              {file | url, cell, gap, n, scale, crop[x0,y0,size], grid{ra0,dec0,pixscale,n},
                    crosshair[x,y], cells[{mjd, iso, band, det[x,y]|null}]}
fits_headers[]     per epoch: DATE-OBS/MJD, EXPTIME, MAGZP/FPA.ZP, SEEING, CTYPE, SATURATE, ...
context_jpeg       Legacy Surveys / unWISE thumbnail URL
tile{id,ra,dec}, registered_at, first_registered, pipeline_version
review             {status: unreviewed|followup|submitted|known|artifact, note, by, byName, at}
```

**Firestore** (optional, Spark plan is enough): `deep_sky_candidates/{id}` = `{auto, archive, class,
score, regime, registeredAt, updatedAt, review}` (artifacts not written: ≤ ~20 writes/run);
`scan_cursors/deep_sky_blink`. Rules: public `get`, `list` capped at 100; only reviewers may change
`review`, nothing else; the pipeline writes with its service account.

**Cloud Storage** (optional, needs the Blaze plan): `gs://<DEEPSKY_BUCKET>/deep_sky/strips/<id>.webp`
(immutable, 1-year cache) and `deep_sky/headers/<id>.json`. When set, `strip.url` points there.
Without it, strips are served from Pages. Nothing binary ever enters git (CI enforces it).

---

## 7. Schedule and configuration

`.github/workflows/deep_sky_tile_scan.yml`, cron `41 */3 * * *`:

* `scan` (≤ 45 min, `--max-minutes 32`): restores the newest `data/` cache read-only, claims tiles,
  writes `_deepsky_run/` (run.json + strips) as an artifact. Not under the site lock.
* `publish` (≤ 15 min, `concurrency: site`, shared with Hunt and Archive sweep): restores `data/`,
  merges the run, mirrors to Firebase if configured, deploys Pages, saves the cache.
* The whole workflow is in `concurrency: deep-sky`, so the file cursor never hands out a tile twice.
* Manual run: Actions → Deep-sky tile scan → tiles / one position / archives.

Repository variables (all optional): `FIREBASE_PROJECT_ID`, `GCP_WORKLOAD_IDENTITY_PROVIDER`,
`GCP_SERVICE_ACCOUNT` (same as the SOHO hunter), `DEEPSKY_BUCKET`, `DEEPSKY_CONTACT`. Secret
`ALERT_WEBHOOK_URL` pings Slack/Discord for uncataloged candidates scoring ≥ 70.

---

## 8. The workbench (`/deepsky.html`)

Static page, same stack as the SOHO workbench (ES modules, no build step; the requested
`DeepSkyDiscoveryWorkbench.jsx` was written as `web/js/deepsky.js` because the site has no React/JSX
toolchain and a `.jsx` file would never run there).

* **Telemetry bar**: sky area scanned (sq deg and % of sky), tiles, current brick (id, RA/Dec),
  epoch windows checked, archives, countdown to the next scheduled run; status pill from `last_run_at`.
* **Ranked registry**: filters for archive, motion regime, minimum score, review status
  (Unreviewed · High-Priority Follow-Up · Submitted to MPC/Backyard Worlds · Known Body · Artifact).
* **Blink comparator**: auto-blink / step / scrub, epochs or differences, WCS crosshair at the same sky
  position in every epoch, detection rings, motion vector, 10″ scale and compass, live RA/Dec under the
  pointer (TAN inverse of the pipeline grid), S/N and per-band magnitudes (or limits) per epoch.
* **Exclusion log**, astrometry table, links (Legacy viewer, SIMBAD, IRSA Finder Chart, WiseView,
  MPChecker).
* **Reports**: MPC 80-column (with the `S`/`s` satellite lines for WISE) and ADES PSV for solar-system
  motion; a proper-motion summary for slow movers (Backyard Worlds / stellar follow-up). Column layout is
  unit-tested. Check with the MPC's own validation before submitting.
* Review status: stored in the browser; also in Firestore for signed-in reviewers.

---

## 9. Validation (2026-12-10, real archive data)

| Test | Result |
|---|---|
| WISE 0855−0714 (Y dwarf, 8.1″/yr), tile `t150-0551-0884`, NEOWISE + WISE 2010, 6 epochs / 14 yr | found as a 5-epoch inter-visit tracklet: μ = (−8.18, +0.66) ″/yr vs CatWISE (−8.02, +1.04); W2 13.8–14.2 (published ≈ 13.9), W1 mostly an upper limit; W1−W2 ≈ 3; classified `KNOWN_HIGH_PM_STAR` (CatWISE J085507.96−071439.3). Only candidate in the tile after the chance-alignment fix. 82 cutouts, 92 s. |
| First two tiles of the scan order (`t150-0576-1246` RA 187.29 Dec −3.53, `t150-0485-1445` RA 226.94 Dec −17.18; ecliptic tier), all three archives | 2 candidates, both real and both identified: **10900 Folkner (1997 WF21)** as a 4-frame ZTF same-night tracklet (39.4″/h vs JPL 39.4″/h, matched at 0.3″) and **4671 Drtikol (1988 AK1)** as a one-night ZTF transient (matched at 2.4″). 0 false uncataloged candidates. Before PSF matching, high-pass background and the bad-epoch rule the same tiles gave 121 and 61 false transients. |
| Astrometry of the Folkner tracklet vs JPL Horizons (I41) | 0.17″, 0.12″, 0.25″, 0.28″ (quoted σ 0.15″) |
| Grid registration, same tile | Gaia stars within 0.0–0.2 px of prediction in every epoch |
| Synthetic scene (5 visits, rotated/shifted WCS per frame, 40 stars, cosmic ray, a 2″/yr mover, a 39″/h mover) | exactly the two movers recovered (μ to 0.05″/yr; rate to 1″/h); no star residuals, no cosmic ray |
| PS1 cutout geometry | `wcs=1` required; with it 80 % coverage on the requested position, without it the wrong part of the skycell |
| MPC 80-column / ADES formatting | every field position asserted in `tests/js/deepsky-report.test.mjs` |

## 10. Limits

* Faint limits are the archives' single-epoch limits (WISE single exposure W2 ≈ 15.5, ZTF ≈ 20.5,
  PS1 warp ≈ 21–22); coadding a visit helps for slow movers only.
* Slow movers faster than tile/baseline (≳ 30″/yr across a 9′ tile for a decade) leave the tile.
* Intra-visit linking needs ≥ 3 frames in one visit: ZTF nights usually have 2, so ZTF contributes
  mostly proper motions and transients; PS1 quads and WISE days carry the fast-mover search.
* Optical magnitudes are tied to Gaia G without colour terms (≈ 0.1–0.3 mag).
* JPL SB-Ident is slow; with more candidates than `jpl_budget` the rest are flagged "not run" and
  stay ranked lower until checked.
* No TESS FFI search (see §1).
