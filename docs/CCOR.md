# NOAA CCOR-1 and CCOR-2

Added 2026-12-12. Two more coronagraphs run through the same pipeline as LASCO C2/C3 and
appear as tabs on the site.

| | CCOR-1 | CCOR-2 |
|---|---|---|
| Spacecraft | GOES-19 (geostationary) | SOLAR-1 / SWFO-L1 (Sun-Earth L1) |
| Field used | 5-20 R☉ | 6.4 R☉ to the corners (~26 R☉) |
| Plate scale (pipeline frame) | 38.66″/px | 48.55″/px |
| Cadence, delay | 15 min, ~15 min | 15 min, ~15 min |
| Sungrazer camera name | `CCOR1` | `CCOR2` |
| Report pixel frame | 2048x1920, upper left | 2048x1920, upper left |
| JPL Horizons observer | `500@-160133` | `500@-231` |

## Data source

`https://services.swpc.noaa.gov/products/ccor{1,2}/fits/`: calibrated 2048x1920 float FITS,
8.6 MB each, kept for about 3.5 weeks. Each file is reduced once on download to a 1024x960
array (2x2 binned, ~3 MB) plus a JSON copy of its pointing, and the FITS is deleted
(`hunter/sources/ccor_swpc.py`). The reduced frames ride in the Actions cache, so a 4-hourly run
downloads ~16 new frames per camera (~275 MB in total), not the whole window.

NOAA's 8-bit JPEG2000 quick-looks were tried first and rejected: they are background-subtracted
and clipped at zero, and on the same window the detector found 331 stars per frame in them
against 1,401 in the FITS.

## Geometry

There is no Sun marker on these images. Everything comes from the header of each frame:

* **Sun centre**: helioprojective (0,0) through the header WCS.
* **Roll**: the images are celestial-north-up (CCOR-1) or close to it; the pipeline works
  ecliptic-north-up, and the angle between the two swings ±23.4° through the year. It is
  computed per frame.
* **Lens**: the header's ZPN polynomial (differs from a tangent plane by ~3 px at the edge).
* **Sun's position on the sky**: from the spacecraft position in the header (`HAE*_OBS`).
  Those longitudes are J2000, settled by where the stars fall: with J2000, theta Oph, xi Oph,
  44 Oph, 51 Oph, omicron Oph, 24 Oph and 26 Oph land within 2 px on a real CCOR-1 frame; with
  ecliptic-of-date they miss by ~35 px.
* **Pixel frame**: the 1024x960 frame is padded with 32 blank rows above and below so every
  camera is 1024x1024 in the viewer. Report positions are converted back:
  `report = (x * 2, (y - 32) * 2)`. The site does this wherever it shows or sends positions.

## Camera-specific handling

* **Moon (CCOR-1 only)**: from geostationary orbit the Moon crosses the field for a few hours
  around each new moon. It is only 1.3-2.7x the coronal background there (earthshine), so it is
  blanked by its computed position (Horizons, GOES-19 as observer) with an image-shape fallback.
* **Eclipses (CCOR-1 only)**: frames flagged `E_ECLPSE` / `M_ECLPSE` in the header are skipped
  (Earth-shadow seasons around the equinoxes).
* **Pylon**: not blanked in the FITS; the strip along it is amplified noise and is masked.
* **Detector columns**: three or more candidates confined to one image column are flagged
  `detector_column` and marked down together. A single vertical track is left alone.
* **Reports**: a candidate is matched to a filed Sungrazer report up to 4 h after the report's
  last position (all cameras).
* Thresholds: 5.0σ detection, 6-point minimum track, 12 px edge margin (`INSTRUMENT_DEFAULTS`
  in `hunter/config.py`; override in `[CCOR1.*]` / `[CCOR2.*]` tables of `config/hunter.toml`).

## Measured on real frames (2026-12-08 to 12-12)

| Test | Result |
|---|---|
| CCOR-1, 2026-12-08 19:00 → 12-09 04:45 (Moon in the field for the last 4.5 h) | Sungrazer report `report_bb_20261208200450` recovered: rank 1, score 88.8, 10 detections, 0.8 px from the reported path extrapolated; nothing else above "weak" |
| CCOR-2, 2026-12-11 06:00 → 13:45 (Kreutz comet `report_jr_20261211061318`) | **Not detected.** The comet is there (5σ in a 13-frame co-add along the reported path) but only ~1.4σ per frame |
| Live window 2026-12-12 05:00 → 12:45 | CCOR-1: 0 strong, 1 possible. CCOR-2: 0 strong, 6 possible |
| Injection-recovery, found at SNR 4 / 5 / 6 / 8 / 12 (6 per bin) | CCOR-1: 0 / 17 / 50 / 100 / 100 %. CCOR-2: 0 / 50 / 83 / 100 / 100 % |
| Runtime, all four cameras, CCOR frames cached | 2 min 37 s |

## Stacked search for faint Kreutz comets (2026-12-17)

`hunter/stacksearch.py`, on for CCOR-1 and CCOR-2 (`[CCOR2.stacked]` in `config/hunter.toml`).
It adds all frames of the window along the paths Kreutz comets take (catalogued orbits, shifted up
to 24 px and +-1.5 px/h) instead of needing the comet in single frames. A lead must beat the best
result of the same search with the motion reversed, add up to a dot rather than a streak, and show
signal in every part of the frames used. About 10 s per camera.

Every 8-hour window, every 4 hours, against the reports filed with Sungrazer:

| Frames | Windows | Leads that match a reported comet | False leads | Reported Kreutz comets found |
|---|---|---|---|---|
| CCOR-2, 2026-12-10..17 (settings were chosen on this week) | 44 | 10 | 0 | 4 of 7 |
| CCOR-2, 2026-12-02..09 (not used for the settings) | 46 | 1 | 0 | 1 of about 7 |
| CCOR-1, 2026-12-14..17 | 20 | 3 | 0 | the 1 reported |

* Among the four is the comet of 2026-12-17 (`report_zy_20261217091925`), which the normal detector
  does not see: 6.8 sigma, path picked up from 06:15 UT. The first run on the December 2..9 week found
  nothing, which exposed orbits 24-38 px away from any searched path; the orbit choice was
  widened and both weeks run again. That week is therefore not a fully blind test any more.
* Reversed-motion paths passed 6 sigma in 2 of the 46 December 2..9 windows, so expect an occasional
  false lead.
* CCOR-1 has noisy detector columns on the winter Kreutz path (x = 845-863) that reached 8.6 sigma,
  hence a threshold of 9 at first. Per-pixel noise (2026-12-25) quietened them; the threshold is now 7.
* Kreutz paths only. Comets more than ~25 px from every catalogued orbit are missed (2026-12-04 was
  ~40 px away), as are those below ~5 sigma in the sum. Full-resolution frames would help: these
  comets are sharper than one binned pixel.
* Positions of a lead are read off the fitted path. Measure the frames by eye before reporting.

## Search by velocity field, at full resolution (2026-12-25)

`hunter/fieldsearch.py` replaces the search above for CCOR-2 (and since 2026-12-30 CCOR-1) and adds it to LASCO C2. Instead of following single catalogued orbits it takes the motion a group member has at each spot and
tries it from every pixel. CCOR-2 is searched on the unbinned image, which each cached frame now carries as
`full` (about 4 MB more per frame).

Replay against every report filed for 2026-11-26..12-25. Thresholds were set on this same month, so it is not
a blind test:

| | Before | After |
|---|---|---|
| CCOR-2, 25 windows around reports: reports matched at alert level | 6 of 29 | 14 of 29 |
| ...false "strong" / "possible" tracks per window | 0.16 / 0.96 | 0 / 0.08 |
| C2, 33 windows around reports: reports matched at alert level | 5 of 36 | 11 of 36 (+2 possible) |
| CCOR-2, whole month, a window every 6 h: leads at 6.7 sigma or more that are no reported comet | | 1 (6.70) |
| C2, whole month, a window every 8 h: leads at 8 sigma or more that are in no report | | 2 |

Several reports can be of one comet, and some of the 36 C2 reports are not comets (stars, impossible speeds), so
the "of" numbers understate the share of real comets found. One of the two unreported C2 leads (2026-12-15
01:26-03:48 UT, 9.3 sigma) is also in CCOR-2 on the predicted path (5.6 sigma, 12-14 15:30-00:15 UT). The other
(2026-12-01 16:12 UT, 8.2 sigma) is not.

**2026-12-29, faster in CCOR-2.** The Kracht comet of that day was filed at 16:10 UT and flagged here at 00:30; the Kreutz comet
was in view from 02:45 and flagged at 15:15. Causes: the field was cut at 21.5 solar radii with a 12 px margin, and the stacked search
only knew the Kreutz family. Now the whole picture is used (margin 4 px) and Kracht and Marsden are searched too. Replayed on the raw
frames, the two are flagged in the frames of 14:30 and 05:30. A window every 4 h over 2026-12-06..28 gave four leads that match no
report, all of 6.8-7.4 sigma and gone an hour later, so a lead under `sure_sigma` (7.6) now waits for a second run that finds the path
in newer frames. Comets of no family (12-09, 12-29 03:30) are still only found once they show in single frames.

**2026-12-30, any path (`hunter/freefall.py`).** A stacked search over the newest 4 h that assumes no comet family: from every
full-resolution pixel, every sky speed up to free fall within 60 degrees of the way to the Sun, with the curvature gravity gives
(about 6.7 billion paths). It only works because the stars are taken out first: frames lined up on the star drift, averaged, and
that average taken off each frame (`remove_stars`). The family search uses the same star-free frames. A lead under 8 sigma waits
until the path goes on in frames 40 minutes newer. Reports that move faster than free fall (12-29 03:30, 19 px/h where 15 is the
limit) are not searched for.

**2026-12-30, the same for CCOR-1.** CCOR-1 now keeps the full-size image too and runs both searches on it. Its satellite circles the
Earth, so the stars' drift swings between 3.4 and 4.4 px/h over a day; `star_path` takes that from the observer's position in the frame
headers, and the stars are lined up along the curved path. Replayed hour by hour over 2026-12-06..29 (thresholds were partly set on this
same month, so not a blind test): two false alerts in 24 days, from a slow star leftover across a gap in the frames (8.3 sigma, 12-15)
and a very noisy day (12-22, 6.8 sigma against 6.4 for the best reversed path). Hence `control_margin` 0.6 and `any_sure_sigma` 8.8 for
this camera; run again over eight of those days, both were gone and all comets were still flagged in the same frames. Slow objects moving sideways (the report of 12-29 13:00, about 5.6 px/h) are not searched for.

What had been hiding comets in C2: the field was cut at 6.6 solar radii and the whole timestamp was boxed out,
which is where winter Kreutz comets come in; and noise sized on 32 px tiles was too low in the bright corner
rings, so they filled with false peaks and the clutter mask removed them, comets included.

Still missed: comets in view for under about 1.5 h, reports far from the Kreutz and Meyer paths, and the faintest
CCOR-2 ones (12-06, 12-07, 12-08).

## Limits

* Most comets reported from CCOR-2 are fainter than this detector's per-frame threshold, as the
  Kreutz test above shows. Hunters find them by eye on full-resolution frames. The pipeline
  catches the brighter ones, labels the ones already reported, and gives you the frames,
  overlays and report form for the rest. The stacked search (below) reaches some of the faint ones.
* The viewer shows CCOR frames as local contrast (each pixel relative to its neighbourhood),
  not brightness, so the corona looks flat and CMEs look like edges. Positions are unaffected.
* NOAA keeps ~3.5 weeks of FITS, so archive sweeps for these cameras cannot go further back.
* Star positions have a consistent ~1.5 px offset in x that was not tracked down. It is inside
  every matching tolerance.
* Not exercised yet: an Earth-eclipse season, a GOES-19 yaw flip, and Horizons having no
  GOES-19 ephemeris for "now" (the code falls back to a geocentric observer for planets and to
  the image-based Moon check).
