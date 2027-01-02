# Tuning and accuracy

## The loop

1. Change **one** value in `config/hunter.toml`.
2. `python -m hunter inject --instrument C3` and `--instrument C2` (about 1–2 min each at the default 3 trials; the weekly check uses 10).
3. Compare with the baseline below. Keep the change only if recall at SNR 5–6 holds or
   improves **and** "candidates matching no injection" does not grow.
4. `python -m pytest`. The synthetic tests pin behaviour that must not regress (planted
   comets on top, no strong candidates from cosmic rays alone, hot pixel and clutter
   line rejected, drop-out block handled).

The injection harness adds Gaussian point sources to that day's real frames at a chosen
single-frame SNR, moving at 0.3–0.9 of local escape speed, mostly sun-ward. It measures
the pipeline on the noise, clutter and gaps you actually have. It does **not** model
tails, fading, or fragmenting comets, so real-world recall for diffuse objects is lower.

## Baseline (2026-12-08/09 frames, 12 injections per bin per camera)

| SNR | C3 ≥ possible | C3 strong | C2 ≥ possible | C2 strong |
|---|---|---|---|---|
| 4 | 33 % | 25 % | 8 % | 0 % |
| 5 | 92 % | 83 % | 83 % | 33 % |
| 6 | 100 % | 100 % | 92 % | 83 % |
| 8 | 92 % | 83 % | 100 % | 92 % |
| 12 | 92 % | 83 % | 100 % | 100 % |

Candidates on four comet-free windows: 0 strong; possible 0–1 (C2), 4–7 (C3).
With 12 samples per bin one miss moves a cell by 8 points: use more `--trials` before
drawing conclusions from small differences. The weekly `accuracy.yml` check plants 20
comets per SNR (10 trials × 10 comets / 5 bins). A camera with fewer than 24 frames
in the 8-hour window (`--min-frames` overrides; the floor scales with `--hours`) is
recorded as insufficient data and does not fail that camera. If every camera is
thin, the run is marked and does not pass as green.

## What each knob trades

| Key | Default | Lower it and… | Raise it and… |
|---|---|---|---|
| `detect.k_detect` | 4.5 | fainter comets become linkable; detections per frame roughly double per 0.5σ and chance tracks rise steeply (C2 first) | faint comets vanish |
| `track.k_link` | 4.5 | as above, for linking only | fewer seeds, faster |
| `track.min_points` | 4 (C3), 5 (C2) | shorter appearances are kept; at 3 points noise alignments dominate | short tracks near the field edge are lost |
| `track.max_misses` | 2 | tracks break at every flicker | noise chains bridge gaps more easily |
| `track.gate_px` | 1.6 | real tracks with centroid noise > gate fragment | chance continuation grows with gate² |
| `track.gate_accel` | 1.0 | strongly curving sungrazers in C2 fragment | more room for noise close to the Sun |
| `track.min_speed_arcsec_h` | 45 | slow drifting coronal knots appear | slow distant comets are dropped |
| `drift.tol_px` / `min_support` | 1.3 / 3 | fewer faint stars removed (they then form near-sidereal tracks, penalised but present) | objects moving almost with the stars are discarded as stars |
| `score.strong` / `possible` | 70 / 50 | more to review | fewer leads, more misses in the review list |
| `score.keep_min` | 35 | bigger reports | weak tracks disappear from "All" |
| `window_hours` | 8 | less time for slow objects; background model noisier | slow objects better, more download per run |

| `stacked.min_sigma` | CCOR-2 6.7, C2 7.6, CCOR-1 7.0 | more faint leads, and flukes: reversed-motion paths reach 6.4 (CCOR-2) and 7.8 (C2) in 1 window of 30 | only the brighter stacked comets |
| `stacked.strong_sigma` | CCOR-2 6.7, C2 8.0 | phone alerts on weaker leads | leads stay on the list without an alert |
| `detect.noise_temporal` | on | (off) noise from 32 px tiles only: false peaks in the C2 corner rings and beside the CCOR pylon | |
| `stacked.speck_sigma` | 15 | (0 = off) cosmic rays count towards faint paths again | a comet that flares in one frame loses that frame |
| `stacked.max_streak` | 0.28 | comets lying on a streamer are lost | streamer edges and detector columns come through (they start near 0.33) |

Per-camera overrides go in `[C2.detect]`, `[C2.track]`, `[C3.score]`, and so on.

## Reading a score

Open a candidate: the seven bars are the components, the chips are the penalties.

* **Low "Gap signal" with flag "no signal between detections"**: the classic chance
  alignment of cosmic rays or noise peaks. The co-add tile will be empty.
* **Low "Point-like" with "diffuse"**: a coronal blob. Typically inside ~8 R☉ in C3, or
  along a streamer in C2.
* **"radial outflow"**: moving straight away from the Sun; CME material and streamer blobs.
* **"slower than freefall"**: structure drifting with the corona.
* **"chance alignment likely"**: with that night's noise, tracks this short are expected
  by chance in that part of the field. Needs more frames.
* **"accelerating"**: not a penalty. Real sungrazers do this in C2.

Real comets seen so far score 83–100 with every bar near full. The best non-comet track
in the same windows scored 59–76.

## BRIGHT COMET alert

`scripts/alert_leads.py` sends a third, louder level when a lead looks bright enough
that it could become visible without a telescope. LOOK NOW and Early watch are unchanged.
The pipeline has no visual-magnitude estimate, so the trigger uses the single-frame
matched-filter SNR the ordinary detector already stores (`evidence.median_snr`, copied
onto `detections.json` as `snr`).

Defaults live in `hunter/config.py` (`BrightAlertParams`) and `config/hunter.toml` `[bright]`:

| Key | Default | Meaning |
|---|---|---|
| `enabled` | true | Off: no BRIGHT COMET alerts |
| `min_median_snr` | 20.0 | Typical single-frame SNR. The score's SNR bar already saturates at 10.5; stacked finds are ~1–4 per frame |
| `min_frames` | 6 | Same floor as an ordinary "worth a look" track |
| `min_score` | 70.0 | `score.strong` |
| `require_followup` | true | Follow-up scan must have **passed**. Waiting is not enough |
| `repeat_minutes` | 30 | At most one reminder this often |
| `max_sends` | 3 | First alert plus reminders, then stop |

All of these must hold: unreported `candidate`, not a catalog / JPL / Sungrazer match,
not cleared by hand, ordinary detector (not `method=stacked`), not early watch, not a
joint CCOR find, `look` true, follow-up passed, and the SNR / frames / score bars above.
A known bright comet already identified by the catalog therefore never fires it.

The phone message uses ntfy priority 5, title `BRIGHT COMET`, tags `rotating_light,comet`,
and the same private lead link as LOOK NOW. It is repeated until the lead is filed or
no longer worth a look, at most every `repeat_minutes`, at most `max_sends` times.
Two-camera sightings (`same_as` from C2/C3 or the CCOR pair) are named in the text when
present; they do not lower the SNR bar. Compactness is stored but not used as a trigger:
coronal blobs are also diffuse. There is no tail/coma measure in the published list.

## Constants that are measurements, not preferences

`hunter/config.py` holds plate scales and default Sun centres. The pipeline re-measures
the Sun centre (limb ring) and the star drift on every run and reports both in the
Status tab; if "expected" and "measured" drift part by more than a few percent, NASA has
changed the product and these constants need a look.
