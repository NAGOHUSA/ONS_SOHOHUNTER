# ONS_SOHOHUNTER

Comet and transient hunting workbench for four coronagraphs: SOHO/LASCO C2 and C3, and
NOAA's CCOR-1 (GOES-19) and CCOR-2 (SOLAR-1), behind
**[comets.ournightsky.us](https://comets.ournightsky.us)**. The CCOR cameras are described
in [docs/CCOR.md](docs/CCOR.md).

Every four hours a GitHub Action pulls the latest coronagraph frames from the NASA SOHO
archive and NOAA's Space Weather Prediction Center, removes background stars by their shared drift, links what is left into
multi-frame tracks, scores each track on independent evidence, cross-checks it against
JPL Horizons and the reports already filed with the NRL Sungrazer Project, and publishes
a static site where a person can blink, difference and measure the candidates.

A candidate here is a lead for a human to check, not a discovery. Confirmations come from
the [Sungrazer Project](https://sungrazer.nrl.navy.mil/).

**[All detections](https://comets.ournightsky.us/detections.html)** shows every camera on one page,
sorted into worth a look, already reported, and probably not a comet (with the reason).

## Second section: Deep-Sky Blink ([/deepsky.html](https://comets.ournightsky.us/deepsky.html))

Every three hours a separate workflow (`deep_sky_tile_scan.yml`) claims the next 9′ sky tiles
(ecliptic and high-galactic-latitude fields first), pulls every useful epoch from WISE/NEOWISE,
ZTF and Pan-STARRS1, puts them on one WCS grid, PSF- and photometry-matches them, subtracts a
template of the other epochs, links what moves (arcsec/yr proper motions and arcsec/h solar-system
motion) and vets every survivor against Gaia DR3, CatWISE2020, AllWISE and JPL (SB-Ident,
Horizons, SBDB). The workbench blinks each candidate on the common grid and exports MPC 80-column
and ADES reports. Details, maths and schemas: [docs/DEEP_SKY_PIPELINE.md](docs/DEEP_SKY_PIPELINE.md).

```bash
pip install -r requirements-deepsky.txt
python -m pipeline.deep_sky.run_tile_scan all --at 133.79,-7.245 --archives NEOWISE   # finds WISE 0855-0714
```

## Quick start (no accounts needed)

```bash
pip install -r requirements-dev.txt
python -m pytest                    # no network
python scripts/demo.py              # synthetic window -> _site/
python -m http.server 8765 -d _site # http://localhost:8765
```

Against the real feed (about 90 seconds, ~75 frame downloads):

```bash
python -m hunter hunt --out data --cache .cache
mkdir -p _site && cp -r web/. _site/ && cp -r data _site/data
python -m http.server 8765 -d _site
```

## Commands

| Command | What it does |
|---|---|
| `python -m hunter hunt` | live window for C2, C3, CCOR1 and CCOR2 → `data/` (`--instruments C3,CCOR1` to pick) |
| `python -m hunter sweep --instrument C3 --start 2025-07-23T18:00:00Z --end 2025-07-25T06:00:00Z` | archival sweep → `data/sweeps/<id>/` |
| `python -m hunter inject --instrument C3` | injection-recovery: recall by SNR and false-candidate load on today's real frames |
| `python -m hunter sync` | push candidates to Firestore, export review state (optional) |
| `python -m hunter sweep-queue` | run sweep requests queued from the web app (optional) |
| `python -m hunter selftest` | synthetic end-to-end check |

Add `--offline` to skip Horizons and Sungrazer lookups, `--source local --local-root DIR`
to run on frames already on disk.

## How it is deployed

* **Git** holds code only. Nothing the pipeline produces is committed (`.gitignore`, and
  CI rejects imagery or any file over 400 KB).
* **`hunt.yml`** runs the pipeline, carries `data/` between runs in the Actions cache, and
  publishes `web/` + `data/` as a **GitHub Pages artifact**.
* **Firebase is optional**: Firestore + Google sign-in for shared review verdicts and the
  archive-sweep queue. With no Firebase config the site is fully static and verdicts stay
  in the browser. See `docs/FIREBASE.md`.

## Tuning

Every threshold is in `config/hunter.toml`. Read `docs/TUNING.md` before changing one, and
re-run `python -m hunter inject` afterwards.

## Documents

* `docs/UPGRADE_PLAN.md`: audit of v1, architecture and decision matrix, quotas, measured
  accuracy, rollout phases, troubleshooting, and what has not been run yet.
* `docs/FIREBASE.md`: schema, rules, keyless CI auth, costs.
* `docs/TUNING.md`: what each threshold trades off, with measured numbers.

## Credits

Imagery courtesy of the SOHO/LASCO consortium; SOHO is a project of international
cooperation between ESA and NASA. CCOR-1 and CCOR-2 data courtesy of the NOAA Space Weather
Prediction Center; the instruments were built by the U.S. Naval Research Laboratory. Ephemerides from the JPL Horizons system. Report
cross-checks use the public pages of the NRL Sungrazer Project.
Built by [Nagoh Creative](https://nagohcreative.com) for [Our Night Sky](https://ournightsky.us).
