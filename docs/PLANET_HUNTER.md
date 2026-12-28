# Planet Hunter

Searches NASA TESS starlight for the small, repeating dips a planet makes when it crosses its star.
Page: `/planets` (members). Stream: the `planets` screen of Our Night Sky, fed by one public summary.

```
pipeline/planets/tess.py      which stars were watched, file addresses (MAST's open S3 bucket), reading a light curve
pipeline/planets/search.py    trend removal (0.9 day biweight), 10 minute bins, box least squares search, 0.6 to 13 days
pipeline/planets/vet.py       the 14 checks, each with its reason in plain words; repeat_in() = the second month
pipeline/planets/locate.py    which star dips: pictures during the dips against those around them (pixel files)
pipeline/planets/catalogs.py  confirmed planets, TOI, CTOI, TESS eclipsing binaries, NASA's own signal list (TCE)
pipeline/planets/run.py       scan | merge
scripts/alert_planets.py      phone / e-mail for a new lead
web/planets.html, web/js/planets.js
.github/workflows/planet_hunt.yml   1,200 stars a run, started by timer.yml every 6 hours (no cron line)
```

    python -m pipeline.planets.run scan --data /tmp/d --run-dir /tmp/r --stars 40 --sector 107     # test, cursor untouched
    python -m pipeline.planets.run merge --data /tmp/d --run-dir /tmp/r --public /tmp/d/public.json

## Classes
| Class | Meaning |
|---|---|
| `lead` | Passed all 14 checks, on no list, and the same dip is there in another month. Not a discovery. |
| `planet`, `candidate` | Already known (period within 0.6 %, or a simple multiple). Proof that the search works. |
| `held` | Good so far, but unprovable today: only one month of data, unknown star size, or a catalogue that could not be read. Looked at again weekly. |
| `double`, `impostor`, `spill` | Two stars; failed a check; light of a known neighbour. |

A lead is never made while any catalogue failed to load.

## Data (`data/planets/`, never in git)
`status.json` (totals, 90 days by New York date), `registry.json`, `curves/<id>.json`, `cursor.json`, `signals.json` (every strong
signal, to spot the same dip on two stars), `alerted.json`. `data/public/planets.json` is readable without a sign-in
(`PUBLIC_FEED` in `firebase/functions/lib/app.js`): counts and already known planets; a lead appears without its star.
`proof/<id>.<lead|held>.json` + `proof/index.json`: the dated reports, see "Team up".
Anyone with a GitHub account can download this repository's artifacts, so `site-data` leaves out `data/planets` and
`next_steps.json`, the old GitHub Pages copy leaves them out too, and `planets-run` (which must name the stars) is deleted at the end of each publish. A failed run keeps it for up to 3 days.

## Measured on real data, 2026-12-27
| Test | Result |
|---|---|
| 2,500 stars of sector 108, blind | 14 confirmed planets and 33 candidates re-found, 0 leads, 0 held |
| First 1,500 of them: known worlds with periods 0.6 to 9 days | 25 of 35 re-found; the misses are mostly small or shallow |
| Those 25 against the checks | 17 pass every check; the rest mostly lack a star size, have uneven dips or look like two stars |
| Known worlds from 3,700 stars that pass every check, treated as unknown (gate 2) | all 22 confirmed planets and 24 of 28 candidates kept |

## Gate 2 (the same night)
The first live run raised one lead, TIC 98802123, and it was wrong: two stars eclipsing each other. The smaller dip (about
600 ppm against 2,000) is there in all five months but clear in none of them. So a lead must now also pass:
1. **All months stacked** (`second_dips`, `hidden_second`): no second dip anywhere in the orbit.
2. The main checks repeated in each other month; failing one in at least half of them ends it.
3. Most of the light must come from the star itself (`crowd` 0.5 or more), or the dip is held.

## Gate 3 (2026-12-28)
A dip of more than 25% (`MAX_DEPTH`) is ruled out even when the star's size is unknown. Before, such dips stayed under "Waiting"
(TIC 779404448 at 133%, TIC 782463249 at 86%). Known planets are matched first and are not affected.

## Gate 4 (the same day)
The lead TIC 594723 (1.6% dips every 2.05 days) passed everything, but five months stacked show a dip of about 0.1% exactly
halfway: a red dwarf going behind its star. It slipped through because it is under a tenth of the main dip. A halfway dip deeper
than 800 ppm (`MAX_GLOW`) now also means two stars. Checked: none of 24 re-found confirmed planets has one, and the hottest known planets stay below it (TOI-2109 b 599 ppm, WASP-33 b 434, KELT-9 b 287, WASP-18 b 285).

## Gate 5 (the same day): the four dips under "Waiting"
All four were kept only because NASA lists no size for their stars. A closer look showed that none is a planet, and why the checks missed it:

| Star | What it is | What changed |
|---|---|---|
| TIC 151267250, TIC 415224879 | A pulsing star and a smooth wave. The search starts at 0.6 days, so it caught every third wave | `own_waves` in vet.py: waves are fitted only to the light between the dips. If they explain 35% of the dip (`MAX_WAVE`), it is the star itself |
| TIC 178288581 (HD 25631) | Two stars, published in 2023 (Naze et al.) | A missing star size no longer stops the other months from being used (`_months_verdict`) |
| TIC 154545006 | A neighbor dips, 14 arcseconds away. NASA used one pixel, so the light centre could not move | `locate.py`: pictures taken during the dips are subtracted from those around them, and the missing light must sit on the star |

A dip that would be kept is also looked up in the AAVSO variable star list (`catalogs.variable`; the copy at Harvard's VizieR if the first is down).
A lead now needs both of these last checks to have been readable.
Tested on real data: all four are ruled out, and none of 63 re-found confirmed planets is (wave share 0.04 at most; the pixel check could be used on 58 of them and put every one on its star).
Stars brighter than magnitude 7 skip the pixel check, because their light spills over too many pixels.

Raise `GATE` in run.py whenever the checks get stricter: older leads and held dips are then judged again in the next run.

## Gate 6 (the same day): TIC 49824041, the first dip in Team up
It passed everything except the second month. NASA's own report shows a V-shaped, grazing dip, and Gaia DR4 measured two nearly equal stars (71 and 74 km/s)
with a period of 6.8566 days, exactly twice the dip's: two stars eclipsing each other, equal enough that both eclipses look the same. New: `catalogs.companion`
asks Gaia DR4 for a measured orbit. Two sets of lines, or a swing over 10 km/s with the dip's rhythm, means a double star; another swing that fast keeps the dip waiting. A lead now needs this lookup too.
Tested on the 3,674 stars of known transiting planets with a Gaia number: 5 are over the limit (Kepler-16, Kepler-1647, TIC 172900988, TOI-1338, TIC 437041147).

## Gate 7 (the same evening): TIC 178215685, a lead that was already published
Salinas et al. (2025) list it with 0.618 days; it dips every 0.6226. The lists were matched to 0.6%, and this is 0.7%. On the same star a community entry
now counts within 2%, or with no period given (936 of 5,139 entries have none).

## Team up (2026-12-28)
ExoFOP takes community candidates only after a journal has published them, so credit comes from working with a team that publishes.
* **Proof report.** `pipeline/planets/proof.py` writes one file per lead when it is found and never changes it. `index.json` holds the SHA-256 of each
  file; the fingerprint (never the star) also goes in the public log and in the owner's alert, as outside records of the date. A held dip that lacks only
  the second month gets one too, and a second file if it becomes a lead.
* **The tab** (`web/js/teamup.js`, address `planets.html#team:<id>`): last look-ups, the report (PDF, data file, CSV), who fits, a first e-mail that does
  not name the star or give exact numbers (`tests/js/teamup.test.mjs` checks this), and a second one with everything. Nothing is sent by the site.
* `stage()` exists in both files: change both. Contacts are in `partners()`; look them up again now and then and change `CHECKED`.

## What it cannot do
* Planets about Earth's size around Sun-like stars, and periods over about 9 days (three dips must fit in one month).
* These stars were chosen by NASA and searched by its own pipeline and by many people. A new find is a long shot;
  `nasa: true` on a lead means NASA's search flagged the dip as well.
* The checks cannot rule out every blend: TESS pixels are 21 arcseconds wide. Follow-up with a sharper telescope decides.
