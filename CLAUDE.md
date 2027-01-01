# Repository rules for Claude sessions

## Scheduled workflows: who commits the cron line matters
GitHub runs a `schedule:` trigger as the account that **last changed that cron line**. If that
commit is credited to an account without write access here, GitHub silently skips every
scheduled run. This stopped all schedules from 2026-10-30 to 2026-12-10: the commits were
credited to the outside GitHub account `claude` via the `noreply@anthropic.com` email.

Any commit that adds or edits a `cron:` line in `.github/workflows/` must be authored and
committed as the repository owner (Greg approved this for cron commits on 2026-12-10):

    git -c user.name="NAGOHUSA" -c user.email="228094730+NAGOHUSA@users.noreply.github.com" commit ...

Keep the usual Co-Authored-By trailer in the message. Commits that do not touch a cron line
use the normal identity.

## Other conventions
- Nothing the pipeline produces is committed (see .gitignore and the CI size check).
- `web/**` changes deploy on push (hunt.yml runs on those pushes).
- `docs/UPGRADE_PLAN.md` holds the deployment log; add a line for operational changes.

## Adding one of Greg's reports to web/submitted/reports.json
After adding the entry (without `image`/`track`/`lapse`), run `python3 scripts/report_media.py` (needs `requirements.txt`). It makes the card and path
pictures and the time-lapse sheets from the original SOHO C2 frames and fills in those fields; the live stream's Comet Time-lapse screen uses them
(Greg, 2026-12-30: every comet he submits gets one). Files may be up to 400 KB each. Look at the pictures, then commit `web/submitted/`. C2 only: for another
camera make the two card pictures by hand and leave `lapse` out.
The report page (`web/report.html`) shows the same data. If a control test, an orbit fit or a look in a second camera was done, add it as `review`
(format in `docs/UPGRADE_PLAN.md`, 2026-12-30); say what speaks against it too. Never invent a number: leave out what was not measured.

## Before telling Greg about a find, and before any report is filled in
Run `python3 scripts/check_find.py YYYY-MM-DD "HHMM x y;..."`. It must say CLEAR, or every LOOK line must be settled by hand. It goes by the date of the
IMAGES in all of NRL's confirmation lists; a comet of 2012 can stand under 2019. Then read the SOHO group's messages of those days. The list ends in January 2025:
say so, because later finds sent to NRL by e-mail cannot be checked. (Greg, 2026-12-31, after SOHO-3785 was filed a second time: "do not make a mistake like that again".)
