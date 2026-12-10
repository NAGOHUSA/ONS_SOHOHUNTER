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
