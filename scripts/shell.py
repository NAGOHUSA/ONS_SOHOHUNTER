#!/usr/bin/env python3
"""The one place the header, menu and footer live. Writes them into every page in web/.

    python scripts/shell.py            # after changing this file or adding a page
    python scripts/shell.py --check    # CI: fails when a page has drifted

Rules (Greg, 2026-12-30: the same menu everywhere, nothing confusing):
* One product name, Sky Hunt. The menu names the tools: Overview, Comets, Planets, Deep sky. Same words, same order, on every page.
* The menu is the same for free members and supporters. A free member's tool page shows what the tool does (web/free-*.html).
* Left: back to the live stream, then the name (opens Overview). Middle: tools. Right: account things.
* Page frame: .tool-h (title, one line, status on the right), then .tabs, then the work area. Tab order: Results, extras, Scan log, How it works.
* The main action of an open result is one amber button in .actions at the top of its panel. Everything else is .btn.ghost or a chip.
data-for shows a part only to that level (styles.css); the server writes data-level on <body>.
"""
import re
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"
TOOLS = [("detections.html", "Overview"), ("./", "Comets"), ("planets.html", "Planets"), ("deepsky.html", "Deep sky")]
SOHO, SUN = "SOHO/LASCO consortium (ESA &amp; NASA)", "SOHO/LASCO consortium (ESA &amp; NASA), CCOR (NOAA)"
SKY = "NASA/IPAC IRSA (WISE/NEOWISE, ZTF), STScI (Pan-STARRS1), Legacy Surveys, Gaia, JPL"
ALL = f"{SUN}, TESS (NASA), WISE, ZTF, Pan-STARRS, Legacy Surveys"
# file: (active menu item or account item, picture credit)
PAGES = {
    "detections.html": ("Overview", ALL), "index.html": ("Comets", f"{SUN}. Positions of known objects: JPL Horizons"), "planets.html": ("Planets", "NASA TESS, MAST at STScI, NASA Exoplanet Archive, ExoFOP, TESS Eclipsing Binary Catalog"),
    "deepsky.html": ("Deep sky", SKY), "report.html": ("Overview", SOHO), "sungrazer.html": ("Comets", None),
    "free.html": ("Overview", ALL), "free-planets.html": ("Planets", "NASA TESS, NASA Exoplanet Archive"), "free-deepsky.html": ("Deep sky", SKY),
    "welcome.html": ("Account", ALL), "admin.html": ("Admin", None), "privacy.html": (None, None), "terms.html": (None, None),
}
MARK = '<svg viewBox="0 0 64 64" width="24" height="24" aria-hidden="true"><circle cx="40" cy="24" r="8" fill="#ffb347"/><path d="M35 30 10 56" stroke="#ffb347" stroke-width="6" stroke-linecap="round" opacity=".5"/></svg>'


def header(active: str | None) -> str:
    cur = lambda name: ' aria-current="page"' if name == active else ""
    tools = "\n".join(f'    <a href="{href}"{cur(name)}>{name}</a>' for href, name in TOOLS)
    return f"""<header class="top">
  <a class="live" href="https://live.ournightsky.us/" title="Back to the Our Night Sky live stream">‹ <span>Our Night Sky</span></a>
  <a class="brand" href="detections.html" aria-label="Sky Hunt overview">{MARK}<b>Sky Hunt</b></a>
  <nav class="sitenav" aria-label="Tools">
{tools}
  </nav>
  <nav class="me" aria-label="Your account">
    <a class="btn" data-for="free" href="account#plans">Upgrade</a>
    <a data-for="admin" href="admin"{cur("Admin")}>Admin</a>
    <a href="account"{cur("Account")}>Account</a>
  </nav>
</header>"""


def footer(credit: str | None) -> str:
    pictures = f"  <span>Pictures and data: {credit}.</span>\n" if credit else ""
    return f"""<footer class="foot">
{pictures}  <span>A candidate is a lead, not a discovery. Official programs confirm what is real.</span>
  <span><a href="https://live.ournightsky.us/hunt/">What is Sky Hunt?</a> · <a href="https://buymeacoffee.com/ournightsky" target="_blank" rel="noopener">Buy Greg a coffee</a> · <a href="privacy">Privacy</a> · <a href="terms">Terms</a></span>
  <span>Site design by <a href="https://nagoh.us" target="_blank" rel="noopener">Nagoh Creative</a> &middot; <a href="mailto:support@nagoh.us">Site Support</a></span>
</footer>"""


def apply(html: str, name: str) -> str:
    active, credit = PAGES[name]
    for tag, cls, new in (("header", "top", header(active)), ("footer", "foot", footer(credit))):
        html, n = re.subn(rf'<{tag} class="{cls}">.*?</{tag}>', lambda _: new, html, flags=re.S)
        if n != 1:
            raise SystemExit(f'{name}: needs exactly one <{tag} class="{cls}">, found {n}')
    return html


def main() -> int:
    pages = {p.name for p in WEB.glob("*.html")}
    if pages != set(PAGES):
        raise SystemExit(f"PAGES in scripts/shell.py does not match web/: {sorted(pages ^ set(PAGES))}")
    stale = []
    for name in sorted(PAGES):
        path = WEB / name
        old = path.read_text(encoding="utf-8")
        new = apply(old, name)
        if new != old:
            stale.append(name)
            if "--check" not in sys.argv:
                path.write_text(new, encoding="utf-8")
    if stale and "--check" in sys.argv:
        print(f"Out of date: {', '.join(stale)}. Run: python scripts/shell.py")
        return 1
    print(f"{len(PAGES)} pages, {len(stale)} updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
