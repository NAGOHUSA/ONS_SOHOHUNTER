"""Send one alert straight to Greg's phone and/or inbox, outside GitHub.

Each channel is on only when its repository secrets are set:
* Phone (ntfy app): NTFY_TOPIC. Anyone who knows the topic can read it, so it is a long random
  name kept in a secret and never printed (this repository and its logs are public).
* E-mail: ALERT_EMAIL (a Gmail / Google Workspace address) and ALERT_EMAIL_APP_PASSWORD.

Test:  Actions -> "Test comet alert" -> Run workflow.
"""
from __future__ import annotations

import json
import os
import smtplib
import sys
import urllib.request
from email.message import EmailMessage


def phone(title: str, text: str, link: str, urgent: bool, tags: list[str] | None = None) -> None:
    body = {"topic": os.environ["NTFY_TOPIC"].strip(), "title": title, "message": text, "click": link,
            "priority": 5 if urgent else 3, "tags": tags or ["comet"]}
    req = urllib.request.Request("https://ntfy.sh/", json.dumps(body).encode(), {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=20).close()


def email(title: str, text: str, link: str, urgent: bool, bright: bool = False) -> None:
    me = os.environ["ALERT_EMAIL"].strip()
    m = EmailMessage()
    prefix = "[BRIGHT COMET]" if bright else "[COMET ALERT]"
    m["From"], m["To"], m["Subject"] = f"Comet Hunter <{me}>", me, f"{prefix} {title}"
    if urgent or bright:
        m["X-Priority"], m["Importance"] = "1", "high"
    m.set_content(f"{text}\n\n{link}\n")
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as s:
        s.login(me, os.environ["ALERT_EMAIL_APP_PASSWORD"].replace(" ", ""))
        s.send_message(m)


CHANNELS = {"phone": (phone, ("NTFY_TOPIC",)), "email": (email, ("ALERT_EMAIL", "ALERT_EMAIL_APP_PASSWORD"))}


def send(title: str, text: str, link: str, urgent: bool = False, tags: list[str] | None = None,
         bright: bool = False) -> dict[str, bool]:
    """Try every channel that is set up. Returns {channel: delivered}; one failing never stops the other."""
    out = {}
    for name, (fn, needs) in CHANNELS.items():
        if not all(os.environ.get(k, "").strip() for k in needs):
            continue
        try:
            if name == "phone":
                fn(title, text, link, urgent or bright, tags)
            else:
                fn(title, text, link, urgent or bright, bright)
            out[name] = True
        except Exception as e:      # the type only: the message could hold an address
            print(f"::warning::{name} alert failed ({type(e).__name__} {getattr(e, 'code', '') or getattr(e, 'smtp_code', '')})")
            out[name] = False
    return out


if __name__ == "__main__":
    r = send("Test: comet alerts work", "This is only a test. A real lead looks like this, and tapping it opens the picture.",
             "https://comets.ournightsky.us/", urgent=True)
    print(r or "No channel is set up yet: add the secret NTFY_TOPIC, or ALERT_EMAIL and ALERT_EMAIL_APP_PASSWORD.")
    sys.exit(0 if r and all(r.values()) else 1)
