#!/usr/bin/env bash
# Let the members site e-mail its owner when someone signs up or becomes a supporter. Run in Cloud Shell as the project owner:
#   bash <(curl -fsSL https://raw.githubusercontent.com/NAGOHUSA/ONS_SOHOHUNTER/main/scripts/setup_email.sh)
# Needs a Google app password (https://myaccount.google.com/apppasswords). It is typed at a hidden prompt, goes only to
# Google (one sign-in check, then Secret Manager), and is never printed.
set -euo pipefail
P=nagoh-comethunter; WEB=comethunter-web@$P.iam.gserviceaccount.com
read -rp "Send the e-mails from and to [support@nagoh.us]: " BOX </dev/tty; BOX=${BOX:-support@nagoh.us}
[[ $BOX =~ ^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+$ ]] || { echo "That is not an e-mail address."; exit 1; }
read -rsp "Paste the 16-letter app password (it stays hidden), then press Enter: " PASS </dev/tty; echo
PASS=$(tr -d '[:space:]' <<<"$PASS")
[[ $PASS =~ ^[a-z]{16}$ ]] || { echo "An app password is 16 letters. Nothing was saved."; exit 1; }
# Standard input, so the password never shows in the list of running programs.
printf '%s\n%s\n' "$BOX" "$PASS" | python3 -c '
import smtplib, sys
u, p = sys.stdin.read().split()
try:
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as s: s.login(u, p)
except smtplib.SMTPAuthenticationError: sys.exit("Google did not accept that password for " + u + ". Nothing was saved.")
except OSError: print("Could not reach Gmail from here to check the password. Saving it; use Send a test on the admin page.")
'
gcloud secrets describe ALERT_MAIL --project $P --format=none 2>/dev/null </dev/null || gcloud secrets create ALERT_MAIL --project $P --replication-policy=automatic --format=none </dev/null
printf '{"user":"%s","pass":"%s"}' "$BOX" "$PASS" | gcloud secrets versions add ALERT_MAIL --project $P --data-file=- --format=none
gcloud secrets add-iam-policy-binding ALERT_MAIL --project $P --member=serviceAccount:$WEB --role=roles/secretmanager.secretAccessor --format=none </dev/null
echo "ALL DONE. In about 5 minutes the admin page shows Send a test: https://comets.ournightsky.us/admin"
