#!/usr/bin/env bash
# Connect Stripe to the members site. Run in Cloud Shell as the project owner:
#   bash <(curl -fsSL https://raw.githubusercontent.com/NAGOHUSA/ONS_SOHOHUNTER/main/scripts/setup_stripe.sh)
# Run once with a test key, later with a live key.
# Makes (or finds) the Supporter product, two prices, the membership page and the webhook, then stores the two secrets.
# The key is typed at a hidden prompt, goes only to Stripe and Google Secret Manager, and is never printed.
set -euo pipefail
P=nagoh-comethunter; WEB=comethunter-web@$P.iam.gserviceaccount.com; SITE=https://comets.ournightsky.us; HOOK=$SITE/api/stripe
read -rsp "Paste the Stripe key (it stays hidden), then press Enter: " KEY </dev/tty; echo
KEY=$(tr -d '[:space:]' <<<"$KEY")
[[ $KEY =~ ^(sk|rk)_(test|live)_[A-Za-z0-9_]+$ ]] || { echo "That is not a Stripe secret or restricted key."; exit 1; }
MODE=${BASH_REMATCH[2]}
if [ "$MODE" = live ]; then read -rp "This is a LIVE key: real cards will be charged. Type LIVE to go on: " OK </dev/tty; [ "$OK" = LIVE ] || exit 1; fi
api() {  # METHOD PATH [curl args]; the key goes in through standard input, not the command line
  local m=$1 p=$2 out; shift 2
  out=$(printf 'user = "%s:"\n' "$KEY" | curl -sS -K - -X "$m" "https://api.stripe.com/v1/$p" "$@")
  if jq -e .error >/dev/null <<<"$out"; then echo "Stripe said no to $m $p: $(jq -r .error.message <<<"$out" | sed -E 's/(sk|rk)_[A-Za-z0-9_*]+/[key]/g')" >&2; return 1; fi
  printf '%s' "$out"
}
price() {  # lookup key, cents, interval
  local id
  id=$(api GET prices -G -d "lookup_keys[]=$1" -d active=true | jq -r '.data[0].id // empty')
  if [ -z "$id" ]; then
    if [ -z "${PRODUCT:-}" ]; then
      PRODUCT=$(api GET products -G -d active=true -d limit=100 | jq -r '[.data[]|select(.metadata.app=="sky-hunt")][0].id // empty')
      [ -n "$PRODUCT" ] || PRODUCT=$(api POST products -d "name=Sky Hunt Supporter" -d "description=Full access to the Sky Hunt search tools on comets.ournightsky.us" -d "metadata[app]=sky-hunt" | jq -r .id)
    fi
    id=$(api POST prices -d "product=$PRODUCT" -d currency=usd -d "unit_amount=$2" -d "recurring[interval]=$3" -d "lookup_key=$1" -d "metadata[app]=sky-hunt" | jq -r .id)
  fi
  echo "OK price $1"
}
price sky_hunt_supporter_month 500 month
price sky_hunt_supporter_year 4000 year
if [ -z "$(api GET billing_portal/configurations -G -d active=true -d limit=100 | jq -r '[.data[]|select(.metadata.app=="sky-hunt")][0].id // empty')" ]; then
  api POST billing_portal/configurations -d "metadata[app]=sky-hunt" -d "business_profile[headline]=Sky Hunt supporter membership" -d "business_profile[privacy_policy_url]=$SITE/privacy" \
    -d "business_profile[terms_of_service_url]=$SITE/terms" -d "features[payment_method_update][enabled]=true" -d "features[invoice_history][enabled]=true" \
    -d "features[subscription_cancel][enabled]=true" -d "features[subscription_cancel][mode]=at_period_end" >/dev/null
fi
echo "OK membership page"
store() {  # name; value on standard input
  gcloud secrets describe "$1" --project $P --format=none 2>/dev/null </dev/null || gcloud secrets create "$1" --project $P --replication-policy=automatic --format=none </dev/null
  gcloud secrets versions add "$1" --project $P --data-file=- --format=none
  gcloud secrets add-iam-policy-binding "$1" --project $P --member=serviceAccount:$WEB --role=roles/secretmanager.secretAccessor --format=none </dev/null
  echo "OK stored $1"
}
# Stripe shows a webhook's secret only when it is made, so make a new one, store it, then remove the older ones for this address.
OLD=$(api GET webhook_endpoints -G -d limit=100 | jq -r --arg u "$HOOK" '.data[]|select(.url==$u).id')
NEW=$(api POST webhook_endpoints -d "url=$HOOK" -d "description=Sky Hunt supporters" $(for e in checkout.session.completed customer.subscription.{created,updated,deleted,paused,resumed} invoice.paid invoice.payment_failed; do echo "-d enabled_events[]=$e"; done))
jq -rj .secret <<<"$NEW" | store STRIPE_WEBHOOK_SECRET
printf %s "$KEY" | store STRIPE_SECRET_KEY
for id in $OLD; do api DELETE "webhook_endpoints/$id" >/dev/null; done
echo "ALL DONE, $MODE mode. The site picks it up within about 5 minutes."
