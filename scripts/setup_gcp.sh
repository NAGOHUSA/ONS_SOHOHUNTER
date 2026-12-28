#!/usr/bin/env bash
# One-time Google Cloud setup for the members area. Run in Cloud Shell as the project owner; safe to run again.
# No keys are created: GitHub signs in with Workload Identity, limited to this repository's main branch.
P=nagoh-comethunter; N=752664686921; REPO_ID=1083814649        # REPO_ID = NAGOHUSA/ONS_SOHOHUNTER
CI=github-comethunter@$P.iam.gserviceaccount.com               # used by GitHub Actions
WEB=comethunter-web@$P.iam.gserviceaccount.com                 # used by the login function
BUILD=$N-compute@developer.gserviceaccount.com                 # used by Google to build the function
APPSPOT=$P@appspot.gserviceaccount.com                          # firebase deploy insists on being able to act as it
gcloud config set project $P
A=""; for a in iam iamcredentials sts cloudresourcemanager cloudfunctions run cloudbuild artifactregistry secretmanager eventarc pubsub firebaserules firebasehosting firebaseextensions cloudbilling identitytoolkit compute; do A="$A $a.googleapis.com"; done
gcloud services enable $A && echo "OK services"
gcloud iam service-accounts create github-comethunter --display-name='GitHub Comet Hunter'
gcloud iam service-accounts create comethunter-web --display-name='Comet Hunter login function'
gcloud iam workload-identity-pools create github --location=global --display-name=GitHub
gcloud iam workload-identity-pools providers create-oidc comet-hunter --location=global --workload-identity-pool=github \
  --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping=google.subject=assertion.sub,attribute.repository_id=assertion.repository_id \
  --attribute-condition="assertion.repository_id=='$REPO_ID' && assertion.ref=='refs/heads/main'"
sleep 15
gcloud iam service-accounts add-iam-policy-binding $CI --role=roles/iam.workloadIdentityUser --format=none \
  --member=principalSet://iam.googleapis.com/projects/$N/locations/global/workloadIdentityPools/github/attribute.repository_id/$REPO_ID && echo "OK github sign-in"
grant() { gcloud projects add-iam-policy-binding $P --member=serviceAccount:$1 --role=roles/$2 --condition=None --format=none && echo "OK ${1%%@*} $2"; }
for r in datastore.user datastore.indexAdmin firebaserules.admin firebasehosting.admin cloudfunctions.admin run.admin \
         artifactregistry.admin secretmanager.viewer firebase.viewer serviceusage.serviceUsageConsumer; do grant $CI $r; done
for r in datastore.user firebaseauth.admin; do grant $WEB $r; done
grant $BUILD cloudbuild.builds.builder
for s in $WEB $BUILD $APPSPOT; do gcloud iam service-accounts add-iam-policy-binding $s --member=serviceAccount:$CI --role=roles/iam.serviceAccountUser --format=none && echo "OK act as ${s%%@*}"; done
gcloud storage buckets add-iam-policy-binding gs://$P-data --member=serviceAccount:$CI --role=roles/storage.objectAdmin --format=none && echo "OK bucket write"
gcloud storage buckets add-iam-policy-binding gs://$P-data --member=serviceAccount:$WEB --role=roles/storage.objectViewer --format=none && echo "OK bucket read"
gcloud secrets describe MONITOR_KEY --format=none 2>/dev/null || openssl rand -hex 24 | tr -d '\n' | gcloud secrets create MONITOR_KEY --data-file=-
gcloud secrets add-iam-policy-binding MONITOR_KEY --member=serviceAccount:$WEB --role=roles/secretmanager.secretAccessor --format=none && echo "OK monitor key"
# Firebase web app (sign-in needs one) and the hosting site
T=$(gcloud auth print-access-token)
api() { curl -s -X "$1" -H "Authorization: Bearer $T" -H "x-goog-user-project: $P" -H 'Content-Type: application/json' "$2" ${3:+-d "$3"}; }
api GET https://firebase.googleapis.com/v1beta1/projects/$P/webApps | grep -q appId || api POST https://firebase.googleapis.com/v1beta1/projects/$P/webApps '{"displayName":"Comet Hunter"}'
sleep 5
echo "web app: $(api GET https://firebase.googleapis.com/v1beta1/projects/$P/webApps | grep appId)"
api GET https://firebasehosting.googleapis.com/v1beta1/projects/$P/sites | grep -q '"name"' || api POST "https://firebasehosting.googleapis.com/v1beta1/projects/$P/sites?siteId=$P" '{}'
echo "site: $(api GET https://firebasehosting.googleapis.com/v1beta1/projects/$P/sites | grep defaultUrl)"
echo ALLDONE
