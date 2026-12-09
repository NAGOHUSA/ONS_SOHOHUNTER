"""Optional Firestore bridge for the pipeline (server side).

Only imported by ``sync`` and ``sweep-queue``; the detection pipeline never
needs Firebase. Uses Application Default Credentials, which in GitHub
Actions come from Workload Identity Federation (no service-account key).

Write budget: one ``runs`` doc per instrument per run plus one doc per
candidate at or above ``min_tier`` (typically 0-15). At 6 runs/day that is
well under 300 writes/day against a Spark quota of 20,000.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

TIERS = {"weak": 0, "possible": 1, "strong": 2}


class FirestoreSync:
    def __init__(self, project: str | None = None):
        try:
            from google.cloud import firestore  # type: ignore
        except ImportError as e:                # pragma: no cover
            raise SystemExit("google-cloud-firestore is not installed: pip install -r requirements-firebase.txt") from e
        self._fs = firestore
        self.db = firestore.Client(project=project)

    # -- pipeline -> Firestore ------------------------------------------------
    def push_report(self, report: dict, min_tier: str = "possible") -> int:
        """Upsert the run summary and its reviewable candidates. Machine
        fields live under ``auto`` so a re-run can never overwrite a human
        decision stored in ``review``."""
        batch = self.db.batch()
        n = 0
        batch.set(self.db.collection("runs").document(report["run_id"]), {
            "instrument": report["instrument"], "window": report["window"], "summary": report["summary"],
            "calibration": report["calibration"], "knownChecks": report["known_checks"],
            "generatedAt": self._fs.SERVER_TIMESTAMP})
        for c in report["candidates"]:
            if TIERS.get(c["tier"], 0) < TIERS[min_tier] and c["class"] == "candidate":
                continue
            auto: dict[str, Any] = {k: c[k] for k in ("instrument", "class", "tier", "score", "flags", "n", "first", "last",
                                                      "motion", "group", "match", "evidence", "breakdown")}
            auto.update(runId=report["run_id"], strip=(c.get("strip") or {}).get("file"),
                        sungrazerLines=c["sungrazer_lines"][:40])
            batch.set(self.db.collection("candidates").document(c["id"]),
                      {"auto": auto, "instrument": c["instrument"], "firstSeen": c["first"],
                       "updatedAt": self._fs.SERVER_TIMESTAMP}, merge=True)
            n += 1
            if n % 400 == 0:                    # Firestore batch limit is 500 writes
                batch.commit()
                batch = self.db.batch()
        batch.commit()
        return n

    # -- Firestore -> static JSON ---------------------------------------------
    def export_reviews(self, days: int = 45) -> dict:
        """Human review state for the public site. Exported to a static file
        so anonymous visitors cost zero Firestore reads."""
        since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
        out = {}
        q = self.db.collection("candidates").where("firstSeen", ">=", since)
        for doc in q.stream():
            d = doc.to_dict()
            r = d.get("review")
            if r and r.get("status"):
                out[doc.id] = {"status": r["status"], "by": r.get("byName"), "note": (r.get("note") or "")[:280],
                               "at": r["at"].isoformat() if hasattr(r.get("at"), "isoformat") else r.get("at")}
        return {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "reviews": out}

    def export_known_objects(self) -> dict | None:
        objs = []
        for doc in self.db.collection("knownObjects").limit(200).stream():
            d = doc.to_dict()
            if d.get("positions"):
                objs.append({"name": d.get("name", doc.id), "instrument": d.get("instrument"), "ref": d.get("ref"),
                             "note": d.get("note"), "positions": d["positions"]})
        meta = self.db.collection("meta").document("horizons").get()
        return {"objects": objs, "horizons": (meta.to_dict() or {}).get("bodies", {}) if meta.exists else {}}

    # -- sweep queue ------------------------------------------------------------
    def claim_sweep_requests(self, limit: int = 2) -> list[dict]:
        """Oldest queued requests, marked running in a transaction so two
        overlapping workflow runs cannot both take the same one."""
        claimed = []
        q = self.db.collection("sweepRequests").where("status", "==", "queued").order_by("createdAt").limit(limit)
        for snap in q.stream():
            ref = snap.reference

            @self._fs.transactional
            def take(tx, ref=ref):
                cur = ref.get(transaction=tx)
                if cur.exists and cur.get("status") == "queued":
                    tx.update(ref, {"status": "running", "startedAt": self._fs.SERVER_TIMESTAMP})
                    return cur.to_dict()
                return None

            d = take(self.db.transaction())
            if d:
                claimed.append({"id": snap.id, **d})
        return claimed

    def finish_sweep_request(self, rid: str, status: str, result: dict) -> None:
        self.db.collection("sweepRequests").document(rid).update(
            {"status": status, "result": result, "finishedAt": self._fs.SERVER_TIMESTAMP})
