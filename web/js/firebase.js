// Optional Firebase layer. Loaded only when config.js has a Firebase apiKey, so the
// static site carries zero Firebase weight (and zero Firestore reads) for anonymous visitors.
//
// Read budget per signed-in session: 1 (role) + reviews for the candidates on screen
// (<= 60, chunked "in" queries) + own bookmarks / sweep requests on demand. No listeners,
// no polling: Firestore is read on explicit user actions only.
import { CONFIG } from "../config.js";

const SDK = "https://www.gstatic.com/firebasejs/11.0.2";
let fb = null;

export const firebaseEnabled = () => Boolean(CONFIG.firebase && CONFIG.firebase.apiKey);

async function sdk() {
  if (fb) return fb;
  const [app, auth, fs] = await Promise.all([
    import(`${SDK}/firebase-app.js`), import(`${SDK}/firebase-auth.js`), import(`${SDK}/firebase-firestore.js`),
  ]);
  const a = app.initializeApp(CONFIG.firebase);
  fb = { auth, fs, authI: auth.getAuth(a), db: fs.getFirestore(a), user: null, role: "viewer" };
  return fb;
}

export async function initAuth(onChange) {
  const f = await sdk();
  f.auth.onAuthStateChanged(f.authI, async (user) => {
    f.user = user;
    f.role = "viewer";
    if (user) {
      try {
        const snap = await f.fs.getDoc(f.fs.doc(f.db, "users", user.uid));
        f.role = snap.exists() ? snap.data().role || "viewer" : "viewer";
      } catch { /* rules deny => viewer */ }
    }
    onChange({ user, role: f.role });
  });
}

export async function signIn() {
  const f = await sdk();
  await f.auth.signInWithPopup(f.authI, new f.auth.GoogleAuthProvider());
}
export async function signOutUser() { const f = await sdk(); await f.auth.signOut(f.authI); }
export const canReview = () => Boolean(fb && fb.user && (fb.role === "reviewer" || fb.role === "admin"));
export const currentUser = () => (fb ? fb.user : null);

/** Team review state for a set of candidate ids (<= 30 ids per query, Firestore "in" limit). */
export async function fetchReviews(ids) {
  const f = await sdk();
  const out = {};
  for (let i = 0; i < ids.length; i += 30) {
    const q = f.fs.query(f.fs.collection(f.db, "candidates"), f.fs.where(f.fs.documentId(), "in", ids.slice(i, i + 30)));
    (await f.fs.getDocs(q)).forEach((d) => {
      const r = d.data().review;
      if (r && r.status) out[d.id] = { status: r.status, note: r.note || "", by: r.byName, at: r.at?.toDate?.().toISOString?.() || null };
    });
  }
  return out;
}

/** One write to the candidate (merge) + one append-only annotation, in a single batch. */
export async function saveReview(candidate, status, note) {
  const f = await sdk();
  if (!canReview()) throw new Error("Your account is not a reviewer yet.");
  const batch = f.fs.writeBatch(f.db);
  const review = { status, note: (note || "").slice(0, 500), by: f.user.uid, byName: f.user.displayName || "reviewer", at: f.fs.serverTimestamp() };
  batch.set(f.fs.doc(f.db, "candidates", candidate.id),
    { review, instrument: candidate.instrument, firstSeen: candidate.first, updatedAt: f.fs.serverTimestamp() }, { merge: true });
  batch.set(f.fs.doc(f.fs.collection(f.db, "annotations")),
    { candidateId: candidate.id, status, note: review.note, uid: f.user.uid, byName: review.byName, createdAt: f.fs.serverTimestamp(),
      score: candidate.score ?? null, tier: candidate.tier ?? null });
  await batch.commit();
}

export async function requestSweep({ instrument, start, end, note }) {
  const f = await sdk();
  if (!canReview()) throw new Error("Only reviewers can queue sweeps.");
  const ref = await f.fs.addDoc(f.fs.collection(f.db, "sweepRequests"), {
    instrument, start, end, note: (note || "").slice(0, 200), status: "queued",
    uid: f.user.uid, byName: f.user.displayName || "", createdAt: f.fs.serverTimestamp(),
  });
  return ref.id;
}

export async function mySweepRequests() {
  const f = await sdk();
  if (!f.user) return [];
  const q = f.fs.query(f.fs.collection(f.db, "sweepRequests"), f.fs.where("uid", "==", f.user.uid),
    f.fs.orderBy("createdAt", "desc"), f.fs.limit(10));
  return (await f.fs.getDocs(q)).docs.map((d) => ({ id: d.id, ...d.data() }));
}

export async function saveBookmark(b) {
  const f = await sdk();
  if (!f.user) throw new Error("Sign in to sync bookmarks.");
  await f.fs.setDoc(f.fs.doc(f.db, "users", f.user.uid, "bookmarks", b.id), { ...b, createdAt: f.fs.serverTimestamp() });
}

/** Deep-sky registry review (High-Priority Follow-Up, Submitted, Known Body, Artifact). Review map only. */
export async function saveDeepSkyReview(candidate, status, note) {
  const f = await sdk();
  if (!canReview()) throw new Error("Your account is not a reviewer yet.");
  await f.fs.setDoc(f.fs.doc(f.db, "deep_sky_candidates", candidate.id), {
    review: { status, note: (note || "").slice(0, 500), by: f.user.uid, byName: f.user.displayName || "reviewer", at: f.fs.serverTimestamp() },
  }, { merge: true });
}
