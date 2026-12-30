// Run: npx firebase-tools emulators:exec --only firestore --project demo-comet "node functions/test/rules.mjs"
import { readFileSync } from "node:fs";
import { initializeTestEnvironment, assertFails, assertSucceeds } from "@firebase/rules-unit-testing";
import { doc, getDoc, setDoc, updateDoc, getDocs, query, collection, limit } from "firebase/firestore";
const env = await initializeTestEnvironment({ projectId: "demo-comet", firestore: { rules: readFileSync(new URL("../../firestore.rules", import.meta.url), "utf8") } });
await env.withSecurityRulesDisabled(async (c) => {
  for (const p of ["members/a", "members/b", "candidates/a", "deep_sky_candidates/a", "runs/a", "annotations/a", "site/config", "admin_log/a"]) await setDoc(doc(c.firestore(), p), { x: 1 });
  await setDoc(doc(c.firestore(), "users/r"), { role: "reviewer" });
});
const db = (u) => (u ? env.authenticatedContext(u) : env.unauthenticatedContext()).firestore();
let n = 0; const ok = async (p) => { await assertSucceeds(p); n++; }, no = async (p) => { await assertFails(p); n++; };
await ok(getDoc(doc(db("a"), "members/a"))); await no(getDoc(doc(db("a"), "members/b"))); await no(getDoc(doc(db(), "members/a")));
await no(updateDoc(doc(db("a"), "members/a"), { x: 2 })); await no(getDocs(query(collection(db("a"), "members"), limit(5))));
for (const p of ["site/config", "admin_log/a"]) { await no(getDoc(doc(db("a"), p))); await no(getDoc(doc(db("r"), p))); }
for (const c of ["candidates", "deep_sky_candidates", "runs", "annotations"]) {
  await no(getDoc(doc(db(), `${c}/a`))); await no(getDocs(query(collection(db(), c), limit(10))));
  await no(getDoc(doc(db("a"), `${c}/a`))); await no(getDocs(query(collection(db("a"), c), limit(10))));
  await ok(getDoc(doc(db("r"), `${c}/a`))); await ok(getDocs(query(collection(db("r"), c), limit(10)))); await no(updateDoc(doc(db("a"), `${c}/a`), { x: 2 }));
}
console.log(`rules: ${n} checks passed`); await env.cleanup(); process.exit(0);
