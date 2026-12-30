// Your marks on results. The stored ids are confirmed / probable / artifact / duplicate; people see the labels below.
// Three layers, later wins: published reviews.json (everyone) < Firestore (signed-in reviewers) < this browser.
const KEY = "ons-hunter-reviews-v2";
const BM_KEY = "ons-hunter-bookmarks-v2";

export const STATUSES = [
  { id: "confirmed", label: "Looks real", hint: "There in five or more pictures in a row", key: "1" },
  { id: "probable", label: "Maybe", hint: "Needs more pictures or a second opinion", key: "2" },
  { id: "artifact", label: "Not real", hint: "A particle hit, a cloud from the Sun, a star or noise", key: "3" },
  { id: "duplicate", label: "Duplicate", hint: "Same object as another result or an existing report", key: "4" },
];
export const markName = (id) => STATUSES.find((s) => s.id === id)?.label || id;

function read(key) {
  try { return JSON.parse(localStorage.getItem(key) || "{}"); } catch { return {}; }
}
function write(key, obj) {
  try { localStorage.setItem(key, JSON.stringify(obj)); return true; } catch { return false; }   // private mode / quota
}

export class ReviewStore {
  constructor() {
    this.published = {};
    this.remote = {};
    this.local = read(KEY);
    this.listeners = new Set();
  }
  reload() { this.local = read(KEY); this.emit(); }
  setPublished(map) { this.published = map || {}; this.emit(); }
  setRemote(map) { this.remote = { ...this.remote, ...map }; this.emit(); }
  get(id) { return this.local[id] || this.remote[id] || this.published[id] || null; }
  origin(id) { return this.local[id] ? "this browser" : this.remote[id] ? "team" : this.published[id] ? "published" : null; }
  setLocal(id, status, note, snapshot) {
    if (!status) delete this.local[id];
    else this.local[id] = { status, note: note || "", at: new Date().toISOString(), snapshot };
    write(KEY, this.local);
    this.emit();
  }
  all() {
    const ids = new Set([...Object.keys(this.published), ...Object.keys(this.remote), ...Object.keys(this.local)]);
    return [...ids].map((id) => ({ id, ...this.get(id), origin: this.origin(id) })).sort((a, b) => (b.at || "").localeCompare(a.at || ""));
  }
  onChange(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  emit() { this.listeners.forEach((fn) => fn()); }
}

export const bookmarks = {
  list() { return Object.values(read(BM_KEY)).sort((a, b) => b.at.localeCompare(a.at)); },
  add(b) { const all = read(BM_KEY); const id = b.id || `bm-${Date.now()}`; all[id] = { ...b, id, at: new Date().toISOString() }; write(BM_KEY, all); return id; },
  remove(id) { const all = read(BM_KEY); delete all[id]; write(BM_KEY, all); },
};

export function download(name, text, type = "application/json") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

export function toCsv(rows) {
  const cols = ["id", "status", "note", "at", "origin", "instrument", "score", "tier", "first", "speed_px_h"];
  const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  return [cols.join(","), ...rows.map((r) => cols.map((c) => esc(r[c] ?? r.snapshot?.[c])).join(","))].join("\n");
}
