// Path safety for the data gate. Every signed-in member may read everything under data/.
"use strict";

/** Reject anything that is not a plain relative path. Returns null when unsafe. */
function cleanPath(raw) {
  let p;
  try { p = decodeURIComponent(raw); } catch { return null; }
  p = p.replace(/^\/+/, "");
  if (!/^[A-Za-z0-9_\-./]+$/.test(p) || p.split("/").some((s) => s === "" || s === "." || s === "..")) return null;
  return p;
}

module.exports = { cleanPath };
