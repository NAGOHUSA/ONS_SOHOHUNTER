/*
 * ONS Comet Hunter -> Sungrazer report form filler.
 *
 * Runs ON https://sungrazer.nrl.navy.mil/report, loaded by the userscript
 * (sungrazer-fill.user.js) or the bookmarklet on comets.ournightsky.us/sungrazer.html.
 * It reads the report prepared by the Comet Hunter from the URL fragment
 * (#ons=<base64url JSON>; fragments never reach the server), fills every field,
 * adds as many position rows as needed, then stops.
 *
 * It deliberately does NOT answer the math question, does NOT touch the hidden
 * "leave this field blank" trap, and does NOT press Preview or Save. Those stay
 * with the person filing the report: the Sungrazer Project relies on a human
 * vouching for every report.
 */
(function () {
  "use strict";
  if (window.__onsSungrazerFillRunning) return;
  window.__onsSungrazerFillRunning = true;

  var BANNER_ID = "ons-fill-banner";

  function banner(html, kind) {
    var b = document.getElementById(BANNER_ID);
    if (!b) {
      b = document.createElement("div");
      b.id = BANNER_ID;
      b.style.cssText = "position:fixed;z-index:99999;left:50%;top:12px;transform:translateX(-50%);max-width:640px;width:calc(100% - 24px);" +
        "font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;padding:12px 16px;border-radius:10px;box-shadow:0 8px 28px rgba(0,0,0,.35);";
      document.body.appendChild(b);
    }
    var colors = { ok: ["#0f2a1a", "#7ee0a1"], warn: ["#2e2108", "#ffb347"], err: ["#2e0e0e", "#ff7a7a"], info: ["#0d1626", "#8ab4ff"] }[kind || "info"];
    b.style.background = colors[0];
    b.style.color = "#e8eef8";
    b.style.border = "1px solid " + colors[1];
    b.innerHTML = '<b style="color:' + colors[1] + '">Comet Hunter</b> &middot; ' + html +
      ' <a href="#" style="float:right;color:#8b9bb5;text-decoration:none" onclick="this.parentNode.remove();return false">&times;</a>';
  }

  function decode() {
    var m = /[#&]ons=([A-Za-z0-9_-]+)/.exec(location.hash);
    if (!m) return null;
    try {
      var b64 = m[1].replace(/-/g, "+").replace(/_/g, "/");
      while (b64.length % 4) b64 += "=";
      var bin = atob(b64), bytes = new Uint8Array(bin.length);
      for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      return JSON.parse(new TextDecoder().decode(bytes));
    } catch (e) {
      return null;
    }
  }

  function byName(name) { return document.querySelector('[name="' + name.replace(/"/g, '\\"') + '"]'); }

  function setValue(el, value) {
    if (!el) return false;
    var proto = el.tagName === "SELECT" ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
    var setter = Object.getOwnPropertyDescriptor(proto, "value").set;
    setter.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
    el.style.outline = "2px solid #7ee0a1";
    return true;
  }

  /** Choose a <select> option by value or visible text (case-insensitive). */
  function setSelect(name, wanted) {
    var el = byName(name);
    if (!el || wanted == null || wanted === "") return false;
    var w = String(wanted).trim().toLowerCase();
    for (var i = 0; i < el.options.length; i++) {
      var o = el.options[i];
      if (o.value.toLowerCase() === w || o.text.trim().toLowerCase() === w) return setValue(el, o.value);
    }
    return false;
  }

  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

  async function waitFor(fn, ms) {
    var t0 = Date.now();
    while (Date.now() - t0 < ms) {
      var v = fn();
      if (v) return v;
      await sleep(120);
    }
    return null;
  }

  /** Drupal's "Add another item" is an AJAX button bound to mousedown; a click would submit the page. */
  async function addFrameRow(index) {
    var btn = byName("field_frames_add_more");
    if (!btn) return false;
    if (window.jQuery) window.jQuery(btn).trigger("mousedown");
    else btn.dispatchEvent(new MouseEvent("mousedown", { bubbles: true }));
    return !!(await waitFor(function () { return byName("field_frames[" + index + "][frametime]"); }, 15000));
  }

  function fillTop(p) {
    var miss = [];
    if (!setSelect("field_contributor[0][value]", p.contributor)) {
      setSelect("field_contributor[0][value]", "NEW USER");
      miss.push("'" + p.contributor + "' is not on their contributor list yet, so NEW USER was chosen and your name was added to the note to admin");
    }
    if (!setSelect("field_sighting_type", p.sighting)) miss.push("sighting type");
    if (!setValue(byName("field_report_date[0][value][date]"), p.date)) miss.push("date");
    if (!setSelect("field_camera", p.camera)) miss.push("camera");
    if (!setSelect("field_image_size", p.size || "1024x1024")) miss.push("image size");
    if (!setSelect("field_your_0_0_position_", p.origin || "Upper Left")) miss.push("(0,0) position");
    if (p.group) { if (!setSelect("field_comet_group", p.group)) miss.push("comet group"); }
    if (p.ref && p.ref.date) {
      setValue(byName("field_time_referenced[0][value][date]"), p.ref.date);
      setValue(byName("field_time_referenced[0][value][time]"), p.ref.time || "00:00:00");
    }
    // Filed as NEW USER: put the real name in the admin note so the report can still be credited.
    var note = p.note || "";
    if (miss.length && p.contributor && !/new user/i.test(p.contributor) && note.indexOf(p.contributor) < 0) {
      note = ("Reported by " + p.contributor + " (contributor request pending). " + note).slice(0, 250);
    }
    if (note) setValue(byName("field_note_to_admin[0][value]"), note);
    return miss;
  }

  function fillFrames(frames) {
    var done = 0;
    frames.forEach(function (f, i) {
      var ok = setValue(byName("field_frames[" + i + "][frametime]"), f[0]);
      ok = setValue(byName("field_frames[" + i + "][xpos]"), String(f[1])) && ok;
      ok = setValue(byName("field_frames[" + i + "][ypos]"), String(f[2])) && ok;
      if (ok) done++;
    });
    return done;
  }

  async function run() {
    var p = decode();
    if (!p) {
      banner("No report data on this page. Open the form from a candidate on " +
        '<a style="color:#8ab4ff" href="https://comets.ournightsky.us/">comets.ournightsky.us</a> with “Report to Sungrazer”.', "warn");
      return;
    }
    if (!byName("field_frames[0][frametime]")) {
      banner("This page does not show the Sungrazer report form (signed out of the form, or the site changed). Nothing was filled.", "err");
      return;
    }
    banner("Filling the report…", "info");
    var frames = (p.frames || []).slice(0, 40);
    var miss = fillTop(p);
    for (var i = 1; i < frames.length; i++) {
      if (byName("field_frames[" + i + "][frametime]")) continue;
      banner("Adding position row " + (i + 1) + " of " + frames.length + "…", "info");
      if (!(await addFrameRow(i))) { miss.push("could only add " + i + " position rows"); break; }
    }
    await sleep(300);
    fillTop(p);                                   // re-assert after the AJAX rebuilds
    var filled = fillFrames(frames);
    var cap = document.getElementById("edit-captcha-response") || byName("captcha_response");
    if (cap) {
      cap.style.outline = "3px solid #ffb347";
      cap.scrollIntoView({ behavior: "smooth", block: "center" });
      setTimeout(function () { cap.focus(); }, 400);
    }
    var msg = "Filled " + filled + " of " + frames.length + " positions for " + p.camera + " " + p.date +
      (p.id ? " (" + p.id + ")" : "") + ". <b>Check the fields, answer the math question, click Preview, then Save.</b>";
    if (miss.length) msg += '<br><span style="color:#ffb347">Check by hand: ' + miss.join("; ") + ".</span>";
    banner(msg, miss.length ? "warn" : "ok");
    // A clean fill removes the data from the address bar; after a partial fill it stays, so a reload retries.
    if (!miss.length && filled === frames.length) {
      try { history.replaceState(null, "", location.pathname + location.search); } catch (e) { /* harmless */ }
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", run);
  else run();
})();
