// ==UserScript==
// @name         ONS Comet Hunter: Sungrazer report filler
// @namespace    https://comets.ournightsky.us
// @version      1.0.0
// @description  Fills the Sungrazer Project report form with a candidate prepared on comets.ournightsky.us. You still answer the math question and press Save.
// @match        https://sungrazer.nrl.navy.mil/report*
// @match        https://sungrazer.nrl.navy.mil/index.php/report*
// @run-at       document-idle
// @grant        none
// @downloadURL  https://comets.ournightsky.us/sungrazer-fill.user.js
// @updateURL    https://comets.ournightsky.us/sungrazer-fill.user.js
// ==/UserScript==
(function () {
  "use strict";
  // Only act when the Comet Hunter opened this page with a prepared report.
  if (!/[#&]ons=/.test(location.hash)) return;
  var s = document.createElement("script");
  s.src = "https://comets.ournightsky.us/js/sungrazer-fill.js?v=" + Math.floor(Date.now() / 36e5);
  document.head.appendChild(s);
})();
