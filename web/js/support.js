// "Buy me a coffee": a strip above the footer on every page, plus a popup shown once
// per browser on the first visit. The address is CONFIG.links.support; if it changes,
// regenerate support-qr.svg too (the QR image encodes the same address).
import { CONFIG } from "../config.js";

const KEY = "ons.support.seen";
const DELAY_MS = 4000;                       // let the page load and be seen first
const url = CONFIG.links.support;

if (url) {
  addStrip();
  if (!seen()) setTimeout(showPopup, DELAY_MS);
}

function seen() { try { return !!localStorage.getItem(KEY); } catch { return true; } }   // storage blocked: never nag
function markSeen() { try { localStorage.setItem(KEY, new Date().toISOString()); } catch { /* private mode */ } }

function fill(el) {
  el.querySelectorAll("[data-support]").forEach((a) => { a.href = url; a.target = "_blank"; a.rel = "noopener"; });
  return el;
}

function addStrip() {
  const el = document.createElement("section");
  el.className = "support";
  el.id = "support";
  el.setAttribute("aria-labelledby", "supportTitle");
  el.innerHTML = `
    <a data-support class="qr"><img src="support-qr.svg" width="112" height="112" alt="QR code for Our Night Sky on Buy Me a Coffee"></a>
    <div><h2 id="supportTitle">Enjoying Comet Hunter?</h2>
      <p>It is free to use. If it helps you hunt, you can buy me a coffee.</p>
      <div class="row"><a data-support class="btn">☕ Buy me a coffee</a><a data-support class="addr">${url.replace(/^https?:\/\//, "")}</a></div>
    </div>`;
  document.querySelector("footer.foot").before(fill(el));
}

function showPopup() {
  // Wait for a visible tab, and never cover another dialog (e.g. a Sungrazer report in progress).
  if (document.hidden || document.querySelector("dialog[open]")) { setTimeout(showPopup, DELAY_MS); return; }
  if (seen()) return;                        // another tab showed it meanwhile
  const d = document.createElement("dialog");
  d.className = "dlg support-dlg";
  d.setAttribute("aria-labelledby", "supportDlgTitle");
  d.innerHTML = `
    <h2 id="supportDlgTitle">Welcome to Comet Hunter</h2>
    <p>I'm Greg, and I build this free comet-hunting workbench as part of Our Night Sky. If you'd like to support it, you can buy me a coffee.</p>
    <a data-support class="qr"><img src="support-qr.svg" width="168" height="168" alt="QR code for Our Night Sky on Buy Me a Coffee"><span>Scan with your phone</span></a>
    <a data-support class="btn" autofocus>☕ Buy me a coffee</a>
    <button type="button" class="btn ghost">Start hunting</button>`;
  fill(d);
  d.addEventListener("click", (e) => { if (e.target === d || e.target.closest("button, a")) d.close(); });
  d.addEventListener("keydown", (e) => e.stopPropagation());   // keep the viewer's shortcuts (Space, arrows) out
  d.addEventListener("close", () => d.remove());
  document.body.append(d);
  d.showModal();
  markSeen();
}
