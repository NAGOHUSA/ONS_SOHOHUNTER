// The moving picture of a planet crossing its star, with its light curve underneath. Used by the Planets page and its free preview.
export function transit(box) {
  if (!box) return;
  box.innerHTML = `
        <svg viewBox="0 0 440 330" role="img" aria-label="A planet crosses its star while a graph of the star's brightness dips">
          <defs><radialGradient id="sg"><stop offset="0" stop-color="#fff3d6"/><stop offset=".6" stop-color="#ffcf7d"/><stop offset="1" stop-color="#ff9f3d"/></radialGradient></defs>
          <circle cx="220" cy="92" r="74" fill="url(#sg)"/>
          <circle id="dPlanet" cx="60" cy="104" r="14" fill="#0a0f1a" stroke="#8ab4ff" stroke-width="1.5"/>
          <line x1="30" y1="312" x2="420" y2="312" stroke="#2a3a54"/>
          <text x="30" y="206" fill="#8b9bb5" font-size="13">Brightness of the star</text><text x="420" y="326" fill="#8b9bb5" font-size="12" text-anchor="end">time</text>
          <path id="dGhost" fill="none" stroke="#2a3a54" stroke-width="2"/><path id="dLine" fill="none" stroke="#ffb347" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>
          <circle id="dDot" r="5" fill="#ffb347"/>
        </svg>
        <label>Planet size <input type="range" id="dSize" min="4" max="26" value="14" aria-label="Planet size"><button class="chip" id="dPlay" aria-pressed="true">Pause</button></label>`;
  const $ = (s) => box.querySelector(s);
  const R = 74, cx = 220, cy = 92, py = 104, x0 = 50, x1 = 390, gy = 226, planet = $("#dPlanet"), size = $("#dSize"), play = $("#dPlay");
  const cover = (x, r) => {                                  // hidden part of the star's disk (0 to 1)
    const d = Math.hypot(x - cx, py - cy);
    if (d >= R + r) return 0; if (d <= R - r) return (r / R) ** 2;
    const a = Math.acos((d * d + r * r - R * R) / (2 * d * r)), b = Math.acos((d * d + R * R - r * r) / (2 * d * R));
    return (r * r * (a - Math.sin(2 * a) / 2) + R * R * (b - Math.sin(2 * b) / 2)) / (Math.PI * R * R);
  };
  let t = 0.15, last = 0, on = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  const pathTo = (u, r) => { let s = ""; for (let i = 0; i <= 120 * u; i++) { const x = x0 + (x1 - x0) * i / 120; s += `${i ? "L" : "M"}${x.toFixed(1)} ${(gy + cover(x, r) * 620).toFixed(1)}`; } return s; };
  const draw = () => {
    const r = +size.value, x = x0 + (x1 - x0) * t;
    planet.setAttribute("cx", x); planet.setAttribute("r", r); $("#dGhost").setAttribute("d", pathTo(1, r)); $("#dLine").setAttribute("d", pathTo(t, r));
    $("#dDot").setAttribute("cx", x); $("#dDot").setAttribute("cy", gy + cover(x, r) * 620);
  };
  const label = () => { play.textContent = on ? "Pause" : "Play"; play.setAttribute("aria-pressed", on); };
  const tick = (now) => { if (on) { t += Math.min(50, now - last) / 7000; if (t > 1) t = 0; draw(); requestAnimationFrame(tick); } last = now; };
  play.onclick = () => { on = !on; label(); if (on) requestAnimationFrame((n) => { last = n; tick(n); }); };
  size.oninput = draw;
  if (!on) t = 0.62;
  label(); draw(); if (on) requestAnimationFrame((n) => { last = n; tick(n); });
}
