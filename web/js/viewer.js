// Multi-frame inspector: Blink / Difference / Background-subtracted / Rock playback,
// zoom + pan, stretch, pixel readout, click-to-centroid measurements and overlays.
//
// All image maths is done with canvas compositing (GPU, no pixel loops), so it also
// works on cross-origin frames that the browser will not let us read back. Pixel
// read-back (value under cursor, sub-pixel centroid) is used when the frame allows it.

const SIZE = 1024;
const GROUP_COLOR = { Kreutz: "#ffb347", Meyer: "#7ad7f0", Marsden: "#c792ea", Kracht: "#9ad67a" };

export class Viewer {
  constructor(stage) {
    this.stage = stage;
    this.canvas = stage.querySelector("canvas.img");
    this.overlay = stage.querySelector("canvas.ovl");
    this.ctx = this.canvas.getContext("2d");
    this.octx = this.overlay.getContext("2d");
    this.work = makeCanvas();          // composed image at native resolution
    this.tmp = makeCanvas();
    this.mean = null;                  // running-mean background (built on demand)
    this.frames = [];
    this.cache = new Map();            // index -> {img, readable}
    this.listeners = {};
    this.state = {
      i: 0, mode: "normal", lag: 1, play: "off", fps: 6, range: null,
      black: 0, white: 1, invert: false, zoom: 1, cx: SIZE / 2, cy: SIZE / 2,
      show: { tracks: true, known: true, corridors: false, rings: true, measures: true },
    };
    this.report = null;
    this.selected = null;
    this.candidates = [];
    this.measures = [];                // [{i, t, x, y}]
    this.tool = "pan";
    this.timer = null;
    this.dir = 1;
    this._bind();
    this._resize();
    new ResizeObserver(() => this._resize()).observe(stage);
  }

  on(evt, fn) { (this.listeners[evt] ||= []).push(fn); }
  emit(evt, data) { (this.listeners[evt] || []).forEach((fn) => fn(data)); }

  // ---- data -------------------------------------------------------------
  /** frames: [{t, url, src, quality}]; urlFor(frame) -> [{url, cors}] tried in order
   *  (mirrored copy first: pixel-readable; upstream original last: display only). */
  setFrames(frames, report, urlFor) {
    this.stop();
    this.frames = frames.map((f) => ({ ...f, sources: urlFor(f), ms: Date.parse(f.t) }));
    this.cache.clear();
    this.mean = null;
    this.report = report || null;
    this.measures = [];
    this.state.i = Math.max(0, this.frames.length - 1);
    this.state.range = null;
    this.emit("measures", this.measures);
    this.render();
  }
  setCandidates(list, selected) { this.candidates = list || []; this.selected = selected || null; this.drawOverlay(); }

  async load(i) {
    if (i < 0 || i >= this.frames.length) return null;
    if (this.cache.has(i)) return this.cache.get(i);
    const p = (async () => {
      for (const src of this.frames[i].sources || []) {
        try { return { img: await loadImage(src.url, src.cors), readable: Boolean(src.cors) }; } catch { /* try the next source */ }
      }
      return { img: null, readable: false, failed: true };
    })();
    this.cache.set(i, p);
    if (this.cache.size > 60) this.cache.delete(this.cache.keys().next().value);
    return p;
  }

  // ---- rendering ----------------------------------------------------------
  async render() {
    const s = this.state;
    const token = (this._token = (this._token || 0) + 1);
    const cur = await this.load(s.i);
    if (token !== this._token) return;                    // a newer render superseded this one
    const w = this.work.getContext("2d");
    w.globalCompositeOperation = "source-over";
    w.globalAlpha = 1;
    w.fillStyle = "#000";
    w.fillRect(0, 0, SIZE, SIZE);
    this.readable = Boolean(cur && cur.readable);
    if (!cur || !cur.img) {
      this._blit();
      this.emit("frame", { ...this.info(), failed: true });
      return;
    }
    let ref = null;
    if (s.mode === "diff") ref = await this.load(s.i - s.lag);
    if (s.mode === "bgsub") ref = this.mean ? { img: this.mean, readable: this.meanReadable } : null;
    if (token !== this._token) return;
    w.drawImage(cur.img, 0, 0, SIZE, SIZE);
    if (ref && ref.img) {
      // signed difference centred on mid-grey: 0.5*cur + 0.5*(1 - ref)
      const t = this.tmp.getContext("2d");
      t.globalCompositeOperation = "source-over";
      t.drawImage(ref.img, 0, 0, SIZE, SIZE);
      t.globalCompositeOperation = "difference";
      t.fillStyle = "#fff";
      t.fillRect(0, 0, SIZE, SIZE);
      w.globalAlpha = 0.5;
      w.drawImage(this.tmp, 0, 0);
      w.globalAlpha = 1;
      this.readable = this.readable && ref.readable;
    }
    this._blit();
    this.emit("frame", this.info());
    this.load(s.i + 1); this.load(s.i - 1);               // warm neighbours
  }

  _blit() {
    const s = this.state, c = this.ctx, W = this.canvas.width;
    const k = (W / SIZE) * s.zoom;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = "#05070b";
    c.fillRect(0, 0, W, W);
    c.imageSmoothingEnabled = s.zoom < 2;
    c.setTransform(k, 0, 0, k, W / 2 - s.cx * k, W / 2 - s.cy * k);
    c.drawImage(this.work, 0, 0);
    // stretch as a CSS filter on the element: out = (in - B) / (W - B)
    const span = Math.max(s.white - s.black, 0.004);
    const con = 1 + (2 * s.black) / span;
    const bri = 1 / (span * con);
    // grayscale first: upstream NASA frames are colour-mapped, our mirrored copies are already grey
    this.canvas.style.filter = `grayscale(1) brightness(${bri.toFixed(4)}) contrast(${con.toFixed(4)})${s.invert ? " invert(1)" : ""}`;
    this.drawOverlay();
  }

  toScreen(x, y) {
    const k = (this.overlay.width / SIZE) * this.state.zoom;
    return [this.overlay.width / 2 + (x - this.state.cx) * k, this.overlay.height / 2 + (y - this.state.cy) * k];
  }
  toImage(px, py) {
    const r = this.overlay.getBoundingClientRect();
    const k = (r.width / SIZE) * this.state.zoom;
    return [this.state.cx + (px - r.left - r.width / 2) / k, this.state.cy + (py - r.top - r.height / 2) / k];
  }

  drawOverlay() {
    const o = this.octx, s = this.state, W = this.overlay.width, dpr = W / this.overlay.clientWidth || 1;
    o.setTransform(1, 0, 0, 1, 0, 0);
    o.clearRect(0, 0, W, W);
    const cal = this.report && this.report.calibration;
    const f = this.frames[s.i];
    o.lineWidth = 1.2 * dpr;
    o.font = `${11 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    const line = (pts, color, dash) => {
      o.beginPath();
      pts.forEach(([x, y], n) => { const [sx, sy] = this.toScreen(x, y); n ? o.lineTo(sx, sy) : o.moveTo(sx, sy); });
      o.strokeStyle = color; o.setLineDash(dash || []); o.stroke(); o.setLineDash([]);
    };
    const label = (x, y, text, color) => {
      const [sx, sy] = this.toScreen(x, y);
      o.fillStyle = "rgba(5,7,11,.72)";
      o.fillRect(sx + 8 * dpr, sy - 15 * dpr, o.measureText(text).width + 8 * dpr, 16 * dpr);
      o.fillStyle = color; o.fillText(text, sx + 12 * dpr, sy - 3 * dpr);
    };
    const ring = (x, y, r, color, dash) => {
      const [sx, sy] = this.toScreen(x, y);
      o.beginPath(); o.arc(sx, sy, r, 0, Math.PI * 2); o.strokeStyle = color; o.setLineDash(dash || []); o.stroke(); o.setLineDash([]);
    };

    if (cal && s.show.rings) {
      const [cx, cy] = cal.sun_center, k = (W / SIZE) * s.zoom;
      const steps = this.report.instrument === "C2" ? [3, 4, 5, 6] : this.report.instrument === "C3" ? [5, 10, 15, 20, 25] : [5, 10, 15, 20];
      for (const n of steps) {
        ring(cx, cy, n * cal.rsun_px * k, "rgba(160,180,210,.22)", [3 * dpr, 5 * dpr]);
        const [sx, sy] = this.toScreen(cx, cy - n * cal.rsun_px);
        o.fillStyle = "rgba(160,180,210,.55)"; o.fillText(`${n} R☉`, sx + 4 * dpr, sy - 3 * dpr);
      }
    }
    if (this.report && s.show.corridors) {
      for (const [g, members] of Object.entries(this.report.corridors || {})) {
        members.forEach((m, n) => line(m.path, hexA(GROUP_COLOR[g] || "#fff", n ? 0.28 : 0.75), [6 * dpr, 4 * dpr]));
        const p = members[0].path[Math.floor(members[0].path.length * 0.15)];
        if (p) label(p[0], p[1], g, GROUP_COLOR[g] || "#fff");
      }
    }
    if (this.report && s.show.known && f) {
      for (const k of this.report.known || []) {
        const p = interp(k.positions, f.ms);
        if (!p) continue;
        const color = k.kind === "report" ? "#7ee0a1" : k.kind === "star" ? "#8fa3bf" : "#f6d365";
        ring(p[0], p[1], 9 * dpr, color);
        label(p[0], p[1], k.kind === "report" ? "reported" : k.name, color);
      }
    }
    if (s.show.tracks && f) {
      for (const c of this.candidates) {
        const sel = this.selected && c.id === this.selected.id;
        if (!sel && c.tier === "weak") continue;
        const color = sel ? "#ffffff" : c.class !== "candidate" ? "#7ee0a1" : c.tier === "strong" ? "#ffb347" : "#8ab4ff";
        if (sel) line(c.positions.map((p) => [p.x, p.y]), hexA(color, 0.55));
        const p = trackAt(c, this.report, f.ms);
        if (p) {
          const [sx, sy] = this.toScreen(p[0], p[1]);
          const r = (sel ? 13 : 9) * dpr;
          o.strokeStyle = color; o.lineWidth = (sel ? 1.8 : 1.2) * dpr;
          o.beginPath();                                  // open reticle: never covers the object itself
          for (const a of [0, 1, 2, 3]) { o.moveTo(sx + Math.cos(a * Math.PI / 2) * r, sy + Math.sin(a * Math.PI / 2) * r); o.lineTo(sx + Math.cos(a * Math.PI / 2) * r * 1.9, sy + Math.sin(a * Math.PI / 2) * r * 1.9); }
          o.stroke(); o.lineWidth = 1.2 * dpr;
          if (sel) label(p[0], p[1], `${c.score.toFixed(0)} · ${c.method === "stacked" ? "stacked path" : p[2] ? "detected" : "predicted"}`, color);
        }
      }
    }
    if (s.show.measures && this.measures.length) {
      line(this.measures.map((m) => [m.x, m.y]), "rgba(255,95,162,.6)");
      for (const m of this.measures) {
        const [sx, sy] = this.toScreen(m.x, m.y);
        o.strokeStyle = m.i === s.i ? "#ff5fa2" : "rgba(255,95,162,.55)";
        o.beginPath(); o.moveTo(sx - 7 * dpr, sy); o.lineTo(sx + 7 * dpr, sy); o.moveTo(sx, sy - 7 * dpr); o.lineTo(sx, sy + 7 * dpr); o.stroke();
      }
    }
  }

  info() {
    const s = this.state, f = this.frames[s.i];
    return { i: s.i, n: this.frames.length, frame: f, mode: s.mode, readable: this.readable, play: s.play };
  }

  // ---- controls -----------------------------------------------------------
  set(patch) { Object.assign(this.state, patch); this._clampView(); this.render(); }
  setShow(key, on) { this.state.show[key] = on; this.drawOverlay(); }
  go(i) { const n = this.frames.length; if (!n) return; this.state.i = Math.max(0, Math.min(n - 1, i)); this.render(); }
  step(d) { this.go(this.state.i + d); }
  setStretch(black, white) { this.state.black = black; this.state.white = white; this._blit(); }
  zoomAt(factor, ix, iy) {
    const s = this.state, z = Math.max(1, Math.min(16, s.zoom * factor));
    if (ix != null) { s.cx = ix + (s.cx - ix) * (s.zoom / z); s.cy = iy + (s.cy - iy) * (s.zoom / z); }
    s.zoom = z; this._clampView(); this._blit(); this.emit("view", s);
  }
  resetView() { Object.assign(this.state, { zoom: 1, cx: SIZE / 2, cy: SIZE / 2 }); this._blit(); this.emit("view", this.state); }
  focus(x, y, zoom = 4) { Object.assign(this.state, { zoom, cx: x, cy: y }); this._clampView(); this._blit(); this.emit("view", this.state); }
  _clampView() {
    const s = this.state, half = SIZE / (2 * s.zoom);
    s.cx = Math.max(half, Math.min(SIZE - half, s.cx)); s.cy = Math.max(half, Math.min(SIZE - half, s.cy));
  }

  /** mode: "loop" (forward), "rock" (back and forth), "blink" (current <-> current - lag) */
  play(mode) {
    this.stop();
    if (!this.frames.length) return;
    const s = this.state;
    s.play = mode;
    this.dir = 1;
    const [a, b] = s.range || [0, this.frames.length - 1];
    let blinkBase = s.i;
    const tick = () => {
      if (mode === "blink") {
        s.i = s.i === blinkBase ? Math.max(0, blinkBase - s.lag) : blinkBase;
      } else if (mode === "rock") {
        if (s.i >= b) this.dir = -1; else if (s.i <= a) this.dir = 1;
        s.i = Math.max(a, Math.min(b, s.i + this.dir));
      } else {
        s.i = s.i >= b || s.i < a ? a : s.i + 1;
      }
      this.render();
    };
    this.timer = setInterval(tick, 1000 / (mode === "blink" ? Math.min(s.fps, 3) : s.fps));
    this.emit("frame", this.info());
  }
  stop() { if (this.timer) clearInterval(this.timer); this.timer = null; this.state.play = "off"; this.emit("frame", this.info()); }
  toggle(mode) { this.state.play === mode ? this.stop() : this.play(mode); }

  /** Mean of every frame, used as the background for "bgsub". Loads all frames once. */
  async buildMean(onProgress) {
    const m = makeCanvas(), c = m.getContext("2d");
    let k = 0, readable = true;
    for (let i = 0; i < this.frames.length; i++) {
      const f = await this.load(i);
      if (f && f.img) { k += 1; c.globalAlpha = 1 / k; c.drawImage(f.img, 0, 0, SIZE, SIZE); readable = readable && f.readable; }
      onProgress && onProgress(i + 1, this.frames.length);
    }
    this.mean = k ? m : null; this.meanReadable = readable;
    return Boolean(this.mean);
  }

  // ---- measuring ----------------------------------------------------------
  /** Intensity-weighted centroid of the positive residual in a 9x9 box (sub-pixel). */
  centroid(x, y) {
    if (!this.readable) return { x, y, refined: false };
    try {
      const R = 4, x0 = Math.round(x) - R, y0 = Math.round(y) - R, n = 2 * R + 1;
      const d = this.work.getContext("2d").getImageData(x0, y0, n, n).data;
      const v = []; for (let i = 0; i < d.length; i += 4) v.push(d[i]);
      const bg = [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];
      let sw = 0, sx = 0, sy = 0, peak = 0;
      v.forEach((val, i) => { const w = Math.max(val - bg - 2, 0); sw += w; sx += w * (i % n); sy += w * Math.floor(i / n); peak = Math.max(peak, val - bg); });
      if (sw <= 0) return { x, y, refined: false };
      return { x: x0 + sx / sw, y: y0 + sy / sw, refined: true, peak };
    } catch { return { x, y, refined: false }; }      // tainted canvas
  }
  valueAt(x, y) {
    if (!this.readable) return null;
    try { return this.work.getContext("2d").getImageData(Math.round(x), Math.round(y), 1, 1).data[0]; } catch { return null; }
  }
  addMeasure(x, y) {
    const f = this.frames[this.state.i]; if (!f) return;
    const c = this.centroid(x, y);
    this.measures = this.measures.filter((m) => m.i !== this.state.i).concat({ i: this.state.i, t: f.t, x: c.x, y: c.y, refined: c.refined })
      .sort((a, b) => a.i - b.i);
    this.emit("measures", this.measures); this.drawOverlay();
  }
  clearMeasures() { this.measures = []; this.emit("measures", this.measures); this.drawOverlay(); }

  // ---- events ---------------------------------------------------------------
  _bind() {
    const el = this.overlay;
    let drag = null;
    el.addEventListener("pointerdown", (e) => { el.setPointerCapture(e.pointerId); drag = { x: e.clientX, y: e.clientY, cx: this.state.cx, cy: this.state.cy, moved: false }; });
    el.addEventListener("pointermove", (e) => {
      const [ix, iy] = this.toImage(e.clientX, e.clientY);
      if (drag) {
        const k = (el.getBoundingClientRect().width / SIZE) * this.state.zoom;
        if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 4) drag.moved = true;
        if (drag.moved && this.state.zoom > 1) { this.state.cx = drag.cx - (e.clientX - drag.x) / k; this.state.cy = drag.cy - (e.clientY - drag.y) / k; this._clampView(); this._blit(); }
      }
      this.emit("cursor", this.describe(ix, iy));
    });
    el.addEventListener("pointerup", (e) => {
      const [ix, iy] = this.toImage(e.clientX, e.clientY);
      if (drag && !drag.moved) {
        if (this.tool === "measure" || e.shiftKey) this.addMeasure(ix, iy);
        else this.emit("pick", { x: ix, y: iy });
      }
      drag = null;
    });
    el.addEventListener("pointerleave", () => this.emit("cursor", null));
    el.addEventListener("wheel", (e) => { e.preventDefault(); const [ix, iy] = this.toImage(e.clientX, e.clientY); this.zoomAt(e.deltaY < 0 ? 1.25 : 0.8, ix, iy); }, { passive: false });
    el.addEventListener("dblclick", (e) => { const [ix, iy] = this.toImage(e.clientX, e.clientY); this.zoomAt(2, ix, iy); });
  }

  describe(x, y) {
    const out = { x, y, value: this.valueAt(x, y) };
    const cal = this.report && this.report.calibration;
    if (cal) {
      const dx = x - cal.sun_center[0], dy = y - cal.sun_center[1];
      out.r = Math.hypot(dx, dy) / cal.rsun_px;
      out.pa = (Math.atan2(-dx, -dy) * 180 / Math.PI + 360) % 360;      // from north through east (east is left)
    }
    return out;
  }

  _resize() {
    const w = Math.max(320, Math.floor(this.stage.clientWidth));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const px = Math.min(Math.round(w * dpr), 2048);
    for (const c of [this.canvas, this.overlay]) { c.width = px; c.height = px; c.style.width = c.style.height = `${w}px`; }
    this.stage.style.height = `${w}px`;
    this._blit();
  }
}

// ---- helpers ----------------------------------------------------------------
function makeCanvas() { const c = document.createElement("canvas"); c.width = c.height = SIZE; return c; }

function loadImage(url, cors) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    if (cors) img.crossOrigin = "anonymous";
    img.decoding = "async";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`cannot load ${url}`));
    img.src = url;
  });
}

function hexA(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
}

/** Linear interpolation in a [{t, x, y}] list; null outside (with 1 h of slack). */
export function interp(positions, ms) {
  if (!positions || !positions.length) return null;
  const pts = positions.map((p) => [Date.parse(p.t), p.x, p.y]);
  const slack = 3600e3;
  if (ms < pts[0][0] - slack || ms > pts[pts.length - 1][0] + slack) return null;
  if (pts.length === 1) return [pts[0][1], pts[0][2]];
  let a = pts[0], b = pts[1];
  for (let i = 1; i < pts.length; i++) { a = pts[i - 1]; b = pts[i]; if (ms <= b[0]) break; }
  const u = (ms - a[0]) / Math.max(b[0] - a[0], 1);
  return [a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u];
}

/** Position of a candidate at a time from its fitted motion model. Third element: was it detected in that frame? */
export function trackAt(c, report, ms) {
  const first = Date.parse(c.first), last = Date.parse(c.last), pad = 40 * 60e3;
  if (ms < first - pad || ms > last + pad) return null;
  const hit = c.positions.find((p) => Date.parse(p.t) === ms);
  if (hit) return [hit.x, hit.y, true];
  const f = c.fit;
  if (!f || !f.cx) return null;
  const dt = (ms - Date.parse(f.t_ref)) / 3600e3 - f.t_ref_h;
  return [f.cx[0] + f.cx[1] * dt + f.cx[2] * dt * dt, f.cy[0] + f.cy[1] * dt + f.cy[2] * dt * dt, false];
}

/** Least-squares velocity (px/h) through hand measurements. */
export function fitMeasures(ms) {
  if (ms.length < 2) return null;
  const t0 = Date.parse(ms[0].t), t = ms.map((m) => (Date.parse(m.t) - t0) / 3600e3);
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const tm = mean(t), xm = mean(ms.map((m) => m.x)), ym = mean(ms.map((m) => m.y));
  const den = t.reduce((s, v) => s + (v - tm) ** 2, 0) || 1e-9;
  const vx = t.reduce((s, v, i) => s + (v - tm) * (ms[i].x - xm), 0) / den;
  const vy = t.reduce((s, v, i) => s + (v - tm) * (ms[i].y - ym), 0) / den;
  const rms = Math.sqrt(mean(ms.map((m, i) => (xm + vx * (t[i] - tm) - m.x) ** 2 + (ym + vy * (t[i] - tm) - m.y) ** 2)));
  return { vx, vy, speed: Math.hypot(vx, vy), rms };
}

export const sungrazerLine = (m) => `${m.t.slice(11, 13)}${m.t.slice(14, 16)} ${Math.round(m.x)} ${Math.round(m.y)}`;
