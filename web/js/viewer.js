// Dependency-free canvas viewer for an overlay payload (oxtalign.overlay.build_overlay).
// Adapted from the package's own viewer_template.html: same projection and painter's-algorithm
// ball-and-stick, re-themed for light and dark, with per-molecule hover and three colourings.
// A shell is a few hundred atoms, so 2D canvas is ample and there is nothing to download.

import { cssColor, h } from "./util.js";

const CPK = {
  H: [200, 200, 205], C: [96, 104, 116], N: [52, 100, 235], O: [228, 62, 52], S: [214, 178, 30],
  F: [86, 190, 96], Cl: [50, 176, 86], Br: [160, 84, 48], I: [140, 44, 196], P: [236, 136, 40],
  B: [226, 150, 138], Si: [180, 150, 120], Na: [150, 86, 226], K: [128, 60, 214], Ca: [60, 190, 60],
  Mg: [120, 200, 50], Fe: [214, 104, 40], Zn: [120, 130, 150], Cu: [196, 120, 64], Ni: [80, 190, 140],
  Mn: [150, 120, 196], Co: [100, 120, 214], Pt: [170, 176, 188], Pd: [40, 134, 158], Au: [226, 186, 40],
  Ag: [160, 160, 180], Se: [236, 150, 10], Ru: [56, 170, 150],
};
const RADII = { H: 0.34, C: 0.72, N: 0.66, O: 0.62, S: 1.02, P: 1.02, F: 0.57, Cl: 0.99, Br: 1.14, I: 1.33, B: 0.84 };
const elemColor = (e) => CPK[e] || [150, 150, 158];
const elemRadius = (e) => RADII[e] || (CPK[e] ? 1.15 : 0.9);
const mix = (c, d, t) => [c[0] + (d[0] - c[0]) * t, c[1] + (d[1] - c[1]) * t, c[2] + (d[2] - c[2]) * t];
const rgba = (c, a) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;

const mul = (A, B) => {
  const C = new Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) C[r * 3 + c] = A[r * 3] * B[c] + A[r * 3 + 1] * B[3 + c] + A[r * 3 + 2] * B[6 + c];
  return C;
};
const rotX = (a) => [1, 0, 0, 0, Math.cos(a), -Math.sin(a), 0, Math.sin(a), Math.cos(a)];
const rotY = (a) => [Math.cos(a), 0, Math.sin(a), 0, 1, 0, -Math.sin(a), 0, Math.cos(a)];
const HOME = mul(rotX(-0.42), rotY(0.5));

const CELL_EDGES = [];
for (let i = 0; i < 8; i++) for (let bit = 0; bit < 3; bit++) { const j = i ^ (1 << bit); if (i < j) CELL_EDGES.push([i, j]); }
function cellCorners({ origin: O, a, b, c }) {
  const out = [];
  for (let i = 0; i < 8; i++) {
    const u = i & 1, v = (i >> 1) & 1, w = (i >> 2) & 1;
    out.push([O[0] + u * a[0] + v * b[0] + w * c[0], O[1] + u * a[1] + v * b[1] + w * c[1], O[2] + u * a[2] + v * b[2] + w * c[2]]);
  }
  return out;
}

/**
 * Mount a viewer in `container`. Returns { setHighlight(shellIndex | null), destroy() }.
 * `onHover(shellIndex | null)` fires as the pointer moves over molecules.
 */
export function createViewer(container, payload, { onHover = () => {}, ref = "A", other = "B" } = {}) {
  // `ref` / `other`: what the page calls the payload's reference shell (role "A") and the
  // structure laid onto it (role "B"). They swap when a both-directions match kept B's shell.
  const atoms = [], bonds = [], pts = [];
  for (const m of payload.molecules) {
    const base = atoms.length;
    m.coords.forEach((p, i) => { atoms.push({ p, el: m.elements[i], role: m.role, matched: !!m.matched, mol: m.shell_index }); });
    for (const [i, j] of m.bonds || []) bonds.push({ a: base + i, b: base + j, role: m.role, matched: !!m.matched, mol: m.shell_index });
    if (m.role === "A") pts.push(...m.coords);      // frame on A's shell so a far-off unmatched B does not shrink the view
  }
  const cells = [];
  if (payload.cell_a) cells.push({ corners: cellCorners(payload.cell_a), role: "A" });
  if (payload.cell_b) cells.push({ corners: cellCorners(payload.cell_b), role: "B" });
  const hasB = payload.molecules.some((m) => m.role === "B");

  const center = [0, 0, 0];
  for (const p of pts) { center[0] += p[0]; center[1] += p[1]; center[2] += p[2]; }
  if (pts.length) center.forEach((_, k) => (center[k] /= pts.length));
  let radius = 1;
  for (const p of pts) radius = Math.max(radius, Math.hypot(p[0] - center[0], p[1] - center[1], p[2] - center[2]));
  radius += 1.2;

  const state = { mode: "match", a: true, b: hasB, cell: false, matchedOnly: false, spin: false, highlight: null };
  let rot = HOME, zoom = 1, dpr = 1, theme = {}, proj = [], frame = 0, alive = true;

  // ── DOM ───────────────────────────────────────────────────────────────
  const canvas = h("canvas", { tabindex: 0, role: "img", "aria-label":
    `3D overlay: ${payload.n_matched} of ${payload.n} molecules matched. Drag or use arrow keys to rotate. Use plus and minus to zoom, or 0 to reset.` });
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    container.replaceChildren(h("p.note", "This browser could not display the 3D overlay. The coordinates are available in Downloads."));
    return { setHighlight() {}, destroy() {} };
  }
  const legend = h("div.legend");
  const readout = h("div.legend", { hidden: true });
  const seg = (items, label, cls = "") => {
    const el = h("div.seg" + cls, { role: "group", "aria-label": label });
    for (const it of items) {
      el.append(h("button", { type: "button", "aria-pressed": String(!!it.on()), title: it.title, onclick: () => { it.toggle(); refresh(); } }, it.label));
    }
    el.sync = () => [...el.children].forEach((b, i) => b.setAttribute("aria-pressed", String(!!items[i].on())));
    return el;
  };
  const modes = seg([["match", "Match"], ["element", "Element"], ["ab", "A / B"]].map(([m, label]) => ({
    label, on: () => state.mode === m, toggle: () => (state.mode = m), title: m === "ab" ? "Colour by structure" : `Colour by ${label.toLowerCase()}` })), "Colour by");
  const toggles = seg([
    { label: ref, title: `Show structure ${ref} (reference shell)`, on: () => state.a, toggle: () => (state.a = !state.a) },
    ...(hasB ? [{ label: other, title: `Show structure ${other} (overlaid)`, on: () => state.b, toggle: () => (state.b = !state.b) }] : []),
    ...(hasB && payload.molecules.some((m) => !m.matched) ? [{ label: "Unmatched", title: "Show unmatched reference molecules and nearby unassigned images", on: () => !state.matchedOnly, toggle: () => (state.matchedOnly = !state.matchedOnly) }] : []),
    ...(cells.length ? [{ label: "Unit cells", title: "Show the unit cells", on: () => state.cell, toggle: () => (state.cell = !state.cell) }] : []),
  ], "Show", ".toggles");
  const extras = seg([
    { label: "Spin", title: "Rotate continuously", on: () => state.spin, toggle: () => { state.spin = !state.spin; if (state.spin) tick(); } },
  ], "Animation", ".toggles");
  const reset = h("button.btn.small", { type: "button", onclick: () => { rot = HOME; zoom = 1; draw(); } }, "Reset view");
  const zoomControls = h("div.seg.zoom", { role: "group", "aria-label": "Zoom" },
    h("button", { type: "button", "aria-label": "Zoom out", onclick: () => changeZoom(1 / 1.15) }, "−"),
    h("button", { type: "button", "aria-label": "Zoom in", onclick: () => changeZoom(1.15) }, "+"));
  container.replaceChildren(
    h("div.viewer-head", legend, h("span.hint", "Drag to rotate")),
    h("div.viewer-stage", canvas, readout),
    h("div.viewer-bar", modes, toggles, h("span.grow"), zoomControls, extras, reset));

  function renderLegend() {
    const dot = (c) => h("i", { style: { background: rgba(c, 1) } });
    const items = state.mode === "match"
      ? [[theme.aCol, `${ref} · reference`],
        ...(hasB ? [[theme.match, `${other} · matched`]] : []),
        ...(payload.molecules.some((m) => m.role === "B" && !m.matched) ? [[theme.miss, `${other} · nearby, unmatched`]] : [])]
      : state.mode === "ab" ? [[theme.A, `${ref} · reference`], ...(hasB ? [[theme.B, `${other} · overlaid`]] : [])]
      : [[CPK.C, "C"], [CPK.N, "N"], [CPK.O, "O"], [CPK.S, "S"], ...(hasB ? [[theme.dim, `${other} is drawn lighter`]] : [])];
    legend.replaceChildren(...items.map(([c, t]) => h("span", dot(c), t)));
  }

  function readTheme() {
    theme = {
      bg: cssColor("--stage", container), ink: cssColor("--ink", container), dim: cssColor("--ink-3", container),
      match: cssColor("--match", container), miss: cssColor("--miss", container),
      A: cssColor("--a", container), B: cssColor("--b", container),
    };
    theme.dark = theme.bg[0] + theme.bg[1] + theme.bg[2] < 380;
    theme.aCol = theme.dark ? [150, 156, 168] : [104, 110, 122];
  }

  function fill(at) {
    if (state.mode === "ab") return at.role === "A" ? theme.A : theme.B;
    if (state.mode === "element") return at.role === "A" ? elemColor(at.el) : mix(elemColor(at.el), theme.bg, 0.45);
    if (at.role === "A") return at.matched || !hasB ? theme.aCol : mix(theme.aCol, theme.bg, 0.45);
    return at.matched ? theme.match : theme.miss;
  }
  const visible = (x) => (x.role === "A" ? state.a : state.b) && !(state.matchedOnly && !x.matched);

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr)), ht = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== ht) { canvas.width = w; canvas.height = ht; }
    draw();
  }

  function draw() {
    const W = canvas.width, H = canvas.height;
    ctx.fillStyle = rgba(theme.bg, 1);
    ctx.fillRect(0, 0, W, H);
    if (!atoms.length) return;
    const cx = W / 2, cy = H / 2, fit = (Math.min(W, H) * 0.48) / radius * zoom;
    const P = (p) => {
      const x = p[0] - center[0], y = p[1] - center[1], z = p[2] - center[2];
      return { sx: cx + (rot[0] * x + rot[1] * y + rot[2] * z) * fit, sy: cy - (rot[3] * x + rot[4] * y + rot[5] * z) * fit, z: rot[6] * x + rot[7] * y + rot[8] * z };
    };
    proj = atoms.map((a) => P(a.p));
    const depth = (z) => Math.min(1, Math.max(0, (z + radius) / (2 * radius)));
    const items = [];
    if (state.cell) for (const cl of cells.filter((cl) => cl.role === "A" ? state.a : state.b)) {
      const pr = cl.corners.map(P);
      for (const [i, j] of CELL_EDGES) items.push({ kind: 0, z: (pr[i].z + pr[j].z) / 2, pa: pr[i], pb: pr[j], role: cl.role });
    }
    for (const bd of bonds) if (visible(bd)) items.push({ kind: 1, z: (proj[bd.a].z + proj[bd.b].z) / 2 - 0.01, bd });
    atoms.forEach((a, i) => { if (visible(a)) items.push({ kind: 2, z: proj[i].z, i }); });
    items.sort((u, v) => u.z - v.z);

    const hl = state.highlight;
    ctx.lineCap = "round";
    for (const it of items) {
      const d = depth(it.z), fog = 0.52 * (1 - d);             // far things fade into the background
      if (it.kind === 0) {
        ctx.strokeStyle = rgba(mix(it.role === "A" ? theme.A : theme.B, theme.bg, fog), 0.9);
        ctx.lineWidth = 1.2 * dpr;
        ctx.setLineDash([5 * dpr, 4 * dpr]);
        ctx.beginPath(); ctx.moveTo(it.pa.sx, it.pa.sy); ctx.lineTo(it.pb.sx, it.pb.sy); ctx.stroke();
        ctx.setLineDash([]);
        continue;
      }
      const ref = it.kind === 1 ? it.bd : atoms[it.i];
      const faded = hl != null && ref.mol !== hl ? 0.78 : 0;
      const tone = (c) => mix(mix(c, theme.bg, fog), theme.bg, faded);
      if (it.kind === 1) {
        const pa = proj[it.bd.a], pb = proj[it.bd.b], isA = it.bd.role === "A";
        const mx = (pa.sx + pb.sx) / 2, my = (pa.sy + pb.sy) / 2;
        ctx.lineWidth = Math.max(1, (isA ? 0.2 : 0.13) * fit * (0.8 + 0.4 * d));
        ctx.strokeStyle = rgba(tone(fill(atoms[it.bd.a])), 1);
        ctx.beginPath(); ctx.moveTo(pa.sx, pa.sy); ctx.lineTo(mx, my); ctx.stroke();
        ctx.strokeStyle = rgba(tone(fill(atoms[it.bd.b])), 1);
        ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(pb.sx, pb.sy); ctx.stroke();
      } else {
        const at = atoms[it.i], p = proj[it.i], isA = at.role === "A";
        const r = Math.max(1.2, elemRadius(at.el) * fit * (isA ? 0.3 : 0.22) * (0.8 + 0.4 * d));
        const base = tone(fill(at));
        const g = ctx.createRadialGradient(p.sx - r * 0.35, p.sy - r * 0.38, r * 0.05, p.sx, p.sy, r);
        g.addColorStop(0, rgba(mix(base, [255, 255, 255], theme.dark ? 0.38 : 0.5), 1));
        g.addColorStop(0.55, rgba(base, 1));
        g.addColorStop(1, rgba(mix(base, [0, 0, 0], 0.22), 1));
        ctx.beginPath(); ctx.arc(p.sx, p.sy, r, 0, 6.2832);
        ctx.fillStyle = g; ctx.fill();
      }
    }
  }

  function refresh() {
    modes.sync(); toggles.sync(); extras.sync();
    renderLegend();
    draw();
  }

  function tick() {
    cancelAnimationFrame(frame);
    if (!alive || !state.spin) return;
    if (!dragging) { rot = mul(rotY(0.004), rot); draw(); }
    frame = requestAnimationFrame(tick);
  }

  // ── interaction ───────────────────────────────────────────────────────
  let dragging = false, lx = 0, ly = 0;
  const molAt = (e) => {
    const box = canvas.getBoundingClientRect();
    const x = (e.clientX - box.left) * dpr, y = (e.clientY - box.top) * dpr;
    let best = null, bestZ = -Infinity;
    const reach = Math.max(8 * dpr, 0.5 * (Math.min(canvas.width, canvas.height) * 0.48) / radius * zoom);
    proj.forEach((p, i) => {
      if (!visible(atoms[i])) return;
      if (Math.hypot(p.sx - x, p.sy - y) < reach && p.z > bestZ) { bestZ = p.z; best = atoms[i]; }
    });
    return best;
  };
  canvas.addEventListener("pointerdown", (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    canvas.focus({ preventScroll: true });
    dragging = true;
    lx = e.clientX; ly = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (dragging) {
      const dx = (e.clientX - lx) / 170, dy = (e.clientY - ly) / 170;
      lx = e.clientX; ly = e.clientY;
      rot = mul(mul(rotY(dx), rotX(dy)), rot);
      draw();
      return;
    }
    const at = molAt(e);
    const idx = at ? at.mol : null;
    if (idx !== state.highlight) { setHighlight(idx); onHover(idx); }
  });
  const end = () => { dragging = false; };
  canvas.addEventListener("lostpointercapture", end);
  canvas.addEventListener("pointerleave", () => { if (!dragging && state.highlight != null) { setHighlight(null); onHover(null); } });
  canvas.addEventListener("wheel", (e) => {
    if (document.activeElement !== canvas) return;
    e.preventDefault();
    changeZoom(Math.exp(-e.deltaY * 0.0012));
  }, { passive: false });
  canvas.addEventListener("keydown", (e) => {
    const step = 0.12;
    const k = { ArrowLeft: rotY(-step), ArrowRight: rotY(step), ArrowUp: rotX(-step), ArrowDown: rotX(step) }[e.key];
    if (k) { rot = mul(k, rot); draw(); e.preventDefault(); }
    else if (e.key === "+" || e.key === "=") changeZoom(1.15);
    else if (e.key === "-") changeZoom(1 / 1.15);
    else if (e.key === "0") { rot = HOME; zoom = 1; draw(); }
  });

  function changeZoom(factor) {
    zoom = Math.min(8, Math.max(0.3, zoom * factor));
    draw();
  }

  function setHighlight(idx) {
    state.highlight = idx;
    const m = idx == null ? null : payload.molecules.find((x) => x.role === "A" && x.shell_index === idx);
    readout.hidden = !m;
    if (m) {
      readout.replaceChildren(h("span", `Molecule ${idx + 1}${idx === 0 ? " (central)" : ""}`),
        h("span.mono", m.rmsd == null ? "unmatched" : `${m.rmsd.toFixed(3)} Å`));
    }
    draw();
  }

  const ro = new ResizeObserver(resize);
  ro.observe(canvas);
  const mo = new MutationObserver(() => { readTheme(); refresh(); });
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  const onScheme = () => { readTheme(); refresh(); };
  mq.addEventListener("change", onScheme);

  readTheme();
  refresh();
  resize();

  return {
    setHighlight,
    destroy() { alive = false; cancelAnimationFrame(frame); ro.disconnect(); mo.disconnect(); mq.removeEventListener("change", onScheme); },
  };
}
