// Small DOM and file helpers shared by the tabs. No dependencies.

/** h("div.card", { onclick }, child, "text", ...) -> element. */
export function h(spec, attrs, ...kids) {
  const [tag, ...classes] = spec.split(".");
  const el = document.createElement(tag || "div");
  if (classes.length) el.className = classes.join(" ");
  if (attrs && (attrs instanceof Node || typeof attrs !== "object" || Array.isArray(attrs))) {
    kids.unshift(attrs);
    attrs = null;
  }
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "html") el.innerHTML = v;
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k in el && !k.startsWith("aria") && k !== "list") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

export const fmt = (x, d = 3) => (x == null || Number.isNaN(x) ? "–" : Number(x).toFixed(d));
export const plural = (n, one, many = one + "s") => `${n.toLocaleString("en")} ${n === 1 ? one : many}`;
export const stem = (name) => name.replace(/\.[^.]+$/, "");

export function duration(ms) {
  if (ms < 950) return `${Math.max(1, Math.round(ms))} ms`;
  const s = ms / 1000;
  if (s < 60) return `${s < 10 ? s.toFixed(1) : Math.round(s)} s`;
  const m = Math.floor(s / 60);
  return `${m} min ${Math.round(s - 60 * m)} s`;
}

export const ACCEPT = ".cif,.mmcif,.pdb,.ent,.xyz,.extxyz";
const EXT = /\.(cif|mmcif|pdb|ent|xyz|extxyz)$/i;
export const isStructureFile = (name) => EXT.test(name);

/** Hill formula from OXtalign's alphabetical "C8N1O1" to "C8NO" with subscripts. */
export function formula(f) {
  const parts = [...f.matchAll(/([A-Z][a-z]?)(\d+)/g)].map((m) => [m[1], +m[2]]);
  const rank = (el) => (el === "C" ? 0 : el === "H" ? 1 : 2);
  parts.sort((p, q) => rank(p[0]) - rank(q[0]) || p[0].localeCompare(q[0]));
  const span = document.createElement("span");
  for (const [el, n] of parts) {
    span.append(el);
    if (n > 1) span.append(h("sub", String(n)));
  }
  return span;
}

/** One-line description of a parsed structure (the summary the worker returns). */
export function describe(s) {
  const out = document.createElement("span");
  const main = s.species[0];
  out.append(formula(main.formula));
  if (s.species.length > 1) out.append(` + ${plural(s.species.length - 1, "other species", "other species")}`);
  out.append(s.cell
    ? ` · ${plural(s.n_molecules, "molecule")} in the cell · ${s.cell.a.toFixed(2)} × ${s.cell.b.toFixed(2)} × ${s.cell.c.toFixed(2)} Å`
    : ` · cluster of ${plural(s.n_molecules, "molecule")}, no unit cell`);
  return out;
}

/** Files from a drop, descending into dropped folders. */
export async function filesFromDrop(dataTransfer) {
  const entries = [...(dataTransfer.items || [])].map((it) => (it.webkitGetAsEntry ? it.webkitGetAsEntry() : null));
  if (!entries.some((e) => e && e.isDirectory)) return [...dataTransfer.files];
  const out = [];
  const walk = async (entry) => {
    if (entry.isFile) {
      const file = await new Promise((res, rej) => entry.file(res, rej));
      file.relPath = entry.fullPath.replace(/^\//, "");       // folder/sub/name.cif
      out.push(file);
    }
    else if (entry.isDirectory) {
      const reader = entry.createReader();
      for (;;) {
        const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        if (!batch.length) break;
        for (const e of batch) await walk(e);
      }
    }
  };
  for (const e of entries) if (e) await walk(e);
  return out;
}

export async function readFiles(fileList) {
  const files = [...fileList].filter((f) => isStructureFile(f.name));
  // A folder with sub-folders can hold the same file name twice; then the path below the dropped
  // folder is the name, otherwise the bare file name.
  const unique = new Set(files.map((f) => f.name)).size === files.length;
  const nameOf = (f) => {
    if (unique) return f.name;
    const rel = f.relPath || f.webkitRelativePath || f.name;
    return rel.includes("/") ? rel.slice(rel.indexOf("/") + 1) : rel;
  };
  const named = files.map((f) => ({ f, name: nameOf(f) }));
  named.sort((a, b) => a.name.localeCompare(b.name, "en", { numeric: true }));
  return Promise.all(named.map(async ({ f, name }) => ({ name, text: await f.text() })));
}

export function download(name, text, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = h("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export function csv(rows) {
  const cell = (v) => {
    if (v == null) return "";
    const s = typeof v === "number" ? (Number.isFinite(v) ? String(+v.toFixed(6)) : v > 0 ? "inf" : "nan") : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return rows.map((r) => r.map(cell).join(",")).join("\n") + "\n";
}

let toastTimer;
export function toast(msg, ms = 3200) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), ms);
}

/** Read a CSS custom property as [r, g, b]. */
export function cssColor(name, el = document.documentElement) {
  const v = getComputedStyle(el).getPropertyValue(name).trim();
  const m = /^#([0-9a-f]{6})$/i.exec(v);
  if (m) return [0, 2, 4].map((i) => parseInt(m[1].slice(i, i + 2), 16));
  const n = v.match(/[\d.]+/g) || [0, 0, 0];
  return n.slice(0, 3).map(Number);
}

/** Wire a drop target: highlights while dragging over, calls onFiles(File[]) on drop. */
export function dropTarget(el, onFiles) {
  let depth = 0;
  el.addEventListener("dragenter", (e) => { e.preventDefault(); depth++; el.classList.add("over"); });
  el.addEventListener("dragover", (e) => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; });
  el.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; el.classList.remove("over"); } });
  el.addEventListener("drop", async (e) => {
    e.preventDefault();
    depth = 0;
    el.classList.remove("over");
    onFiles(await filesFromDrop(e.dataTransfer));
  });
}

/** The shared option controls (shell size, tolerance, inversion, hydrogens, partial, search effort). */
export function optionControls(root, { onChange, extra = [], help = {} } = {}) {
  const state = { n: 15, tol: 1.0, inversion: false, hydrogens: false, partial: false, thorough: false, symmetric: false };
  const id = (k) => `opt-${root.dataset.options}-${k}`;
  const number = (k, label, help, attrs) => h("div.opt",
    h("label", { for: id(k) }, label),
    h("input", { id: id(k), type: "number", value: state[k], ...attrs, onchange: (e) => {
      const v = parseFloat(e.target.value);
      const ok = Number.isFinite(v) && v >= attrs.min && v <= attrs.max;
      state[k] = ok ? (attrs.step === 1 ? Math.round(v) : v) : state[k];
      e.target.value = state[k];
      onChange && onChange(state, k);
    } }),
    h("small", help));
  const check = (k, label, help) => h("div.opt",
    h("label.check", h("input", { type: "checkbox", checked: state[k], onchange: (e) => { state[k] = e.target.checked; onChange && onChange(state, k); } }), label),
    h("small", help));
  root.append(
    number("n", "Shell size n", "Molecules overlaid: one plus its n − 1 nearest neighbours. 15 is the convention; 20–30 is stricter.", { min: 1, max: 60, step: 1 }),
    number("tol", "Match tolerance (Å)", "A molecule counts as matched below this overlay RMSD.", { min: 0.1, max: 5, step: 0.1 }),
    check("inversion", "Allow the mirror image", "Also try the inverted overlay, so enantiomorphic packings match. The result says which was used."),
    check("hydrogens", "Keep hydrogens", "Off: heavy atoms only, the usual choice (H positions are the least reliable)."),
    check("partial", "Allow partial compounds", "Tolerate small atom-count differences (disorder) or a different counter-ion."),
    check("thorough", "Thorough search", help.thorough || "Search harder when the shells do not fully overlay: finds more partial matches and matches between deformed structures. Several times slower on pairs that do not match."),
    ...extra,
  );
  return state;
}
