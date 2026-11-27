// Page shell: tabs, theme, runtime status. The interface paints immediately; the Python runtime
// loads in a worker behind it and the status pill says when it is ready.

import { initCompare } from "./compare.js";
import { initPairDialog } from "./pairview.js";
import { Pool } from "./pool.js";
import { initScore } from "./score.js";
import { duration, h } from "./util.js";

const $ = (id) => document.getElementById(id);
const pill = $("runtime"), pillText = $("runtime-text"), bootBar = $("boot-bar"), pop = $("runtime-pop");

// ── runtime status ────────────────────────────────────────────────────────
const STAGES = {
  runtime: ["Loading Python runtime", 18],
  packages: ["Loading numpy, scipy, gemmi", 48],
  import: ["Starting OXtalign", 82],
};
let busy = 0, fatal = null;
function setPill(state, text) {
  pill.dataset.state = state;
  pillText.textContent = text;
}
function refreshPill() {
  if (fatal) return setPill("error", "Runtime failed");
  if (!pool.primary.info) return;
  const starting = pool.workers.filter((w) => !w.info && !w.dead).length;
  if (busy) setPill("busy", starting ? `Starting ${starting} more workers` : `Working · ${pool.workers.length} workers`);
  else setPill("ready", "Ready · in your browser");
}
const pool = new Pool((worker, data) => {
  if (worker.index === 0) {
    if (data.event === "stage" && STAGES[data.name]) {
      setPill("loading", STAGES[data.name][0]);
      bootBar.firstElementChild.style.width = STAGES[data.name][1] + "%";
    } else if (data.event === "ready") {
      bootBar.classList.add("done");
      $("foot-version").textContent = data.info.oxtalign;
      renderRuntime();
      keepRuntime();
    } else if (data.event === "fatal") {
      fatal = data.error;
      bootBar.classList.add("done");
      renderRuntime();
    }
  }
  refreshPill();
  if (!pop.hidden) renderRuntime();
});
setPill("loading", "Loading runtime");
bootBar.firstElementChild.style.width = "6%";
const setBusy = (on) => { busy = Math.max(0, busy + (on ? 1 : -1)); refreshPill(); };

// ── the runtime's files: size, and keeping them for the next visit ───────────
// vendor/manifest.json (written by build.py) says how large the runtime is and which build it is.
// sw.js keeps that build in Cache Storage; once the runtime is up we ask it to store anything it
// did not see go by (on a first visit the download starts before the service worker has control).
let manifest = null, kept = null;      // kept: null = unknown, true = stored for next time, false = not available
fetch("vendor/manifest.json").then((r) => (r.ok ? r.json() : null)).then((m) => { manifest = m; renderRuntime(); }, () => {});
const swEnabled = "serviceWorker" in navigator && !new URLSearchParams(location.search).has("nosw");
if (swEnabled) {
  navigator.serviceWorker.register("sw.js").catch(() => { kept = false; });
  navigator.serviceWorker.addEventListener("message", ({ data }) => {
    if (data && data.type === "warmed") { kept = true; renderRuntime(); }
    else if (data && data.type === "warm-failed") { kept = false; renderRuntime(); }
  });
} else kept = false;
function keepRuntime() {
  if (!swEnabled) return;
  navigator.serviceWorker.ready.then((reg) => reg.active && reg.active.postMessage({ type: "warm" })).catch(() => {});
}
const megabytes = () => (manifest && manifest.bytes ? `${Math.round(manifest.bytes / 1e6)} MB` : "about 32 MB");
async function clearAndReload() {
  try {
    if (window.caches) for (const key of await caches.keys()) if (key.startsWith("oxtalign-")) await caches.delete(key);
    if (swEnabled) for (const reg of await navigator.serviceWorker.getRegistrations()) await reg.unregister();
  } catch (e) { /* reload anyway */ }
  location.reload();
}

function runtimeBody() {
  const w = pool.primary;
  if (fatal) {
    return [h("h3", "The runtime did not start"), h("p", fatal),
      h("p", "This site needs WebAssembly and module workers (a current Chrome, Edge, Firefox or Safari). If you are serving it yourself, run web/build.py first."),
      h("p", h("button.btn.small", { type: "button", onclick: clearAndReload }, "Clear the stored runtime and reload"))];
  }
  if (!w.info) return [h("h3", "Loading"), h("p", `Fetching the Python runtime and libraries (${megabytes()}, kept by your browser for the next visit). You can already drop files; they are read as soon as it is ready.`)];
  const ready = pool.workers.filter((x) => x.info).length;
  return [
    h("h3", "Ready. Everything runs in this tab."),
    h("p", "Your structures are parsed and compared by Python compiled to WebAssembly, in background threads of this page. Nothing is uploaded; there is no server to upload to."),
    h("dl.kv",
      h("dt", "OXtalign"), h("dd", w.info.oxtalign),
      h("dt", "Pyodide"), h("dd", w.info.pyodide),
      h("dt", "numpy · scipy · gemmi"), h("dd", `${w.info.numpy} · ${w.info.scipy} · ${w.info.gemmi}`),
      h("dt", "Started in"), h("dd", duration(w.timing.total)),
      h("dt", "Workers running"), h("dd", `${ready} of ${pool.workers.length}`),
      h("dt", "Runtime files"), h("dd", `${megabytes()}${kept ? " · kept for next visit" : kept === false ? " · not stored" : ""}`),
      h("dt", { title: "Whether oxtalign found its two fast numerical kernels (a distance-matrix routine in scipy and a batched SVD in numpy) in this runtime. If not, it uses the public routines: same numbers, somewhat slower." }, "Fast kernels"),
      h("dd", Object.values(w.info.fast_paths || {}).every((v) => v === true) ? "bound" : "fallback")),
  ];
}
function renderRuntime() {
  pop.replaceChildren(...runtimeBody());
  const about = $("about-runtime");
  if (about) about.replaceChildren(...runtimeBody().slice(pool.primary.info ? 2 : 0));
}
pill.addEventListener("click", (e) => {
  e.stopPropagation();
  pop.hidden = !pop.hidden;
  pill.setAttribute("aria-expanded", String(!pop.hidden));
  if (!pop.hidden) renderRuntime();
});
document.addEventListener("click", (e) => { if (!pop.hidden && !pop.contains(e.target)) { pop.hidden = true; pill.setAttribute("aria-expanded", "false"); } });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !pop.hidden) { pop.hidden = true; pill.setAttribute("aria-expanded", "false"); pill.focus(); } });

// ── theme ─────────────────────────────────────────────────────────────────
$("theme").addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("oxtalign-theme", root.dataset.theme); } catch (e) { /* private mode */ }
});

// ── tabs ──────────────────────────────────────────────────────────────────
const TABS = ["compare", "batch", "about"];
function route() {
  const want = location.hash.slice(1);
  const tab = TABS.includes(want) ? want : "compare";
  for (const t of TABS) $("tab-" + t).hidden = t !== tab;
  document.querySelectorAll(".tabs a").forEach((a) => {
    if (a.dataset.tab === tab) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  document.title = { compare: "OXtalign: crystal packing similarity in your browser", batch: "Batch · OXtalign", about: "About · OXtalign" }[tab];
}
addEventListener("hashchange", () => { route(); scrollTo(0, 0); });
route();

// A file dropped outside a drop zone should not navigate the tab away from the app.
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => e.preventDefault());

initPairDialog();
const compare = initCompare(pool);
const score = initScore(pool, setBusy);
renderRuntime();

// For the headless tests in web/dev/.
window.oxtalign = { pool, compare, score, kept: () => kept };
