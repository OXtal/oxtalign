// One Pyodide interpreter with oxtalign loaded. The page talks to it through js/pool.js:
//   -> { id, op, args }        <- { id, ok, value | error, transfer? }
// plus unsolicited { event: "stage" | "ready" | "fatal", ... } messages while starting up.
import { loadPyodide } from "./vendor/pyodide/pyodide.mjs";

const t0 = performance.now();
const stage = (name) => postMessage({ event: "stage", name, ms: performance.now() - t0 });

let py; // the bridge module's namespace

async function boot() {
  stage("runtime");
  const pyodide = await loadPyodide({ indexURL: new URL("./vendor/pyodide/", import.meta.url).href });
  const tRuntime = performance.now() - t0;
  stage("packages");
  // The trimmed lock file carries a SHA-256 for every wheel; Pyodide checks each one on load.
  await pyodide.loadPackage("oxtalign", { messageCallback: () => {} });
  const tPackages = performance.now() - t0;
  stage("import");
  const src = await (await fetch(new URL("./py/bridge.py", import.meta.url))).text();
  pyodide.FS.mkdirTree("/work");
  pyodide.FS.writeFile("/home/pyodide/oxbridge.py", src);
  py = pyodide.pyimport("oxbridge");
  const info = JSON.parse(py.runtime_info());
  const tReady = performance.now() - t0;
  postMessage({
    event: "ready",
    info: { ...info, pyodide: pyodide.version },
    timing: { runtime: tRuntime, packages: tPackages - tRuntime, import: tReady - tPackages, total: tReady },
  });
}

const J = JSON.stringify;
const ops = {
  add: ({ key, name, text, hydrogens, wantBlob }) => {
    const summary = JSON.parse(py.add(key, name, text, !!hydrogens));
    if (!wantBlob) return { value: summary };
    const proxy = py.dump(key);
    const blob = proxy.toJs();          // Uint8Array copy
    proxy.destroy();
    return { value: { ...summary, blob }, transfer: [blob.buffer] };
  },
  put: ({ items }) => {
    for (const { key, blob } of items) py.put(key, blob);
    return { value: items.length };
  },
  drop: ({ keys }) => (py.drop(keys), { value: true }),
  clear: () => (py.clear(), { value: true }),
  compare: ({ a, b, opts }) => ({ value: JSON.parse(py.compare(a, b, J(opts))) }),
  overlay: ({ a, b, opts }) => ({ value: JSON.parse(py.overlay(a, b, J(opts))) }),
  profile: ({ a, b, opts }) => ({ value: JSON.parse(py.profile(a, b, J(opts))) }),
  score: ({ pred, truths, opts }) => ({ value: JSON.parse(py.score(pred, J(truths), J(opts))) }),
  exportHtml: ({ payload }) => ({ value: py.export_html(J(payload)) }),
  exportPdb: ({ payload }) => ({ value: py.export_pdb(J(payload)) }),
};

const ready = boot().catch((err) => {
  postMessage({ event: "fatal", error: String((err && err.message) || err) });
  throw err;
});

self.onmessage = async ({ data }) => {
  const { id, op, args } = data;
  try {
    await ready;
    const { value, transfer } = ops[op](args || {});
    postMessage({ id, ok: true, value }, transfer || []);
  } catch (err) {
    // A Python exception's last line is the part a person can act on.
    const text = String((err && err.message) || err).trim();
    const last = text.split("\n").filter(Boolean).pop() || text;
    postMessage({ id, ok: false, error: last, detail: text });
  }
};
