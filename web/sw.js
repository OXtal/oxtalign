// Service worker: keeps the Python runtime (about 32 MB of static files) in Cache Storage so a
// repeat visit downloads none of it again, and lets the site open without a network.
//
// Nothing here is versioned by hand. build.py writes vendor/manifest.json with a `build` id (a hash
// of every runtime file's digest, the oxtalign wheel included) and the list of files. The runtime
// is cached under that id, cache-first; the manifest itself is always asked of the network first.
// A new release changes the id, the next visit sees it, and the old cache is deleted. The page's own
// small files (HTML, CSS, JS) are network-first and only served from the cache when offline.
//
// Like the page, this file makes same-origin requests only.

const RUNTIME = "oxtalign-runtime-";
const SHELL = "oxtalign-shell";
const SCOPE = self.registration.scope;
const MANIFEST_URL = new URL("vendor/manifest.json", SCOPE).href;
const RUNTIME_DIR = new URL("vendor/pyodide/", SCOPE).href;
const RECHECK_MS = 60_000;

let manifest = null, checkedAt = 0, checking = null;

async function refreshManifest() {
  const shell = await caches.open(SHELL);
  try {
    const res = await fetch(MANIFEST_URL, { cache: "no-store" });
    if (!res.ok) throw new Error(String(res.status));
    await shell.put(MANIFEST_URL, res.clone());
    manifest = await res.json();
  } catch (e) {                                  // offline, or mid-deploy: keep what we had
    const hit = await shell.match(MANIFEST_URL);
    manifest = hit ? await hit.json() : manifest;
  }
  checkedAt = Date.now();
  if (manifest && manifest.build) {
    for (const key of await caches.keys()) {
      if (key.startsWith(RUNTIME) && key !== RUNTIME + manifest.build) await caches.delete(key);
    }
  }
  return manifest;
}
function getManifest(force = false) {
  if (!force && manifest && Date.now() - checkedAt < RECHECK_MS) return Promise.resolve(manifest);
  if (!checking) checking = refreshManifest().finally(() => { checking = null; });
  return checking;
}

async function fromRuntime(request) {
  const m = await getManifest();
  if (!m || !m.build) return fetch(request);
  const cache = await caches.open(RUNTIME + m.build);
  const hit = await cache.match(request.url);
  if (hit) return hit;
  // "no-cache": revalidate with the server, so a copy the HTTP cache kept from an older build can
  // never be filed under the new build's id.
  const res = await fetch(request.url, { cache: "no-cache" });
  if (res.status === 200) await cache.put(request.url, res.clone());
  return res;
}

async function fromShell(request) {
  const cache = await caches.open(SHELL);
  try {
    const res = await fetch(request);
    if (res.status === 200) cache.put(request.url, res.clone());
    return res;
  } catch (e) {
    const hit = await cache.match(request.url, { ignoreSearch: request.mode === "navigate" });
    if (hit) return hit;
    throw e;
  }
}

// After the first visit (which started loading before this worker took control), store whatever
// is not in the caches yet. The browser's HTTP cache normally answers these without a download.
async function warm() {
  const m = await getManifest(true);
  if (!m || !m.build) return;
  const runtime = await caches.open(RUNTIME + m.build);
  for (const path of m.files || []) {
    const url = new URL(path, SCOPE).href;
    if (await runtime.match(url)) continue;
    const res = await fetch(url, { cache: "no-cache" });
    if (res.status === 200) await runtime.put(url, res);
  }
  const shell = await caches.open(SHELL);
  for (const path of ["./", ...(m.shell || [])]) {
    const url = new URL(path, SCOPE).href;
    try {
      const res = await fetch(url);
      if (res.status === 200) await shell.put(url, res);
    } catch (e) { /* best effort */ }
  }
  // Drop shell entries of files that no longer exist in this build.
  const keep = new Set([MANIFEST_URL, ...["./", ...(m.shell || [])].map((p) => new URL(p, SCOPE).href)]);
  for (const req of await shell.keys()) if (!keep.has(req.url)) await shell.delete(req);
}

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));
self.addEventListener("message", (event) => {
  if (event.data && event.data.type === "warm") {
    event.waitUntil(warm().then(
      () => event.source && event.source.postMessage({ type: "warmed", build: manifest && manifest.build }),
      (e) => event.source && event.source.postMessage({ type: "warm-failed", error: String(e) })));
  }
});
self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET" || !request.url.startsWith(SCOPE)) return;
  if (request.url === MANIFEST_URL) {
    event.respondWith(getManifest(true).then(async () => (await (await caches.open(SHELL)).match(MANIFEST_URL)) || fetch(request)));
  } else if (request.url.startsWith(RUNTIME_DIR)) {
    event.respondWith(fromRuntime(request));
  } else {
    if (request.mode === "navigate") event.waitUntil(getManifest(true));   // a visit: look for a new release
    event.respondWith(fromShell(request));
  }
});
