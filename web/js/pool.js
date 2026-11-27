// A small pool of Pyodide workers. Worker 0 starts with the page and serves the Compare tab;
// batch runs grow the pool on demand. Each worker holds its own copy of the structures it needs
// (pickled once by whichever worker parsed the file, then handed to the others).

const WORKER_URL = new URL("../worker.js", import.meta.url);

// Each interpreter costs about 300 MB of memory once numpy and scipy are imported (measured:
// 0.45 GB for the tab with one worker, 2.4 GB with eight), so the pool is capped well below the
// core count of a large machine and, where the browser says how much memory the device has
// (Chromium's navigator.deviceMemory, which tops out at 8), at about 30% of it.
export const MAX_WORKERS = 8;
export const WORKER_MB = 300;
export function defaultWorkers() {
  const cores = navigator.hardwareConcurrency || 4;
  const byCores = cores > 4 ? cores - 1 : cores;
  const gb = navigator.deviceMemory;
  const byMemory = gb ? Math.floor((gb * 1024 * 0.3) / WORKER_MB) : 4;      // unknown: stay modest
  return Math.max(1, Math.min(MAX_WORKERS, byCores, Math.max(2, byMemory)));
}

class PyWorker {
  constructor(index, onEvent) {
    this.index = index;
    this.busy = false;
    this.keys = new Set();
    this.pending = new Map();
    this.seq = 0;
    this.info = null;
    this.timing = null;
    this.dead = false;
    this.worker = new Worker(WORKER_URL, { type: "module", name: `oxtalign-${index}` });
    this.ready = new Promise((resolve, reject) => {
      this.worker.onmessage = ({ data }) => {
        if (data.event === "ready") {
          this.info = data.info;
          this.timing = data.timing;
          onEvent(this, data);
          resolve(this);
        } else if (data.event === "fatal") {
          this.dead = true;
          this.failure = data.error;
          onEvent(this, data);
          reject(new Error(data.error));
        } else if (data.event) {
          onEvent(this, data);
        } else {
          const p = this.pending.get(data.id);
          if (!p) return;
          this.pending.delete(data.id);
          if (data.ok) p.resolve(data.value);
          else p.reject(Object.assign(new Error(data.error), { detail: data.detail }));
        }
      };
      this.worker.onerror = (e) => {
        this.dead = true;
        const err = new Error(e.message || "worker failed to start");
        this.failure = err.message;
        onEvent(this, { event: "fatal", error: err.message });
        reject(err);
        for (const p of this.pending.values()) p.reject(err);
        this.pending.clear();
      };
    });
    this.ready.catch(() => {});
  }

  call(op, args, transfer) {
    return new Promise((resolve, reject) => {
      const id = ++this.seq;
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, op, args }, transfer || []);
    });
  }

  terminate() {
    this.dead = true;
    this.worker.terminate();
    const err = new Error("cancelled");
    for (const p of this.pending.values()) p.reject(err);
    this.pending.clear();
  }
}

export class Pool {
  constructor(onEvent = () => {}) {
    this.onEvent = onEvent;
    this.workers = [];
    this.queue = [];
    this.blobs = new Map(); // key -> Uint8Array (pickled Structure), for workers that join later
    this.spawn();
  }

  get primary() {
    return this.workers[0];
  }

  spawn() {
    const w = new PyWorker(this.workers.length, (worker, data) => this.onEvent(worker, data));
    this.workers.push(w);
    w.ready.then(() => this.pump(), () => this.pump());
    return w;
  }

  /** Grow to `n` workers and wait until all of them are ready. */
  async ensure(n) {
    while (this.workers.length < n) this.spawn();
    await Promise.all(this.workers.slice(0, n).map((w) => w.ready));
    return this.workers.slice(0, n);
  }

  /** Run `op` on an idle worker (or on worker `pin`). Front-of-queue when `urgent`. */
  submit(op, args, { pin = null, urgent = false, transfer = null, group = null } = {}) {
    return new Promise((resolve, reject) => {
      const task = { op, args, pin, transfer, group, resolve, reject };
      if (urgent) this.queue.unshift(task);
      else this.queue.push(task);
      this.pump();
    });
  }

  pump() {
    for (let i = 0; i < this.queue.length; ) {
      const task = this.queue[i];
      const eligible = (w) => w && !w.dead && (!task.group || task.group.has(w));
      const ready = (w) => eligible(w) && w.info && !w.busy;
      const pinned = task.pin != null ? this.workers[task.pin] : null;
      const worker = task.pin != null ? (ready(pinned) ? pinned : null) : this.workers.find(ready);
      if (!worker) {
        if (task.pin != null ? eligible(pinned) : this.workers.some(eligible)) { i++; continue; }
        this.queue.splice(i, 1);
        task.reject(new Error(pinned && pinned.failure || "No comparison worker is available. Reload the page and try again."));
        continue;
      }
      this.queue.splice(i, 1);
      worker.busy = true;
      const args = typeof task.args === "function" ? task.args(worker) : task.args;
      worker.call(task.op, args, task.transfer).then(
        (v) => { worker.busy = false; task.resolve(v); this.pump(); },
        (e) => { worker.busy = false; task.reject(e); this.pump(); },
      );
    }
  }

  /** Drop every queued task belonging to `group` (in-flight ones finish and are ignored by the caller). */
  cancel(group) {
    const err = new Error("cancelled");
    this.queue = this.queue.filter((t) => {
      if (t.group !== group) return true;
      t.reject(err);
      return false;
    });
  }

  /**
   * Parse many files across `workers`, then make sure each of those workers holds every structure.
   * files: [{ key, name, text }]. Returns summaries (or { error }) in input order.
   */
  async loadAll(files, { hydrogens = false, workers, onProgress = () => {}, signal = {} } = {}) {
    const group = new Set(workers);
    const out = new Array(files.length);
    let done = 0;
    await Promise.all(files.map((f, i) => {
      let parsedBy = null;
      return this.submit("add", (w) => { parsedBy = w; return { key: f.key, name: f.name, text: f.text, hydrogens, wantBlob: true }; }, { group })
        .then((s) => {
          this.blobs.set(f.key, s.blob);
          parsedBy.keys.add(f.key);
          delete s.blob;
          out[i] = s;
        }, (e) => { out[i] = { key: f.key, error: e.message }; })
        .finally(() => { if (!signal.cancelled) onProgress(++done, files.length); });
    }));
    if (signal.cancelled) return out;
    await this.share(files.filter((_, i) => !out[i].error).map((f) => f.key), workers);
    return out;
  }

  /** Hand the pickled structures `keys` to every worker in `workers` that lacks them. */
  async share(keys, workers) {
    await Promise.all(workers.map((w) => {
      const items = keys.filter((k) => !w.keys.has(k) && this.blobs.has(k)).map((k) => ({ key: k, blob: this.blobs.get(k) }));
      if (!items.length) return null;
      return this.submit("put", { items }, { pin: w.index }).then(() => items.forEach((it) => w.keys.add(it.key)));
    }));
  }

  /** Forget structures whose key starts with `prefix`, everywhere. */
  async forget(prefix) {
    for (const k of [...this.blobs.keys()]) if (k.startsWith(prefix)) this.blobs.delete(k);
    await Promise.all(this.workers.filter((w) => w.info && !w.dead).map((w) => {
      const keys = [...w.keys].filter((k) => k.startsWith(prefix));
      if (!keys.length) return null;
      keys.forEach((k) => w.keys.delete(k));
      return this.submit("drop", { keys }, { pin: w.index });
    }));
  }

  /**
   * Run chunked jobs over `workers`. `jobs` is an array; `run(chunk)` -> [op, args]; chunks grow
   * until one takes about `targetMs`, so progress stays smooth and a cancel takes effect quickly.
   */
  async mapChunks(jobs, run, { workers, onChunk = () => {}, signal = {}, targetMs = 250, firstChunk = 1 } = {}) {
    const group = new Set(workers);
    signal.group = group;
    let next = 0;
    let size = firstChunk;
    const lane = async () => {
      while (next < jobs.length && !signal.cancelled) {
        const chunk = jobs.slice(next, next + Math.max(1, Math.round(size)));
        next += chunk.length;
        const [op, args] = run(chunk);
        const t = performance.now();
        let rows;
        try {
          rows = await this.submit(op, args, { group });
        } catch (e) {
          if (signal.cancelled) return;
          throw e;
        }
        const per = (performance.now() - t) / chunk.length;
        size = Math.min(64, Math.max(1, 0.5 * size + 0.5 * (targetMs / Math.max(per, 0.5))));
        if (!signal.cancelled) onChunk(rows, chunk);
      }
    };
    await Promise.all(workers.map(() => lane()));
  }
}
