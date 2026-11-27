#!/usr/bin/env python3
"""Measure oxtalign-in-the-browser against native, headlessly.

    python web/build.py
    uv run --with playwright python web/dev/bench.py SET_A_DIR [SET_B_DIR ...] [--native]

Serves web/ on a local port, opens web/dev/bench.html in headless Chromium, feeds it the CIFs of
each directory from disk (nothing is copied into web/) and prints cold-start, per-load and
per-comparison times and worker-pool scaling. ``--native`` also runs the same pairs in this
interpreter (needs oxtalign importable) and checks the browser's numbers against it.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import http.server
import json
import statistics as st
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

WEB = Path(__file__).resolve().parents[1]


class Quiet(http.server.SimpleHTTPRequestHandler):
    transferred = 0

    def log_message(self, *a):
        pass

    def copyfile(self, source, outputfile):
        data = source.read()
        Quiet.transferred += len(data)
        outputfile.write(data)


@contextlib.contextmanager
def serve(root: Path):
    handler = functools.partial(Quiet, directory=str(root))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()


def stats(ms):
    return f"median {st.median(ms):7.1f}  mean {st.mean(ms):7.1f}  max {max(ms):7.1f} ms"


def native(paths, n, thorough=False, symmetric=False):
    from oxtalign import load
    from oxtalign.matching import compare_structures
    loads, structs = [], []
    for p in paths:
        t = time.perf_counter()
        structs.append(load(str(p)))
        loads.append((time.perf_counter() - t) * 1e3)
    cmp, rows = [], []
    for i in range(len(structs)):
        for j in range(i + 1, len(structs)):
            t = time.perf_counter()
            r = compare_structures(structs[i], structs[j], n=n, symmetric=symmetric,
                                   search="exhaustive" if thorough else "standard")
            cmp.append((time.perf_counter() - t) * 1e3)
            rows.append([i, j, r.n_matched, None if r.rmsd_n != r.rmsd_n else round(r.rmsd_n, 6)])
    return {"loads": loads, "cmp": cmp, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--limit", type=int, default=14, help="files per directory for the serial pass")
    ap.add_argument("--native", action="store_true")
    ap.add_argument("--workers", type=int, nargs="*", default=[1, 2, 4, 8])
    ap.add_argument("--pool-set", help="directory for the pool-scaling pass (default: the last one)")
    ap.add_argument("--pool-limit", type=int, default=40)
    ap.add_argument("-n", type=int, default=15)
    ap.add_argument("--thorough", action="store_true", help='the page\'s "Thorough search" (search="exhaustive")')
    ap.add_argument("--symmetric", action="store_true", help='the page\'s "Both directions" (symmetric=True)')
    ap.add_argument("--show", nargs=2, metavar=("A", "B"), action="append", default=[],
                    help="print this pair's result (file names within a directory) in both runtimes")
    args = ap.parse_args()
    opts = {"n": args.n, "thorough": args.thorough, "symmetric": args.symmetric}

    with serve(WEB) as base, sync_playwright() as p:
        browser = p.chromium.launch()
        print("browser:", browser.version)
        page = browser.new_page()
        page.on("console", lambda m: print("  [console]", m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: print("  [pageerror]", e))
        t = time.perf_counter()
        page.goto(base + "/dev/bench.html")
        page.wait_for_function("window.benchReady")
        cold = page.evaluate("bench.cold()")
        wall = time.perf_counter() - t
        print(f"cold start (empty cache): {wall:.2f} s wall, {Quiet.transferred / 1e6:.1f} MB transferred")
        print("  stages ms:", {k: round(v) for k, v in cold["timing"].items()})
        print("  info:", json.dumps(cold["info"]))

        page2 = browser.new_page()                      # same context: HTTP cache is warm
        t = time.perf_counter()
        page2.goto(base + "/dev/bench.html")
        page2.wait_for_function("window.benchReady")
        warm = page2.evaluate("bench.cold()")
        print(f"warm start (HTTP cache):  {time.perf_counter() - t:.2f} s wall;",
              {k: round(v) for k, v in warm["timing"].items()})
        page2.close()

        for d in args.dirs:
            paths = sorted(Path(d).rglob("*.cif"))[: args.limit]
            files = [{"key": f"s{i}", "name": q.name, "text": q.read_text(errors="replace")} for i, q in enumerate(paths)]
            res = page.evaluate("([f, o]) => bench.serial(f, o)", [files, opts])
            print(f"\n{d}: {len(files)} files, {len(res['cmp'])} pairs, n={args.n}")
            print("  browser load     ", stats(res["loads"]))
            print("  browser compare  ", stats(res["cmp"]))
            if args.native:
                nat = native(paths, args.n, args.thorough, args.symmetric)
                print("  native  load     ", stats(nat["loads"]))
                print("  native  compare  ", stats(nat["cmp"]))
                print(f"  slowdown: load x{st.mean(res['loads']) / st.mean(nat['loads']):.1f}, "
                      f"compare x{st.mean(res['cmp']) / st.mean(nat['cmp']):.1f} (ratio of means)")
                same = sum(a[2] == b[2] for a, b in zip(res["rows"], nat["rows"], strict=True))
                dr = [abs(a[3] - b[3]) for a, b in zip(res["rows"], nat["rows"], strict=True)
                      if a[3] is not None and b[3] is not None]
                print(f"  agreement with native: n_matched identical on {same}/{len(nat['rows'])} pairs; "
                      f"max |dRMSD| {max(dr) if dr else 0:.2e} A over {len(dr)} pairs")
                names = [q.name for q in paths]
                for a, b in zip(res["rows"], nat["rows"], strict=True):
                    if any({names[a[0]], names[a[1]]} == set(pair) for pair in args.show):
                        print(f"    shown: {names[a[0]]} vs {names[a[1]]}: browser {a[2]}/{args.n} {a[3]}  native {b[2]}/{args.n} {b[3]}")
                    if a[2] != b[2] or (a[3] is not None and b[3] is not None and abs(a[3] - b[3]) > 1e-6):
                        print(f"    differs: {paths[a[0]].name} vs {paths[a[1]].name}: "
                              f"browser {a[2]}/{args.n} {a[3]}  native {b[2]}/{args.n} {b[3]}")
            ov = page.evaluate("([o]) => bench.overlay('s0', 's1', o)", [opts])
            print("  overlay request  ", {k: round(v, 1) for k, v in ov.items()})

        d = args.pool_set or args.dirs[-1]
        every = sorted(Path(d).rglob("*.cif"))
        count = min(args.pool_limit, len(every))
        paths = [every[int(i * len(every) / count)] for i in range(count)]       # evenly spaced, not the first few
        files = [{"key": f"s{i}", "name": q.name, "text": q.read_text(errors="replace")} for i, q in enumerate(paths)]
        if args.workers:
            print(f"\nworker pool, all-pairs over {len(files)} files from {d}")
        base_rate = None
        for w in args.workers:
            r = page.evaluate("([f, n, o]) => bench.parallel(f, n, o)", [files, w, opts])
            rate = r["pairs"] / (r["pairs_ms"] / 1e3)
            base_rate = base_rate or rate
            print(f"  {w} workers: spawn {r['spawn_ms'] / 1e3:5.2f} s  load+share {r['load_ms'] / 1e3:5.2f} s  "
                  f"{r['pairs']} pairs in {r['pairs_ms'] / 1e3:6.2f} s = {rate:6.1f} pairs/s "
                  f"(x{rate / base_rate:.2f})  failed loads {r['failed_loads']}")
        browser.close()


if __name__ == "__main__":
    main()
