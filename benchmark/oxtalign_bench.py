"""OXtalign side of the COMPACK comparison: per-pair timing, throughput vs workers, shell-size sweep,
and the agreement summary. Mirrors compack_bench.py; writes CSVs to the results directory.

    python benchmark/oxtalign_bench.py timing                  # one core: load + compare per pair
    python benchmark/oxtalign_bench.py agreement               # README agreement numbers (needs timing)
    python benchmark/oxtalign_bench.py scaling --workers 1,2,4,8,16,32,64 --affinity
    python benchmark/oxtalign_bench.py select-sweep-pairs --count 200
    python benchmark/oxtalign_bench.py sweep --workers 32

Inputs: the COMPACK reference table (fetch_and_compack.py), whose CIF paths are relative to the data root.
``--results`` (default $OXTALIGN_BENCH_RESULTS, else benchmark/results/) holds the tables, ``--data``
(default $OXTALIGN_BENCH_DATA, else the repository root) the CIFs. The CIFs are CSD entries and are not
distributed.

Settings are explicit and match the COMPACK runs: shell n = 15 (``--shell``), inversion allowed
(``--no-inversion`` turns it off), search="standard" (``--search``), per-molecule tolerance 1 A,
heavy atoms, bonds perceived. One BLAS thread per process.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from oxtalign import load  # noqa: E402
from oxtalign.matching import compare_structures  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("OXTALIGN_BENCH_RESULTS", REPO / "benchmark" / "results"))
DATA = Path(os.environ.get("OXTALIGN_BENCH_DATA", REPO))
SETTINGS = dict(allow_inversion=True, search="standard", mol_rmsd_tol=1.0)   # set from the command line
_STRUCTS: dict = {}


def all_pairs():
    seen = {}
    for r in csv.DictReader(open(RESULTS / "compack_reference.csv")):
        seen.setdefault((r["a_path"], r["b_path"]), r)
    return sorted(seen.items())


def _load(rel):
    return load(str(DATA / rel))


def _struct(rel):
    if rel not in _STRUCTS:
        _STRUCTS[rel] = _load(rel)
    return _STRUCTS[rel]


_UNLOADABLE: set = set()


def _loadable(rel):
    """Whether a structure assembles at all, memoized. A coordination polymer / metal salt whose
    covalent-radius bonding percolates has no finite whole molecule, so RMSD_n is undefined for it."""
    if rel in _UNLOADABLE:
        return False
    try:
        _struct(rel)
        return True
    except Exception:
        _UNLOADABLE.add(rel)
        return False


def _row(a, b, size, r, t):
    return {"a": a, "b": b, "shell": size, "t": t, "nmatched": r.n_matched, "rmsd": r.rmsd_n,
            "status": r.status, "inverted": r.inverted}


def run_one(a, b, size):
    A, B = _struct(a), _struct(b)
    t0 = time.perf_counter()
    r = compare_structures(A, B, n=size, **SETTINGS)
    return _row(a, b, size, r, time.perf_counter() - t0)


def _task(args):
    return run_one(*args)


def _init(structs, settings, cores=None):
    _STRUCTS.update(structs)
    SETTINGS.update(settings)
    if cores:                                   # pin this worker to one physical core (see --affinity)
        me = multiprocessing.current_process()._identity[0] - 1
        os.sched_setaffinity(0, {cores[me % len(cores)]})
    _warm_up()


def _warm_up():
    """One throw-away comparison so lazy scipy/numpy initialisation is not billed to the first task."""
    if _STRUCTS:
        first = next(iter(_STRUCTS.values()))
        compare_structures(first, first, n=5, **SETTINGS)


def _write(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


def _physical_cores():
    """One logical CPU per physical core (first sibling of each core), from /sys."""
    seen, cores = set(), []
    for cpu in sorted(os.sched_getaffinity(0)):
        sib = open(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id").read().strip()
        pkg = open(f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id").read().strip()
        if (pkg, sib) not in seen:
            seen.add((pkg, sib))
            cores.append(cpu)
    return cores


def _cost_proxy(a, b):
    """Rough per-pair cost estimate from structure size: (molecules) x (atoms), both sides."""
    A, B = _struct(a), _struct(b)
    return (len(A.molecules) + len(B.molecules)) * (sum(m.n_atoms for m in A.molecules) + sum(m.n_atoms for m in B.molecules))


def pool_run(tasks, workers, affinity=False):
    """Same dispatch as oxtalign.batch.distance_matrix: largest-expected pairs first, chunks of len/(16 W).

    Workers are forked from this process, so they inherit the preloaded structures instead of receiving
    a pickled copy each. Pool start-up is inside the timed wall time."""
    keep = [t for t in tasks if _loadable(t[0]) and _loadable(t[1])]
    if len(keep) < len(tasks):
        bad = {p for t in tasks for p in t[:2] if not _loadable(p)}
        print(f"  skipping {len(tasks) - len(keep)} pair(s) over {len(bad)} structures that do not "
              f"assemble into whole molecules", flush=True)
    tasks = keep
    cores = _physical_cores() if affinity else None
    tasks = sorted(tasks, key=lambda t: -_cost_proxy(t[0], t[1]))
    chunk = max(1, len(tasks) // (workers * 16))
    _warm_up()
    t0 = time.perf_counter()
    if workers == 1:
        rows = [_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"), initializer=_init,
                                 initargs=(_STRUCTS, dict(SETTINGS), cores)) as ex:
            rows = list(ex.map(_task, tasks, chunksize=chunk))
    return rows, time.perf_counter() - t0


def timing(size, passes):
    """One process, one pair at a time, as a user comparing two files would: both CIFs loaded afresh
    (t_load), then compared (t, structure caches cold). Per-pair times are medians over the passes."""
    pairs = [k for k, _ in all_pairs()]
    first = pairs[0]
    compare_structures(_load(first[0]), _load(first[1]), n=size, **SETTINGS)      # warm-up
    times: dict = {}
    out = {}
    for _ in range(passes):
        for a, b in pairs:
            t0 = time.perf_counter()
            try:
                A, B = _load(a), _load(b)
            except Exception:
                continue
            t1 = time.perf_counter()
            r = compare_structures(A, B, n=size, **SETTINGS)
            t2 = time.perf_counter()
            times.setdefault((a, b), []).append((t1 - t0, t2 - t1))
            out[(a, b)] = r
    rows = []
    for (a, b), ts in times.items():
        row = _row(a, b, size, out[(a, b)], float(np.median([t for _, t in ts])))
        row["t_load"] = float(np.median([t for t, _ in ts]))
        rows.append(row)
    skipped = len(pairs) - len(rows)
    t = np.array([r["t"] for r in rows]) * 1e3
    tl = np.array([r["t_load"] for r in rows]) * 1e3
    te = t + tl
    print(f"{len(rows)} pairs ({skipped} do not assemble), {passes} pass(es), settings n={size} {SETTINGS}")
    for name, x in (("load both CIFs", tl), ("compare", t), ("load + compare", te)):
        print(f"  {name:15s} median {np.median(x):6.2f} ms  mean {x.mean():6.2f} ms  "
              f"p95 {np.percentile(x, 95):6.2f}  max {x.max():7.1f}  total {x.sum() / 1e3:6.1f} s")
    return rows


def agreement(size):
    """The README's agreement numbers: this engine's timing table against COMPACK's (compack_bench.py
    timing, 20 s timeout), on the same pairs; full match = all n molecules within tolerance, RMSD < 1 A."""
    source = {k: r.get("source") or "all" for k, r in all_pairs()}
    ours = {(r["a"], r["b"]): r for r in csv.DictReader(open(RESULTS / f"oxtalign_timing_n{size}.csv"))}
    cc = {(r["a"], r["b"]): r for r in csv.DictReader(open(RESULTS / f"compack_timing_n{size}.csv"))}

    def full(r):
        try:
            rmsd = float(r["rmsd"])
        except ValueError:
            rmsd = float("nan")
        return int(r["nmatched"]) == size and not math.isnan(rmsd) and rmsd < 1.0

    both, groups = [], {}
    for key, c in cc.items():
        o = ours.get(key)
        o_full, c_full = o is not None and full(o), full(c)
        g = groups.setdefault(source.get(key, "all"), [0, 0, 0, 0, 0])
        g[0] += 1
        g[1] += o_full == c_full
        g[2] += o_full and not c_full
        g[3] += c_full and not o_full
        g[4] += bool(c["error"])
        if o_full and c_full:
            both.append(abs(float(o["rmsd"]) - float(c["rmsd"])))
    print(f"full matches by both engines: {len(both)}, mean |RMSD_{size} difference| {np.mean(both):.4f} A, "
          f"median {np.median(both):.4f} A, max {np.max(both):.3f} A")
    for name, (n, agree, ours_only, cc_only, err) in sorted(groups.items()):
        print(f"  {name:8s} {n:5d} pairs: same full-match decision {agree} ({100 * agree / n:.1f}%), "
              f"OXtalign-only {ours_only}, COMPACK-only {cc_only}, COMPACK error or timeout {err}")


def main():
    global RESULTS, DATA
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["timing", "agreement", "scaling", "sweep", "select-sweep-pairs"])
    ap.add_argument("--results", type=Path, default=RESULTS, help="tables directory (default: %(default)s)")
    ap.add_argument("--data", type=Path, default=DATA, help="root the CIF paths are relative to")
    ap.add_argument("--shell", type=int, default=15)
    ap.add_argument("--shells", default="1,2,3,5,8,10,15,20,25,30,40,50,75,100,150")
    ap.add_argument("--search", default="standard", choices=["standard", "exhaustive"])
    ap.add_argument("--no-inversion", action="store_true", help="proper rotations only (COMPACK ran with "
                    "inversion allowed)")
    ap.add_argument("--workers", default="1")
    ap.add_argument("--passes", type=int, default=3, help="timing: passes per pair (median reported)")
    ap.add_argument("--repeat", type=int, default=1, help="scaling: copies of the pair list per run")
    ap.add_argument("--pairs", type=Path, default=None, help="sweep pairs table (default: results/sweep_pairs.csv)")
    ap.add_argument("--count", type=int, default=200, help="select-sweep-pairs: pairs to draw (half matched)")
    ap.add_argument("--affinity", action="store_true", help="pin each worker to its own physical core")
    args = ap.parse_args()
    RESULTS, DATA = args.results, args.data
    SETTINGS.update(allow_inversion=not args.no_inversion, search=args.search)
    pairs_path = args.pairs or RESULTS / "sweep_pairs.csv"

    if args.mode == "select-sweep-pairs":
        # half the pairs COMPACK matched fully at n=15, half it clearly did not (no COMPACK error).
        rng = random.Random(7)
        rows = [r for _, r in all_pairs() if not r["error"]]
        same = [r for r in rows if int(r["ccdc_nmatched_15"]) == 15]
        diff = [r for r in rows if int(r["ccdc_nmatched_15"]) < 8]
        half = args.count // 2
        pick = rng.sample(same, min(half, len(same))) + rng.sample(diff, min(half, len(diff)))
        _write([{"family": r["family"], "a_path": r["a_path"], "b_path": r["b_path"],
                 "ccdc_nmatched_15": r["ccdc_nmatched_15"], "ccdc_rmsd_15": r["ccdc_rmsd_15"]} for r in pick],
               pairs_path)
        return
    if args.mode == "timing":
        _write(timing(args.shell, args.passes), RESULTS / f"oxtalign_timing_n{args.shell}.csv")
        return
    if args.mode == "agreement":
        agreement(args.shell)
        return
    if args.mode == "scaling":
        tasks = [(a, b, args.shell) for (a, b), _ in all_pairs()] * args.repeat
        out = []
        for w in [int(x) for x in args.workers.split(",")]:
            rows, wall = pool_run(tasks, w, args.affinity)
            cpu = sum(r["t"] for r in rows)
            out.append({"engine": "oxtalign", "shell": args.shell, "workers": w, "comparisons": len(rows),
                        "wall_s": wall, "pairs_per_s": len(rows) / wall, "cpu_s": cpu})
            print(f"workers={w:3d}: {len(rows)} comparisons in {wall:.2f}s = {len(rows)/wall:.1f} pairs/s"
                  f"  (in-worker compute {cpu:.1f}s -> {100*cpu/(w*wall):.0f}% of {w} cores busy)", flush=True)
        _write(out, RESULTS / f"oxtalign_scaling_n{args.shell}.csv")
        return
    pairs = [(r["a_path"], r["b_path"]) for r in csv.DictReader(open(pairs_path))]
    shells = [int(x) for x in args.shells.split(",")]
    tasks = [(a, b, s) for s in shells for a, b in pairs]
    rows, _ = pool_run(tasks, int(args.workers))
    _write(rows, RESULTS / "oxtalign_shell_sweep.csv")
    for s in shells:
        ts = sorted(r["t"] for r in rows if r["shell"] == s)
        print(f"shell {s:3d}: median {1000*ts[len(ts)//2]:.1f} ms  max {1000*ts[-1]:.0f} ms")


if __name__ == "__main__":
    main()
