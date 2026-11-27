"""CSP use case: 30 predicted CAPRYL clusters (mmCIF, Cartesian, no cell) vs each other and vs the
experimental structure. Writes the all-pairs RMSD_15 matrix and the per-sample match to experiment.

    python benchmark/csp_demo.py        # -> <results>/csp_demo_matrix.csv, csp_demo_vs_experiment.csv

Settings: shell 15, per-molecule tolerance 1 A, inversion allowed, search="standard". The predicted
clusters ship with the tests; the experimental CAPRYL.cif is a CSD entry (not distributed) under
<data>/tests/data/experimental, <data> being $OXTALIGN_BENCH_DATA or the repository root.
"""
import csv
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from oxtalign import compare, load  # noqa: E402
from oxtalign.batch import distance_matrix  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("OXTALIGN_BENCH_RESULTS", REPO / "benchmark" / "results"))
DATA = Path(os.environ.get("OXTALIGN_BENCH_DATA", REPO))
SETTINGS = dict(mol_rmsd_tol=1.0, allow_inversion=True, search="standard")


def main():
    preds = sorted((REPO / "tests/data/predicted").glob("CAPRYL_seed*_sample_0.cif"),
                   key=lambda p: int(p.stem.split("seed")[1].split("_")[0]))
    exp = load(str(DATA / "tests/data/experimental/CAPRYL.cif"))
    M, results, structs = distance_matrix([str(p) for p in preds], n=15, n_jobs=8, **SETTINGS)
    RESULTS.mkdir(parents=True, exist_ok=True)
    names = [p.stem.replace("_sample_0", "") for p in preds]
    with open(RESULTS / "csp_demo_matrix.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", *names])
        for name, row in zip(names, M, strict=True):
            w.writerow([name, *[("inf" if np.isinf(v) else f"{v:.4f}") for v in row]])
    with open(RESULTS / "csp_demo_vs_experiment.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["sample", "n_matched", "rmsd_15", "status"])
        w.writeheader()
        for name, s in zip(names, structs, strict=True):
            r = compare(exp, s, n=15, **SETTINGS)
            w.writerow({"sample": name, "n_matched": r.n_matched, "rmsd_15": r.rmsd_n, "status": r.status})
    print("wrote", RESULTS / "csp_demo_matrix.csv", "and csp_demo_vs_experiment.csv")


if __name__ == "__main__":
    main()
