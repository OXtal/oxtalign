# Benchmarks

The scripts behind the numbers and figures in the main README's Benchmarks section. The CIFs are CSD entries
and COMPACK's outputs are CSD-derived, so neither is distributed: the COMPACK side needs a CSD licence and the
CCDC Python API, and the OXtalign side needs the same CIFs.

| Script | What it does |
|---|---|
| `fetch_and_compack.py` | (CCDC env) samples the CSD refcode families, writes their CIFs and runs COMPACK on every pair -> `compack_reference.csv` (the 2,000-pair set) |
| `compack_bench.py` | (CCDC env) COMPACK one-core timing, throughput vs workers and shell-size sweep |
| `oxtalign_bench.py` | the same three runs for OXtalign, plus `agreement` (the agreement numbers) and `select-sweep-pairs` |
| `deformation_sweep.py`, `csp_demo.py` | the perturbation sweep and the 30 predicted CAPRYL clusters |
| `plot_figures.py` | renders `docs/figures/*.png` from the tables (needs the `viz` extra) |

**Paths.** Tables are read from and written to `$OXTALIGN_BENCH_RESULTS` (default `benchmark/results/`, git-ignored);
the CIF paths in them are relative to `$OXTALIGN_BENCH_DATA` (default: the repository root, where
`fetch_and_compack.py` puts the CIFs under `tests/data/`).

**Settings.** Every run states its settings instead of relying on library defaults. OXtalign: shell n = 15,
per-molecule tolerance 1 Å, heavy atoms, bonds perceived, `search="standard"` and inversion allowed, as for
COMPACK (`--search` and `--no-inversion` change them). COMPACK: `PackingSimilarity` with shell 15, 50 % distance
and 75° angle tolerances, hydrogens and bond counts/types ignored, inversion allowed, 20 s timeout (15 s in
`fetch_and_compack.py`). One BLAS thread per process.

```bash
micromamba run -n ccdc python benchmark/fetch_and_compack.py --families 330 --jobs 32
micromamba run -n ccdc python benchmark/compack_bench.py timing
micromamba run -n ccdc python benchmark/compack_bench.py scaling --workers 2,4,8,16,32,64
micromamba run -n ccdc python benchmark/compack_bench.py sweep --workers 32

taskset -c 30 python benchmark/oxtalign_bench.py timing                 # one core, median of 3 passes
python benchmark/oxtalign_bench.py agreement
taskset -c 0-63,192-255 python benchmark/oxtalign_bench.py scaling --workers 1,2,4,8,16,32,64 --repeat 10 --affinity
python benchmark/oxtalign_bench.py select-sweep-pairs --count 200
taskset -c 100-131 python benchmark/oxtalign_bench.py sweep --workers 32

python benchmark/deformation_sweep.py && python benchmark/csp_demo.py
python benchmark/plot_figures.py
```

`timing` loads both CIFs of every pair afresh and then compares them, so the compare time includes building
the shells (nothing is cached between pairs); `scaling` and `sweep` load every structure once and time the
comparisons only, as `compack_bench.py` does.

COMPACK is proprietary CCDC software, run here under our own CSD licence; OXtalign is an independent
implementation that is not affiliated with or endorsed by CCDC.
