"""The Python half of the web worker: a thin JSON bridge over oxtalign's public API.

Runs inside Pyodide. Every function returns a JSON string (NaN/inf become null) except ``dump``,
which returns pickled bytes so a structure parsed in one worker can be handed to the others.
Comparison, loading, overlay, profile and scoring work use the library's entry points.
Result fields this file does not know about are passed through so they can appear in the UI.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import pickle
import time
from collections import Counter

import numpy as np

import oxtalign
from oxtalign import compare as _compare
from oxtalign import from_pdb, from_xyz, load, match_profile
from oxtalign import overlay as _overlay

STORE: dict[str, object] = {}        # key -> Structure


def _plain(x):
    """Recursively convert to JSON-safe builtins."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return _plain(x.item())
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    return str(x)


def _json(x) -> str:
    return json.dumps(_plain(x), separators=(",", ":"))


def runtime_info() -> str:
    import gemmi
    import scipy

    fast = {}
    try:
        from scipy.spatial.distance import cdist

        from oxtalign import align
        fast["cdist_kernel"] = align._cdist is not cdist
    except Exception as e:                                   # internals moved: report, don't fail
        fast["cdist_kernel"] = f"unknown ({e})"
    try:
        from numpy.linalg import _umath_linalg as ula
        probe = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]])
        fast["svd_gufunc"] = all(np.array_equal(a, b) for a, b in zip(
            ula.svd_f(probe, signature="d->ddd"), np.linalg.svd(probe), strict=True))
    except Exception as e:
        fast["svd_gufunc"] = f"unavailable ({e})"
    return _json({"oxtalign": oxtalign.__version__, "gemmi": gemmi.__version__,
                  "numpy": np.__version__, "scipy": scipy.__version__, "fast_paths": fast})


# ---------------------------------------------------------------------------------------------
# structures

def _sniff(name: str, text: str) -> str:
    ext = os.path.splitext(name)[1].lower()
    if ext in (".pdb", ".ent"):
        return "pdb"
    if ext in (".xyz", ".extxyz"):
        return "xyz"
    if ext in (".cif", ".mmcif"):
        return "cif"
    head = text.lstrip()[:4000]
    first = head.splitlines()[0].strip() if head else ""
    if first.isdigit():
        return "xyz"
    if "data_" in head or "_atom_site" in head or "loop_" in head:
        return "cif"
    if any(line[:6] in ("ATOM  ", "HETATM", "CRYST1") for line in head.splitlines()):
        return "pdb"
    return "cif"


def _summary(s) -> dict:
    mols = s.molecules
    species = Counter(m.species_key for m in mols)
    formulas = {}
    for m in mols:
        formulas.setdefault(m.species_key, m.formula())
    cell = None
    if s.cell is not None:
        c = s.cell
        cell = {"a": c.a, "b": c.b, "c": c.c, "alpha": c.alpha, "beta": c.beta, "gamma": c.gamma,
                "volume": c.volume, "n_symops": len(c.symops)}
    return {"n_molecules": len(mols), "n_atoms": sum(m.n_atoms for m in mols),
            "species": [{"formula": formulas[k], "count": v, "n_atoms": next(
                m.n_atoms for m in mols if m.species_key == k)} for k, v in species.most_common()],
            "cell": cell}


def add(key: str, name: str, text: str, include_hydrogens: bool = False) -> str:
    """Parse one file's text, keep the Structure under ``key``, return a summary."""
    t0 = time.perf_counter()
    kind = _sniff(name, text)
    safe = os.path.basename(name.replace("\\", "/")) or "structure"
    if not os.path.splitext(safe)[1]:
        safe += "." + kind
    folder = f"/work/{abs(hash(key))}"
    os.makedirs(folder, exist_ok=True)
    path = f"{folder}/{safe}"
    with open(path, "w") as fh:
        fh.write(text)
    try:
        if kind == "pdb":
            s = from_pdb(path, include_hydrogens=include_hydrogens)
        elif kind == "xyz":
            s = from_xyz(path, include_hydrogens=include_hydrogens)
        else:
            s = load(path, include_hydrogens=include_hydrogens)
    finally:
        os.remove(path)
    s.source = safe
    STORE[key] = s
    return _json({"key": key, "format": kind, "ms": (time.perf_counter() - t0) * 1e3, **_summary(s)})


def dump(key: str) -> bytes:
    return pickle.dumps(STORE[key], protocol=pickle.HIGHEST_PROTOCOL)


def put(key: str, blob) -> None:
    STORE[key] = pickle.loads(blob.to_bytes() if hasattr(blob, "to_bytes") else bytes(blob))


def drop(keys) -> None:
    for k in list(keys):
        STORE.pop(k, None)


def clear() -> None:
    STORE.clear()


# ---------------------------------------------------------------------------------------------
# comparisons

def _kw(opts: dict) -> dict:
    kw = {"n": int(opts.get("n", 15)),
          "mol_rmsd_tol": float(opts.get("tol", 1.0)),
          "allow_inversion": bool(opts.get("inversion", False)),
          "allow_partial": bool(opts.get("partial", False)),
          "search": "exhaustive" if opts.get("thorough") else "standard",
          "symmetric": bool(opts.get("symmetric", False))}
    return kw


def _result(r) -> dict:
    """ComparisonResult -> dict, keeping every field (known or added later) except bulky arrays."""
    out = {}
    for f in dataclasses.fields(r):
        v = getattr(r, f.name)
        if f.name == "transform":
            continue
        out[f.name] = v
    return out


def compare(a: str, b: str, opts_json: str) -> str:
    t0 = time.perf_counter()
    r = _compare(STORE[a], STORE[b], **_kw(json.loads(opts_json)))
    return _json({**_result(r), "ms": (time.perf_counter() - t0) * 1e3})


def overlay(a: str, b: str, opts_json: str) -> str:
    """One pairwise comparison with everything the result page needs: numbers + overlay geometry."""
    opts = json.loads(opts_json)
    kw = _kw(opts)
    n = kw.pop("n")
    tol = kw.pop("mol_rmsd_tol")
    t0 = time.perf_counter()
    r, payload = _overlay.compare_overlay(STORE[a], STORE[b], n=n, match_tol=tol, **kw)
    result = _result(r)
    return _json({"result": {**result, "ms": (time.perf_counter() - t0) * 1e3},
                  "payload": payload, "swapped": r.anchor == "b"})


def profile(a: str, b: str, opts_json: str) -> str:
    kw = _kw(json.loads(opts_json))
    kw.pop("mol_rmsd_tol")
    return _json(match_profile(STORE[a], STORE[b], tols=(1.0, 2.0, 3.0), **kw))


def export_html(payload_json: str) -> str:
    return _overlay.render_html(json.loads(payload_json))


def export_pdb(payload_json: str) -> str:
    return _overlay.pdb_text(json.loads(payload_json))


def _rank(r):
    """Best truth = a passing match with the lowest RMSD_n, else the most molecules matched
    (the ordering `oxtalign score` uses)."""
    if r is None:
        return (-1, -1, 0.0)
    ok = 1 if r.status in ("full", "partial") else 0
    rms = -r.rmsd_n if r.rmsd_n == r.rmsd_n else -1e9
    return (ok, r.n_matched, rms)


def score(pred: str, truths_json: str, opts_json: str) -> str:
    """Score one prediction against its reference set, with the columns of `oxtalign score`."""
    opts = json.loads(opts_json)
    kw = _kw(opts)
    n, tol = kw["n"], kw["mol_rmsd_tol"]
    need = math.ceil(n * 0.5)
    t0 = time.perf_counter()
    p = STORE[pred]
    try:
        from oxtalign.batch import intermolecular_clash
        clash = bool(intermolecular_clash(p) > float(opts.get("clash_tol", 0.4)))
    except Exception:
        clash = None
    best, best_key = None, None
    for tk in json.loads(truths_json):
        r = _compare(p, STORE[tk], **kw)
        if _rank(r) > _rank(best):
            best, best_key = r, tk
    if best is None:
        row = {"best": None, "passed": False, "clash": clash, "nmatched_1": 0, "rmsd_1": None,
               "n_matched": 0, "rmsd_n": None, "status": "no_truth", "inverted": False}
    else:
        r1 = best.rmsd_1 if best.rmsd_1 is not None else float("nan")
        row = {**{k: v for k, v in _result(best).items()
                  if k not in ("per_molecule_rmsd", "radius_of_gyration")},
               "best": best_key, "passed": bool(best.n_matched >= need and not clash), "clash": clash,
               "nmatched_1": int(r1 == r1 and r1 < float(opts.get("lattice_tol", 0.5))),
               "rmsd_1": r1, "rmsd_n": best.rmsd_n if best.n_matched > 0 else float("nan")}
    row.update(pred=pred, n=n, tol=tol, ms=(time.perf_counter() - t0) * 1e3)
    return _json(row)
