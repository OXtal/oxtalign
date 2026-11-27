"""Unit-cell geometry: symmetry expansion (with position dedup), lattice images and shifts.

The dedup after symmetry expansion is the key correctness guarantee: it makes the pipeline
behave identically whether a CIF stores only the asymmetric unit (symops generate new atoms) or
the already-expanded full cell (regenerated positions collapse onto existing ones). See HOLSUX.
"""
from __future__ import annotations

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from .model import UnitCell

_DEDUP_CART_TOL_A = 0.02
_PREEXPANDED_DEDUP_CART_TOL_A = 0.005


def symop_matrices(symops: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Parse xyz triplets into (rotation (3,3), translation (3,)) acting on fractional coords."""
    out = []
    for s in symops:
        seitz = np.array(gemmi.Op(s).float_seitz())
        out.append((seitz[:3, :3], seitz[:3, 3]))
    return out


def _wrap01(frac: np.ndarray) -> np.ndarray:
    f = np.mod(frac, 1.0)
    # guard against fp producing exactly 1.0 (cKDTree boxsize requires [0, 1))
    return np.clip(f, 0.0, np.nextafter(1.0, 0.0))


def _min_image_distances(delta_frac: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """Cartesian lengths of fractional displacements taken to their nearest lattice image.

    Wrapping every fractional component into [-0.5, 0.5) *is* the minimum image whenever the
    displacement is tiny compared with the cell -- the coincident-site regime this dedup works in
    (tolerances of 0.02 A against cells of several A). For large displacements it is only an upper
    bound on the true minimum-image distance, which can never merge two sites that are far apart.
    """
    wrapped = delta_frac - np.round(delta_frac)
    return np.linalg.norm(wrapped @ lattice, axis=1)


def perpendicular_widths(cell: UnitCell) -> np.ndarray:
    """Distance (A) between opposite faces of the cell along a, b, c: 1 / |reciprocal vector|."""
    return 1.0 / np.linalg.norm(cell.frac, axis=1)


def boundary_images(frac: np.ndarray, cell: UnitCell, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """Lattice images of in-cell sites that fall within ``margin`` A outside the unit cell.

    ``frac`` must lie in [0, 1). Returns (index (K,), integer shift (K, 3)) for every image
    ``frac[index] + shift`` (shift != 0) inside the cell padded by ``margin`` on every face, i.e. every
    image that can lie within ``margin`` of a point of the cell. Thin cells get several shells.
    """
    pad = margin / perpendicular_widths(cell)                       # fractional padding per axis
    reach = np.ceil(pad).astype(int)
    ranges = [np.arange(-r, r + 1) for r in reach]
    shifts = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)
    r0, r1, r2 = (int(r) for r in reach)
    centre = (r0 * (2 * r1 + 1) + r1) * (2 * r2 + 1) + r2                # row of the zero shift
    shifts = np.delete(shifts, centre, axis=0)                      # the zero shift
    if not len(shifts) or not len(frac):
        return np.empty(0, dtype=int), np.empty((0, 3), dtype=int)
    # The test is separable by axis: frac + shift inside [-pad, 1 + pad] per axis, the same float
    # additions and comparisons as on the (S, N, 3) stack, combined over the shift grid in its C order.
    low, high = -pad, 1.0 + pad
    ok = []
    for a in range(3):
        moved = frac[:, a][None, :] + ranges[a][:, None]          # (2 r_a + 1, N)
        ok.append((moved >= low[a]) & (moved <= high[a]))
    inside = ok[0][:, None, None, :] & ok[1][None, :, None, :] & ok[2][None, None, :, :]
    inside = inside.reshape(-1, len(frac))
    inside = np.delete(inside, centre, axis=0)
    s_idx, index = np.nonzero(inside)
    return index, shifts[s_idx]


def _coincident_pairs(cand: np.ndarray, cell: UnitCell, radius: float) -> np.ndarray:
    """Index pairs (i < j) of wrapped sites within ``radius`` A of each other through any lattice image."""
    index, shifts = boundary_images(cand, cell, radius)
    points = np.vstack([cand, cand[index] + shifts]) @ cell.orth.T
    owner = np.concatenate([np.arange(len(cand)), index])
    pairs = cKDTree(points).query_pairs(radius, output_type="ndarray")
    if not len(pairs):
        return np.empty((0, 2), dtype=int)
    a, b = owner[pairs[:, 0]], owner[pairs[:, 1]]
    distinct = a != b
    lo, hi = np.minimum(a, b)[distinct], np.maximum(a, b)[distinct]
    # np.unique(axis=0) of (lo, hi) rows, as one integer key per row (lexicographic order kept)
    width = int(len(cand))
    key = np.sort(lo.astype(np.int64) * width + hi)
    key = key[np.concatenate(([True], key[1:] != key[:-1]))]
    return np.stack([key // width, key % width], axis=1).astype(pairs.dtype, copy=False)


def expand_unit_cell(elements: list[str], labels: list[str], frac: np.ndarray, cell: UnitCell
                     ) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Apply all symmetry operators to the input sites and deduplicate coincident positions.

    Returns (elements, labels, fractional (M,3) in [0,1), cartesian (M,3)) for one full unit cell.
    """
    ops = symop_matrices(cell.symops)
    n = len(frac)
    cand = _wrap01(np.vstack([frac @ R.T + t for R, t in ops]))
    all_elem = list(elements) * len(ops)
    all_label = list(labels) * len(ops)
    source = np.tile(np.arange(n), len(ops))

    # A special-position molecule can map one labeled site onto a differently labeled site,
    # so exact cross-site coincidences must collapse. The tighter cross-site tolerance and
    # element guard preserve distinct sites near a symmetry plane. Greedy representatives
    # (in candidate order) avoid transitive A~B~C over-merging: a site is dropped only when it
    # coincides with an earlier site that was itself kept.
    keep = np.ones(len(cand), dtype=bool)
    pairs = _coincident_pairs(cand, cell, _DEDUP_CART_TOL_A * 1.5)
    if len(pairs):
        codes = {e: k for k, e in enumerate(dict.fromkeys(all_elem))}
        element_code = np.fromiter(map(codes.__getitem__, all_elem), dtype=int, count=len(all_elem))
        i, j = pairs[:, 0], pairs[:, 1]
        same = element_code[i] == element_code[j]
        i, j = i[same], j[same]
        distances = _min_image_distances(cand[j] - cand[i], cell.lattice_vectors)
        tolerances = np.where(source[i] == source[j], _DEDUP_CART_TOL_A, _PREEXPANDED_DEDUP_CART_TOL_A)
        close = distances < tolerances
        i, j = i[close], j[close]
        # The greedy pass in order of b: keep[b] = not any(keep[a] for the pairs (a, b)), every a < b.
        # Resolved in rounds instead of pair by pair: a site is decided once all of its earlier
        # partners are, and the lowest undecided site always is.
        if len(i):
            state = np.ones(len(cand), dtype=np.int8)         # 0 undecided, 1 kept, 2 dropped
            state[np.unique(j)] = 0
            while True:
                open_b = state[j] == 0
                if not open_b.any():
                    break
                a, b = i[open_b], j[open_b]
                hit = np.zeros(len(cand), dtype=bool)
                hit[b[state[a] == 1]] = True                  # an earlier kept partner: dropped
                pending = np.zeros(len(cand), dtype=bool)
                pending[b[state[a] == 0]] = True              # an earlier partner still open
                todo = np.unique(b)
                state[todo[hit[todo]]] = 2
                ready = todo[~hit[todo] & ~pending[todo]]
                state[ready] = 1
            keep = state != 2

    kept = np.flatnonzero(keep)
    keep_frac = cand[kept]
    kept_list = kept.tolist()
    keep_elem = [all_elem[i] for i in kept_list]
    keep_label = [all_label[i] for i in kept_list]
    keep_cart = keep_frac @ cell.orth.T
    return keep_elem, keep_label, keep_frac, keep_cart


_GRIDS: dict[int, np.ndarray] = {}
_GRID_CACHE_MAX = 8           # cells out; (2k+1)^3 rows each, so only the common small grids are kept


def lattice_shifts(cell: UnitCell, k: int) -> np.ndarray:
    """Cartesian translation vectors for all integer cell shifts in [-k, k]^3, in C order of the
    three indices (the row of shift (i, j, l) is ((i + k) (2k + 1) + (j + k)) (2k + 1) + (l + k))."""
    grid = _GRIDS.get(k)
    if grid is None:
        rng = np.arange(-k, k + 1)
        grid = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), axis=-1).reshape(-1, 3).astype(float)
        if k <= _GRID_CACHE_MAX:
            _GRIDS[k] = grid
    return grid @ cell.lattice_vectors
