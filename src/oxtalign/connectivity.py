"""Bond perception by covalent-radius cutoff.

Two atoms are bonded iff their distance <= r_cov(i) + r_cov(j) + tol. This is the *only* tolerance
in the comparison pipeline, and it is chemistry (element radii), not packing geometry — which is
why the resulting RMSD_n does not suffer COMPACK's distance/angle-tolerance fragility.

A ``pair_tol`` table replaces the single tolerance by one per element pair (sorted symbol tuple ->
tolerance in A); pairs absent from the table never bond. Reference-guided assembly uses it.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .align import _cdist
from .cell import boundary_images, lattice_shifts
from .elements import covalent_radius

BOND_TOL = 0.40
_DENSE_PAIRS = 250_000        # atom-image pairs up to which candidate bonds are taken from all distances

PairTolerance = dict[tuple[str, str], float]


def _search_tol(tol: float, pair_tol: PairTolerance | None) -> float:
    if pair_tol is None:
        return tol
    return max(pair_tol.values(), default=-np.inf)


def _allowance(elements, i: np.ndarray, j: np.ndarray, tol: float, pair_tol: PairTolerance | None):
    """Tolerance (A) for each candidate pair (i[k], j[k]): the scalar, or the pair table's entry."""
    if pair_tol is None:
        return tol
    kinds = sorted(set(elements))
    code = {e: k for k, e in enumerate(kinds)}
    table = np.full((len(kinds), len(kinds)), -np.inf)
    for (a, b), value in pair_tol.items():
        if a in code and b in code:
            table[code[a], code[b]] = table[code[b], code[a]] = value
    codes = np.fromiter(map(code.__getitem__, elements), dtype=int, count=len(elements))
    return table[codes[i], codes[j]]


def perceive_bonds(coords: np.ndarray, elements: list[str], tol: float = BOND_TOL, *,
                   fast: bool = False, radii: np.ndarray | None = None,
                   pair_tol: PairTolerance | None = None) -> np.ndarray:
    """Return bonded index pairs as an (K, 2) int array (i < j) among the given atoms.

    ``fast=True`` builds a cheaper (unbalanced) KD-tree for large clouds: ``query_pairs`` is an exact
    predicate, so the pair *set* is unchanged and only its order can differ -- callers whose result
    depends on bond order must keep the default tree. ``radii`` passes in per-atom covalent radii a
    caller already holds, in which case ``elements`` may be None (not with ``pair_tol``).
    """
    n = len(coords)
    reach_tol = _search_tol(tol, pair_tol)
    if n < 2 or not np.isfinite(reach_tol):
        return np.empty((0, 2), dtype=int)
    if radii is None:
        radius_of = {e: covalent_radius(e) for e in set(elements)}  # one lookup per unique element
        radii = np.fromiter(map(radius_of.__getitem__, elements), dtype=float, count=n)
    tree = (cKDTree(coords, balanced_tree=False, compact_nodes=False) if fast
            else cKDTree(coords))
    pairs = tree.query_pairs(2.0 * radii.max() + reach_tol, output_type="ndarray")
    if len(pairs) == 0:
        return np.empty((0, 2), dtype=int)
    i, j = pairs[:, 0], pairs[:, 1]
    d = np.linalg.norm(coords[i] - coords[j], axis=1)
    return pairs[d <= radii[i] + radii[j] + _allowance(elements, i, j, tol, pair_tol)]


def perceive_periodic_bonds(cart: np.ndarray, frac: np.ndarray, radii: np.ndarray, cell,
                            tol: float = BOND_TOL, *, elements: list[str] | None = None,
                            pair_tol: PairTolerance | None = None
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bonds of one unit cell under periodic boundary conditions, by the same distance criterion.

    ``frac`` (in [0, 1)) and ``cart`` are the cell's atoms. Returns directed edges (src, dst, shift):
    atom ``src`` in the reference cell is bonded to the image of atom ``dst`` displaced by the integer
    lattice ``shift``. Every bond appears in both directions. Only the reference cell and the images
    within one bond-search radius of it are searched, instead of a tiled supercell. ``pair_tol``
    (with ``elements``) applies per-element-pair tolerances.
    """
    empty = np.empty(0, dtype=int)
    reach_tol = _search_tol(tol, pair_tol)
    if not len(cart) or not np.isfinite(reach_tol):
        return empty, empty, np.empty((0, 3), dtype=int)
    reach = 2.0 * radii.max() + reach_tol
    index, shifts = boundary_images(frac, cell, reach)
    # Image coordinates exactly as the tiled supercell built them: atom + (shift @ lattice), with the
    # offsets taken from one table so equal shifts give bitwise-equal translations.
    k = int(np.abs(shifts).max()) if len(shifts) else 0
    offsets = lattice_shifts(cell, k)
    side = 2 * k + 1
    flat = ((shifts[:, 0] + k) * side + shifts[:, 1] + k) * side + shifts[:, 2] + k
    points = np.vstack([cart, cart[index] + offsets[flat]])
    owner = np.concatenate([np.arange(len(cart)), index])
    shift_of = np.vstack([np.zeros((len(cart), 3), dtype=int), shifts])
    if len(cart) * len(points) <= _DENSE_PAIRS:
        # Small cells: every candidate distance at once. The candidates only have to include every
        # bond; the bond test below recomputes each distance exactly as before.
        src, nbr = np.nonzero(_cdist(cart, points) <= reach)
    else:
        near = cKDTree(cart).sparse_distance_matrix(cKDTree(points), reach, output_type="ndarray")
        src, nbr = near["i"].astype(int), near["j"].astype(int)
    keep = nbr != src                                  # drop each atom's zero-distance self pair
    src, nbr = src[keep], nbr[keep]
    d = np.linalg.norm(points[nbr] - cart[src], axis=1)
    dst = owner[nbr]
    bonded = d <= radii[src] + radii[dst] + _allowance(elements, src, dst, tol, pair_tol)
    return src[bonded], dst[bonded], shift_of[nbr[bonded]]
