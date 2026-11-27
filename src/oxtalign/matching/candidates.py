"""Which molecules are tried as the central molecule of a structure.

* `primary_species`: the species whose molecules are central (the largest).
* `central_candidates`: one molecule per distinct conformer (optionally per hand), centre outward.
* `distinct_sites`: one molecule per distinct crystal environment, for structures whose molecules
  are not symmetry copies of one another.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy.spatial.distance import pdist

from ..align import _cdist, kabsch, rmsd
from ..cell import lattice_shifts, symop_matrices
from ..cluster import base_centroids, stacked_atoms
from ..model import Structure
from .constants import CONFORMER_DECIMALS, HAND_TOL, MAX_SITES, ORDER_DECIMALS, SITE_ATOMS, SITE_TOL
from .isometry import anchor_atoms, isometry_maps


def primary_species(struct: Structure) -> str:
    """Choose the largest molecular species with a deterministic tie break."""
    atom_counts: dict[str, int] = {}
    for molecule in struct.molecules:
        atom_counts.setdefault(molecule.species_key, molecule.n_atoms)
    return min(atom_counts, key=lambda key: (-atom_counts[key], key))


def element_count_distance(a, b) -> int:
    """Element-multiset L1 distance between two representative molecules."""
    ca, cb = Counter(a.elements), Counter(b.elements)
    return sum(abs(ca.get(e, 0) - cb.get(e, 0)) for e in set(ca) | set(cb))


def interior_order(struct: Structure, species: str) -> list[int]:
    """Indices of the given species' molecules, ordered from the structure's centre outward."""
    prim = [i for i, m in enumerate(struct.molecules) if m.species_key == species]
    centroids = base_centroids(struct)
    away = centroids[prim] - centroids.mean(axis=0)
    # The norm of each row, as np.linalg.norm takes it for one vector: sqrt of its dot product.
    # Equivalent sites part by ~1e-15: round so they tie and the index picks the same one on every
    # platform (which of two symmetry copies is central decides which of two equivalent shells is
    # built, and for a partial match their last-digit differences are amplified).
    return [i for _, i in sorted((round(math.sqrt(row.dot(row)), ORDER_DECIMALS), i)
                                 for row, i in zip(away, prim, strict=True))]


def _same_hand(rep, c, elements) -> tuple[bool, bool]:
    """Is ``c`` a proper-rotation copy of ``rep``, and is ``rep`` superposable on its mirror image?

    Called only for two molecules with the same interatomic-distance multiset, i.e. congruent up to
    a mirror. Symmetry copies almost always list their atoms in the same order, so the identity
    correspondence is tried first (one Kabsch fit); otherwise the near-isometric atom maps decide.
    Returns (same hand, achiral); an undecidable pair reports (False, False) and is kept as its own
    candidate, which costs time but can never drop a needed hand.
    """
    if len(c) < 4:
        return True, True                                  # three points are always coplanar
    R, t = kabsch(c, rep)
    if rmsd(c @ R.T + t, rep) <= HAND_TOL:
        return True, False
    lab = element_codes(elements)
    maps = isometry_maps(rep, lab, anchor_atoms(rep, lab), c, lab)
    proper = any(p[2] <= HAND_TOL for p, _ in maps)
    improper = any(m[2] <= HAND_TOL for _, m in maps)
    return proper, proper and improper


def unique_conformers(mols, indices, hands: bool = False, limit: int | None = None) -> list[int]:
    """Among molecule indices (same species), keep one representative per distinct conformer.

    The conformer signature is the sorted rounded interatomic-distance multiset. SciPy's
    condensed distance vector visits each unordered atom pair once.

    That signature is mirror invariant, so a racemic crystal's two hands collapse onto whichever
    comes first. With ``hands`` a conformer keeps one representative per hand instead (see
    _same_hand), which is what a proper-rotation-only comparison needs from the structure whose
    central molecule is being placed. ``limit`` caps the number of conformers, not of hands.
    """
    seen: dict[bytes, list | None] = {}
    keep = []
    for i in indices:
        if limit is not None and len(seen) >= limit and not hands:
            break
        c = mols[i].coords
        distances = pdist(c)
        distances.sort()
        sig = np.round(distances, CONFORMER_DECIMALS, out=distances).tobytes()
        if sig not in seen:
            if limit is not None and len(seen) >= limit:
                continue
            seen[sig] = [i]
            keep.append(i)
            continue
        reps = seen[sig]
        if not hands or reps is None:                      # None: an achiral conformer
            continue
        for j in reps:
            same, achiral = _same_hand(mols[j].coords, c, mols[i].elements)
            if achiral:
                seen[sig] = None
            if same:
                break
        else:
            reps.append(i)
            keep.append(i)
    return keep


def central_candidates(struct: Structure, species: str, max_central: int, hands: bool = False) -> list[int]:
    """Central-molecule candidates of one species, memoized on the structure.

    A pure function of the structure, so a batch run that compares one structure against hundreds
    of others pays for the conformer signatures once rather than once per pair. Read-only for
    callers; the cache is dropped on pickling like every other derived table.
    """
    key = ("centrals", species, int(max_central), hands)
    got = struct.cache.get(key)
    if got is None:
        got = struct.cache[key] = unique_conformers(
            struct.molecules, interior_order(struct, species), hands, max_central)
    return got


def distinct_sites(struct: Structure, species: str) -> list[int]:
    """One molecule of the species per distinct environment, centre outward; memoized.

    The conformer signature behind central_candidates tells molecules apart by their own geometry. That is
    the whole story when the molecules are symmetry copies, but in a structure without that
    symmetry -- every molecule of a generated, relaxed or simulated cell moved on its own -- equal
    molecules sit in different surroundings, and which of them is overlaid on A's central molecule
    changes the match. A site's signature here is the sorted distances from its centroid to the
    nearest atoms of other molecules: equal for symmetry-equivalent sites (mirror-related ones
    included), different as soon as the neighbours have moved. (Centroid-to-centroid distances
    would not do: two molecules per cell always form a centrosymmetric centroid pattern.) Empty
    for a cluster, where no molecule but the interior one has a whole shell.
    """
    key = ("sites", species)
    got = struct.cache.get(key)
    if got is not None:
        return got
    order = [] if struct.cell is None else interior_order(struct, species)
    if 1 < len(order) <= len(struct.cell.symops):
        # Several independent special-position molecules can fit in a cell with as many
        # symmetry operators. Check that the centroids belong to the same symmetry orbit.
        cell = struct.cell
        centres = cell.cart_to_frac(base_centroids(struct)[order])
        orbit = np.array([R @ centres[0] + t for R, t in symop_matrices(cell.symops)])
        delta = centres[:, None, :] - orbit
        delta -= np.rint(delta)
        if (np.linalg.norm(cell.frac_to_cart(delta), axis=2).min(axis=1) <= 1e-6).all():
            order = order[:1]
    if len(order) < 2:
        struct.cache[key] = order
        return order
    coords, starts, counts = stacked_atoms(struct)
    d = nearest_distances(struct, base_centroids(struct)[order], coords, SITE_ATOMS,
                           [(int(starts[i]), int(counts[i])) for i in order])
    keep, reps = [], []
    for row, i in zip(d, order, strict=True):
        if any(np.abs(row - r).max() < SITE_TOL for r in reps):
            continue
        reps.append(row)
        keep.append(i)
        if len(keep) >= MAX_SITES:
            break
    struct.cache[key] = keep
    return keep


def nearest_distances(struct: Structure, own, points, m: int, skip) -> np.ndarray:
    """Sorted distances from each of ``own`` (S, 3) to its m nearest lattice images of ``points``.

    ``skip[row]`` is the (start, count) slice of ``points`` left out for that row in the home cell
    (the site's own atoms, or its own centroid). An image point within ``reach`` of a site has a
    lattice shift no longer than reach + span (span: the farthest any point of the cell is from any
    site), so the cells taken hold every such point: once each site has m of them inside ``reach``
    those are its m nearest, whichever cell the site happens to be written in.
    """
    m = min(m, len(points))
    span = float(_cdist(own, points).max())
    # the cell's perpendicular widths: one over the lengths of the reciprocal vectors
    widths = 1.0 / np.sqrt(np.einsum("ij,ij->i", struct.cell.frac, struct.cell.frac))
    reach = 6.0
    while True:
        k = int(np.ceil((reach + span) / widths.min()))
        grid = lattice_shifts(struct.cell, k)
        limit = reach + span + 1e-9
        grid = grid[np.einsum("ij,ij->i", grid, grid) <= limit * limit]
        home = int(np.flatnonzero(np.abs(grid).max(axis=1) == 0.0)[0])
        d = _cdist(own, (points[None, :, :] + grid[:, None, :]).reshape(-1, 3))
        for row, (start, count) in enumerate(skip):
            lo = home * len(points) + start
            d[row, lo:lo + count] = np.inf
        d = np.partition(d, m - 1, axis=1)[:, :m] if d.shape[1] > m else d
        d.sort(axis=1)
        far = float(d[:, m - 1].max()) if d.shape[1] >= m else np.inf
        if far <= reach:
            return d
        reach = reach * 1.5 if not np.isfinite(far) else far * (1.0 + 1e-9) + 1e-9


def element_codes(elements) -> np.ndarray:
    codes: dict[str, int] = {}
    return np.fromiter((codes.setdefault(e, len(codes)) for e in elements), dtype=np.intp,
                       count=len(elements))
