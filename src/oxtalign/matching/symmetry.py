"""Improper symmetry of a crystal, and what ``allow_inversion=False`` does with it.

With only proper rotations allowed, the other-handed sites of a crystal are still reachable through
its own improper symmetry s: an inverted overlay of B is a proper overlay of s(B) = B. This module
finds s (`improper_symmetry`: from the listed operators, or geometrically for a P1 cell) and
re-expresses an inverted overlay as the proper one it stands for (`as_proper`).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..align import kabsch, rmsd
from ..cell import symop_matrices
from ..cluster import base_centroids, stacked_atoms
from ..model import ComparisonResult, Structure
from .candidates import element_codes, interior_order, nearest_distances
from .constants import HAND_TOL, SYMMETRY_CHECKS, SYMMETRY_EAGER, SYMMETRY_NEIGHBOURS
from .isometry import anchor_atoms, isometry_maps


def is_symmetry(struct: Structure, W, w, tol=HAND_TOL) -> bool:
    """Does x -> W x + w map the crystal onto itself (lattice and every atom, within ``tol``)?"""
    cell = struct.cell
    lat = cell.lattice_vectors
    f = cell.cart_to_frac(lat @ W.T)
    if np.linalg.norm((f - np.round(f)) @ lat, axis=1).max() > tol:
        return False
    sites = struct.cache.get("atom sites")
    if sites is None:
        coords = stacked_atoms(struct)[0]
        fr = cell.cart_to_frac(coords)
        fr = np.clip(fr - np.floor(fr), 0.0, np.nextafter(1.0, 0.0))
        sites = struct.cache["atom sites"] = (
            coords, fr, cKDTree(fr, boxsize=1.0),
            element_codes([e for m in struct.molecules for e in m.elements]))
    coords, fr, tree, el = sites
    fm = cell.cart_to_frac(coords @ W.T + w)
    fm = np.clip(fm - np.floor(fm), 0.0, np.nextafter(1.0, 0.0))
    _, j = tree.query(fm)
    if not np.array_equal(el[j], el):
        return False
    d = fm - fr[j]
    d -= np.round(d)
    return bool(np.linalg.norm(d @ lat, axis=1).max() <= tol)


def find_improper(struct: Structure, species: str, max_checks: int = SYMMETRY_CHECKS, tol: float = HAND_TOL,
                   thorough: bool = True):
    """An improper isometry (W, w) of the crystal, x -> W x + w, or None.

    The listed symmetry operators are tried first. A cell given in P1 (a generated structure, a
    full-cell dump) usually hides its symmetry, so there the candidates come from the molecules:
    any improper symmetry maps the first molecule onto some molecule of its species, by the
    identity atom correspondence for a symmetry copy written in the same atom order, or else by
    one of the near-isometric atom maps. Each candidate is verified on the whole cell.
    """
    cell = struct.cell
    if len(cell.symops) > 1:
        ops = [(R, t) for R, t in symop_matrices(cell.symops) if np.linalg.det(R) < 0]
        if not ops:
            return None                                    # a Sohncke group: only proper operations
        Rf, tf = ops[0]
        W, w = cell.orth @ Rf @ cell.frac, cell.orth @ tf
        if is_symmetry(struct, W, w):
            return W, w
    order = interior_order(struct, species)
    rep = struct.molecules[order[0]]
    x = rep.coords
    if len(x) < 3:
        return None       # no orientation to pin down from one molecule; proper-only search instead
    checks = 0
    proper_fits, undecided = [], []
    unlike = None

    def strangers() -> set:
        # A symmetry carrying the first molecule onto another carries its surroundings along, so
        # the two see the same centroid distances: only such molecules are worth the atom-level
        # tests. In a cell without symmetry (every molecule moved on its own) that leaves next to
        # nothing and the search ends after the first molecule's self-maps. A symmetric cell is
        # usually settled by the first couple of molecules, before this is asked for.
        base = base_centroids(struct)
        near = nearest_distances(struct, base[order], base, SYMMETRY_NEIGHBOURS,
                                  [(j, 1) for j in order])
        alike = np.abs(near - near[0]).max(axis=1) <= 2.0 * tol + 1e-9
        return {j for j, same in zip(order, alike.tolist(), strict=True) if not same}

    for position, i in enumerate(order):
        if position >= SYMMETRY_EAGER:
            if unlike is None:
                unlike = strangers()
            if i in unlike:
                continue
        c = struct.molecules[i].coords
        if len(c) != len(x) or struct.molecules[i].elements != rep.elements:
            undecided.append(i)
            continue
        R, t = kabsch(-x, c)                               # improper map rep -> molecule i
        if rmsd((-x) @ R.T + t, c) <= HAND_TOL:
            checks += 1
            if is_symmetry(struct, -R, t):
                return -R, t
        R, t = kabsch(x, c)
        if rmsd(x @ R.T + t, c) <= HAND_TOL:
            proper_fits.append((R, t))
        else:
            undecided.append(i)
    if len(x) < 4 or not thorough:
        return None                # quick: the identity-order copies only, no atom-map enumeration
    lab = element_codes(rep.elements)
    anchors = anchor_atoms(x, lab)
    # rep onto itself by an improper map (an achiral conformer), then on to each proper copy
    for _, (Rm, tm, rm) in isometry_maps(x, lab, anchors, x, lab):
        if rm > HAND_TOL:
            continue
        # the map overlays -x[perm] onto x, i.e. x -> Rm (-x) + tm sends rep onto itself
        for R, t in proper_fits:
            if checks >= max_checks:
                return None
            checks += 1
            W, w = -(R @ Rm), R @ tm + t
            if is_symmetry(struct, W, w):
                return W, w
    if undecided and unlike is None:
        unlike = strangers()
    for i in undecided:
        if i in unlike:
            continue
        mol = struct.molecules[i]
        if mol.n_atoms != len(x) or sorted(mol.elements) != sorted(rep.elements):
            continue
        codes: dict[str, int] = {}
        la = np.fromiter((codes.setdefault(e, len(codes)) for e in mol.elements), dtype=np.intp,
                         count=mol.n_atoms)
        lb = np.fromiter((codes[e] for e in rep.elements), dtype=np.intp, count=len(x))
        # improper overlays of rep onto molecule i under some other atom order
        for _, (Rm, tm, rm) in isometry_maps(mol.coords, la, anchor_atoms(mol.coords, la), x, lb):
            if rm > HAND_TOL:
                continue
            if checks >= max_checks:
                return None
            checks += 1
            if is_symmetry(struct, -Rm, tm):
                return -Rm, tm
    return None


def improper_symmetry(struct: Structure, species: str, thorough: bool = True):
    """Memoized find_improper; None for a cluster (no lattice, so no exact symmetry to use)."""
    key = ("improper", species)
    if key in struct.cache:
        return struct.cache[key]
    if struct.cell is None:
        struct.cache[key] = None
        return None
    if not thorough:
        quick = ("improper, quick", species)
        if quick not in struct.cache:
            struct.cache[quick] = find_improper(struct, species, thorough=False)
        if struct.cache[quick] is not None:
            struct.cache[key] = struct.cache[quick]
        return struct.cache[quick]
    struct.cache[key] = find_improper(struct, species)
    return struct.cache[key]


def symmetry_listed(struct: Structure) -> bool:
    """Does the structure come with its symmetry operators (so that improper_symmetry is cheap)?
    A cluster counts: it has no symmetry to look for."""
    return struct.cell is None or len(struct.cell.symops) > 1


def nearest_molecule(struct: Structure, point, species: str | None):
    """(index, lattice shift) of the molecule image of ``struct`` whose centroid is nearest ``point``."""
    best = None
    for i, m in enumerate(struct.molecules):
        if species is not None and m.species_key != species:
            continue
        shift = np.zeros(3)
        if struct.cell is not None:
            shift = np.round(struct.cell.cart_to_frac(point - m.centroid)) @ struct.cell.lattice_vectors
        miss = float(np.linalg.norm(point - m.centroid - shift))
        if best is None or miss < best[0]:
            best = (miss, i, shift)
    return best[1], best[2]


def as_proper(res: ComparisonResult, A: Structure, sym_a, sym_b):
    """An inverted overlay as the equivalent proper one: (central molecule of A, R, t).

    With B's improper symmetry y = W x + w, the matched B atoms x are also the atoms y of B, and
    a ~ R(-x) + t = (-R W^T) y + (t + R W^T w). Otherwise A's symmetry carries the shell around the
    central molecule a onto the mirror shell around s(a): W a + w ~ (-W R) x + (W t + w), shifted by
    a lattice vector so that it is centred on a molecule of the stored cell, which becomes the
    central molecule.
    """
    R, t = res.transform[:3, :3], res.transform[:3, 3]
    if sym_b is not None:
        W, w = sym_b
        return res.central_a, -(R @ W.T), t + R @ W.T @ w
    W, w = sym_a
    key = A.molecules[res.central_a].species_key
    target = W @ A.molecules[res.central_a].centroid + w
    central, shift = nearest_molecule(A, target, key)
    return central, -(W @ R), W @ t + w - shift
