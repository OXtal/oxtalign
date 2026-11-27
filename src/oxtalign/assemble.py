"""Assemble a parsed RawStructure into whole molecules (a Structure).

Periodic inputs: expand the unit cell, perceive bonds under periodic boundary conditions (each bond
carries the lattice shift between its atoms), and unwrap every connected component along a spanning
tree of its bonds into a whole molecule, placed in the image whose centroid lies in the reference
cell. A component whose bonds close a loop through a lattice translation is an infinite network.

Cluster inputs (no cell): use explicit bonds (or perceive them) and split into components directly.

Two ways to delimit molecules when the coordinates alone mislead (deformed or predicted crystals whose
molecules come within bonding distance of each other):

* an explicit bond list (``bonds="explicit"``): a CIF's ``_geom_bond`` loop, an mmCIF's
  ``_chem_comp_bond``, or the index pairs given to ``from_arrays``;
* a reference (``like=``): if the ordinary perception does not reproduce the reference's molecular
  composition, bonds are re-perceived with per-element-pair cutoffs taken from the reference's own
  bonds, from a short fixed ladder, and the first assembly whose composition matches is kept.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import reduce

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, depth_first_order
from scipy.spatial import cKDTree

from .cell import boundary_images, expand_unit_cell, lattice_shifts, symop_matrices
from .connectivity import BOND_TOL, PairTolerance, perceive_bonds, perceive_periodic_bonds
from .elements import bonding_radius, covalent_radius, is_hydrogen
from .model import Molecule, RawStructure, Structure

_START_K = 2
_MAX_K = 5
# Reference-guided ladder of (slack, extra) rungs, tried in order. For each element pair bonded somewhere
# in the reference, with x its longest bond's excess d - r_i - r_j there, the rung's tolerance is
# min(x + slack, max(BOND_TOL, x) + extra); pairs never bonded in the reference never bond. First the
# ordinary tolerance on the reference's pairs only, then tighter rungs that split molecules pushed into
# contact, then looser ones that re-join bonds stretched past the ordinary cutoff.
GUIDE_LADDER: tuple[tuple[float, float], ...] = (
    (math.inf, 0.0), (0.2, 0.0), (0.1, 0.0), (0.05, 0.0), (0.0, 0.0), (math.inf, 0.2), (math.inf, 0.4))
_SITE_TOL_A = 0.1          # an explicit bond's site must coincide with an atom of the cell this closely
BOND_MODES = ("auto", "explicit", "perceive")


def assemble(raw: RawStructure, *, include_hydrogens: bool = False, drop_minor_occupancy: bool = True,
             bonds: str = "auto", like: Structure | None = None) -> Structure:
    """Whole molecules from a parsed structure.

    ``bonds``: ``"auto"`` uses the explicit bond list when ``raw`` carries one (an mmCIF's
    ``_chem_comp_bond``, a CIF read with ``bonds=True``, ``from_arrays(bonds=...)``) and perceives
    bonds otherwise; ``"explicit"`` requires the list; ``"perceive"`` ignores it.

    ``like``: a reference Structure. When perception (not an explicit list) yields a molecular
    composition different from the reference's -- or an infinite network -- bonds are re-perceived
    with per-element-pair cutoffs from the reference (`GUIDE_LADDER`), keeping the first assembly whose
    composition matches. ``Structure.assembly`` records what was used. Nothing changes when the
    ordinary assembly already matches, so an ordinary structure costs one composition check.
    """
    if bonds not in BOND_MODES:
        raise ValueError(f"bonds must be one of {BOND_MODES}, got {bonds!r}")
    keep = np.ones(len(raw), dtype=bool)
    if not include_hydrogens:
        keep &= np.array([not is_hydrogen(e) for e in raw.elements])
    if drop_minor_occupancy:
        keep &= raw.occupancies >= 0.5
        keep &= np.array(["?" not in lab for lab in raw.labels])
    idx = np.where(keep)[0]
    elements = [raw.elements[i] for i in idx]
    labels = [raw.labels[i] for i in idx]
    coords = raw.coords[idx]
    if not len(idx):
        raise ValueError(
            "no atoms remain after hydrogen/minor-occupancy filtering; "
            "choose an explicit disorder configuration or disable the relevant filter"
        )
    explicit = raw.explicit_bonds is not None and bonds != "perceive"
    if bonds == "explicit" and raw.explicit_bonds is None:
        raise ValueError(f"{raw.source}: no explicit bond list to assemble from")
    frac = None if raw.cell is None else raw.cell.cart_to_frac(coords)

    def build(pair_tol=None) -> tuple[list[Molecule], str]:
        if raw.cell is None:
            return _assemble_cluster(elements, labels, coords, raw, idx, explicit, pair_tol)
        if explicit:
            sites, site_elements = _kept_bond_sites(raw, idx)
            return _assemble_periodic(elements, labels, frac, raw.cell, sites=sites,
                                      site_elements=site_elements), "explicit"
        if pair_tol is not None:
            return _assemble_periodic(elements, labels, frac, raw.cell, pair_tol=pair_tol), "guided"
        try:
            return _assemble_periodic(elements, labels, frac, raw.cell), "perceived"
        except ValueError:
            # Bond graph percolated: usually a group 1/2 cation. Retrying with ionic.
            return _assemble_periodic(elements, labels, frac, raw.cell, ionic=True), "perceived, ionic metals"

    def finish(mols, how) -> Structure:
        for m in mols:
            m.species_key = m.formula()   # formula is robust to flexible-molecule bond-perception noise
        return Structure(mols, raw.cell, raw.source, assembly=how)

    if like is None or explicit:
        return finish(*build())
    target = composition(like.molecules)
    try:
        first = finish(*build())
    except ValueError as exc:
        first, error = None, exc
    if first is not None and composition(first.molecules) == target:
        return first
    for slack, extra in GUIDE_LADDER:
        try:
            mols, _ = build(reference_pair_tolerances(like, slack, extra))
        except ValueError:
            continue
        if composition(mols) == target:
            rung = (f"covalent radii + {BOND_TOL + extra:.2f} A for element pairs bonded in it"
                    if math.isinf(slack) else f"its longest bond per element pair + {slack:.2f} A")
            return finish(mols, f"guided by {like.source}: {rung}")
    if first is None:
        raise ValueError(f"{error}; no reference-guided re-assembly reproduced the composition of "
                         f"{like.source}") from error
    first.assembly += "; reference composition not reproduced"
    return first


def composition(molecules) -> Counter:
    """Heavy-atom molecular formulas in their smallest integer ratio (Z-independent, hydrogen-blind)."""
    counts = Counter("".join(f"{e}{n}" for e, n in sorted(Counter(
        e for e in m.elements if not is_hydrogen(e)).items())) for m in molecules)
    counts.pop("", None)
    if not counts:
        return counts
    g = reduce(math.gcd, counts.values())
    return Counter({k: v // g for k, v in counts.items()})


def reference_pair_tolerances(reference: Structure, slack: float = math.inf,
                              extra: float = 0.0) -> PairTolerance:
    """Per-element-pair tolerances from a reference's bonds (one `GUIDE_LADDER` rung).

    For each element pair bonded somewhere in the reference, with x the excess d - r_i - r_j of its
    longest such bond: min(x + slack, max(BOND_TOL, x) + extra). Pairs that never bond in the
    reference are absent, i.e. never bonded."""
    longest: dict[tuple[str, str], float] = {}
    for m in reference.molecules:
        if not m.bonds:
            continue
        b = np.asarray(m.bonds)
        radii = np.array([covalent_radius(e) for e in m.elements])
        length = np.linalg.norm(m.coords[b[:, 0]] - m.coords[b[:, 1]], axis=1)
        excess = length - radii[b[:, 0]] - radii[b[:, 1]]
        for (i, j), x in zip(b.tolist(), excess.tolist(), strict=True):
            key = tuple(sorted((m.elements[i], m.elements[j])))
            longest[key] = max(longest.get(key, -np.inf), x)
    return {k: min(x + slack, max(BOND_TOL, x) + extra) for k, x in longest.items()}


def _components(n: int, bonds) -> np.ndarray:
    bonds = np.asarray(bonds, dtype=int)
    if len(bonds) == 0:
        return np.arange(n)
    adj = coo_matrix((np.ones(len(bonds)), (bonds[:, 0], bonds[:, 1])), shape=(n, n))
    _, labels = connected_components(adj, directed=False)
    return labels


def _build_molecule(node_idx: list[int], coords, elements, labels, bonds_among) -> Molecule:
    """Build a Molecule from a set of atom indices and the bonds among them."""
    node_idx = sorted(node_idx)
    local = {g: i for i, g in enumerate(node_idx)}
    els = tuple(elements[g] for g in node_idx)
    labs = tuple(labels[g] for g in node_idx)
    crd = np.array([coords[g] for g in node_idx])
    mbonds = tuple(sorted({(min(local[a], local[b]), max(local[a], local[b]))
                           for a, b in bonds_among}))
    return Molecule(els, crd, labs, mbonds)


def _assemble_cluster(elements, labels, coords, raw, idx, explicit, pair_tol=None
                      ) -> tuple[list[Molecule], str]:
    if explicit:
        old_to_new = {int(g): i for i, g in enumerate(idx)}
        bonds = [(old_to_new[a], old_to_new[b]) for a, b in raw.explicit_bonds
                 if a in old_to_new and b in old_to_new]
        how = "explicit"
    else:
        bonds = perceive_bonds(coords, elements, pair_tol=pair_tol)
        how = "perceived" if pair_tol is None else "guided"
    comp = _components(len(elements), bonds)
    by_comp = defaultdict(list)
    for i, c in enumerate(comp):
        by_comp[c].append(i)
    bonds_by_comp = defaultdict(list)
    for a, b in bonds:
        bonds_by_comp[comp[a]].append((a, b))
    return [_build_molecule(nodes, coords, elements, labels, bonds_by_comp[c])
            for c, nodes in sorted(by_comp.items())], how


def _kept_bond_sites(raw: RawStructure, idx: np.ndarray) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Explicit bond sites (K, 2, 3) whose two atoms both survived filtering, and their elements."""
    kept = set(idx.tolist())
    rows = [k for k, (a, b) in enumerate(raw.explicit_bonds) if a in kept and b in kept]
    sites = raw.bond_sites[rows] if raw.bond_sites is not None else np.empty((0, 2, 3))
    if raw.bond_sites is None and rows:
        raise ValueError(f"{raw.source}: periodic explicit bonds need bond_sites (fractional positions)")
    elements = [tuple(raw.elements[a] for a in raw.explicit_bonds[k]) for k in rows]
    return sites, elements


def _assemble_periodic(elements, labels, frac, cell, ionic=False, *, pair_tol: PairTolerance | None = None,
                       sites: np.ndarray | None = None, site_elements=None) -> list[Molecule]:
    """Return the whole molecules whose centroid lies in the reference cell (exactly Z of them).

    A molecule broken across a cell boundary has atoms in the reference cell that belong to
    *different* whole-molecule images; assigning each complete molecule to the cell containing its
    centroid counts every molecule exactly once.

    Bonds are perceived once under periodic boundary conditions (the cell plus the images within one
    bond-search radius of it), and each connected component is unwrapped along a spanning tree of its
    bonds, so every atom gets the lattice image that keeps the molecule whole. A component whose
    bonds close a loop with a net lattice translation is an infinite (polymeric) network.

    The result reproduces the earlier tiled-supercell construction exactly: molecules in the order of
    their first atom in the (2k+1)^3 supercell enumeration, atoms in cell order, coordinates as
    ``atom + shift @ lattice`` from the same offset table.

    ``sites`` (explicit bonds as fractional positions of their two sites) replaces perception: every
    bond is mapped through each symmetry operator onto the atoms of the cell. ``pair_tol`` perceives
    with per-element-pair tolerances. Either way the molecules' bonds are the graph's own edges.
    """
    el_cell, lab_cell, frac_cell, cart_cell = expand_unit_cell(elements, labels, frac, cell)
    if sites is not None:
        src, dst, shift = _explicit_edges(sites, site_elements, cell, frac_cell, el_cell)
    else:
        radius = bonding_radius if ionic else covalent_radius
        radius_of = {e: radius(e) for e in set(el_cell)}
        radii_cell = np.fromiter(map(radius_of.__getitem__, el_cell), dtype=float, count=len(el_cell))
        src, dst, shift = perceive_periodic_bonds(cart_cell, frac_cell, radii_cell, cell,
                                                  elements=el_cell, pair_tol=pair_tol)
        src, dst, shift = _both_ways(src, dst, shift)
    # The plain path re-perceives each molecule's bonds, as the tiled construction did (same bond order).
    edges = None if (sites is None and pair_tol is None) else (src, dst)
    return _periodic_molecules(cart_cell, el_cell, lab_cell, cell, src, dst, shift, edges)


def _both_ways(src, dst, shift):
    """Directed periodic edges with every bond present in both directions.

    Perception tests each direction of a bond on its own, i -> image of j and j -> image of i, and
    the two distances can differ in the last bit. A bond sitting exactly on its cutoff -- which is
    where a reference-guided cutoff puts the reference's own longest bond when the structure being
    assembled has the same coordinates -- can then pass one way only, and the spanning-tree unwrap
    is left with an atom it cannot reach. A bond found in either direction is a bond.
    """
    if not len(src):
        return src, dst, shift
    n = int(max(src.max(), dst.max())) + 1
    shift = np.asarray(shift, dtype=np.int64)
    reach = int(np.abs(shift).max())
    span = 2 * reach + 1

    def keys(a, b, s):
        s = s + reach
        return ((a.astype(np.int64) * n + b) * span + s[:, 0]) * span * span + s[:, 1] * span + s[:, 2]

    forward = np.sort(keys(src, dst, shift))
    backward = keys(dst, src, -shift)
    at = np.minimum(np.searchsorted(forward, backward), len(forward) - 1)
    lone = np.flatnonzero(forward[at] != backward)              # == ~np.isin(backward, forward)
    if not len(lone):
        return src, dst, shift
    return (np.concatenate([src, dst[lone]]), np.concatenate([dst, src[lone]]),
            np.concatenate([shift, -shift[lone]]))


def _explicit_edges(sites, site_elements, cell, frac_cell, el_cell):
    """Map explicit bonds onto the expanded cell: each operator's image of each bond, located by position.

    Returns directed edges (src, dst, shift) in both directions, as `perceive_periodic_bonds` does.
    """
    empty = np.empty(0, dtype=int)
    if not len(sites):
        return empty, empty, np.empty((0, 3), dtype=int)
    ops = symop_matrices(cell.symops)
    ends = np.concatenate([sites @ R.T + t for R, t in ops])               # (ops * K, 2, 3)
    expected = [e for _ in ops for pair in site_elements for e in pair]
    points = ends.reshape(-1, 3)
    floor = np.floor(points)
    index, shifts = boundary_images(frac_cell, cell, _SITE_TOL_A)
    owner = np.concatenate([np.arange(len(frac_cell)), index])
    owner_shift = np.vstack([np.zeros((len(frac_cell), 3), dtype=int), shifts])
    cloud = np.vstack([frac_cell, frac_cell[index] + shifts]) @ cell.orth.T
    # A few nearest candidates per site, the closest of the bond's element wins: disordered sites can
    # stack atoms of different elements on one position (e.g. a C/N-disordered bridging cyanide).
    k = min(4, len(cloud))
    dist, cand = cKDTree(cloud).query((points - floor) @ cell.orth.T, k=k)
    dist, cand = dist.reshape(len(points), k), cand.reshape(len(points), k)
    codes = {e: c for c, e in enumerate(sorted(set(el_cell) | set(expected)))}
    cell_code = np.array([codes[e] for e in el_cell])
    fits = (cell_code[owner[cand]] == np.array([codes[e] for e in expected])[:, None]) & (dist <= _SITE_TOL_A)
    nearest = cand[np.arange(len(points)), np.argmax(fits, axis=1)]
    atom = owner[nearest]
    wrong = ~fits.any(axis=1)
    if wrong.any():
        k = int(np.flatnonzero(wrong)[0])
        raise ValueError(f"explicit bond site at fractional {np.round(points[k], 4).tolist()} "
                         f"({expected[k]}) does not coincide with an atom of the cell")
    image = (floor.astype(int) + owner_shift[nearest]).reshape(-1, 2, 3)
    atom = atom.reshape(-1, 2)
    shift = image[:, 1] - image[:, 0]
    src = np.concatenate([atom[:, 0], atom[:, 1]])
    dst = np.concatenate([atom[:, 1], atom[:, 0]])
    shift = np.concatenate([shift, -shift])
    edges = np.unique(np.column_stack([src, dst, shift]), axis=0)
    edges = edges[(edges[:, 0] != edges[:, 1]) | np.any(edges[:, 2:] != 0, axis=1)]
    return edges[:, 0], edges[:, 1], edges[:, 2:]


def _periodic_molecules(cart_cell, el_cell, lab_cell, cell, src, dst, shift, edges=None) -> list[Molecule]:
    """Whole molecules from a periodic bond graph over one cell's atoms (see `_assemble_periodic`).

    ``edges`` (src, dst) supplies each molecule's bonds from the graph; None re-perceives them.
    """
    n = len(cart_cell)
    comp, image = _unwrap(n, src, dst, shift)
    periodic = np.any(image[dst] - image[src] != shift, axis=1)
    if periodic.any():
        raise ValueError(f"bonded network is infinite ({int(periodic.sum())} bonds close a loop through "
                         f"a lattice translation): a polymer, or molecules merged by short contacts")
    ncomp = int(comp.max()) + 1 if n else 0
    lattice = cell.lattice_vectors
    pos = cart_cell + image @ lattice
    counts = np.bincount(comp, minlength=ncomp)
    centroids = np.stack([np.bincount(comp, weights=pos[:, a], minlength=ncomp) for a in range(3)],
                         axis=1) / counts[:, None]
    home = np.floor(cell.cart_to_frac(centroids) + 1e-6).astype(int)
    placed = image - home[comp]                            # every molecule's centroid in the cell
    reach = int(np.abs(placed).max()) if n else 0
    if reach >= _MAX_K:
        raise ValueError(f"could not assemble complete molecules within {_MAX_K} cells "
                         f"(molecule larger than supercell?)")
    k = max(_START_K, reach + 1)                           # the supercell the tiled search settled on
    side = 2 * k + 1
    flat = ((placed[:, 0] + k) * side + placed[:, 1] + k) * side + placed[:, 2] + k
    offsets = lattice_shifts(cell, k)
    # Molecules ordered by their lowest supercell node (shift index major, cell index minor), the
    # labelling order of connected components over the tiled supercell.
    first = np.full(ncomp, np.iinfo(np.int64).max)
    np.minimum.at(first, comp, flat * n + np.arange(n))
    members = _group_indices(comp, ncomp)
    if edges is not None:
        local = np.empty(n, dtype=int)
        for atoms in members:
            local[atoms] = np.arange(len(atoms))
        a, b = edges
        a, b = np.minimum(local[a], local[b]), np.maximum(local[a], local[b])
        bonds_of = defaultdict(set)
        for c, i, j in zip(comp[edges[0]].tolist(), a.tolist(), b.tolist(), strict=True):
            bonds_of[c].add((i, j))
    molecules = []
    for c in np.argsort(first, kind="stable").tolist():
        atoms = members[c]
        els = tuple(el_cell[b] for b in atoms)
        labs = tuple(lab_cell[b] for b in atoms)
        crd = cart_cell[atoms] + offsets[flat[atoms]]
        if edges is None:
            bonds = tuple(map(tuple, perceive_bonds(crd, list(els)).tolist()))
        else:
            bonds = tuple(sorted(bonds_of[c]))
        molecules.append(Molecule(els, crd, labs, bonds))
    return molecules


def _unwrap(n: int, src, dst, shift) -> tuple[np.ndarray, np.ndarray]:
    """Connected components of a periodic bond graph and a lattice image per atom.

    Returns (component label per atom, in order of each component's lowest atom index; integer
    image (n, 3) placing each atom relative to its component's lowest atom along a spanning tree).
    The images are consistent with every bond unless the component is infinite.

    One depth-first search from a virtual node n wired to every atom in index order: it enters each
    component at its lowest atom (that atom's predecessor is n) and exhausts the component before
    returning to n, so the roots and the components fall out of the same tree. For a finite
    component every spanning tree gives the same images; an infinite one is reported through
    `_unwrap_bfs`, which names the bonds of its own tree.
    """
    if not len(src):
        return np.arange(n), np.zeros((n, 3), dtype=int)
    key = src.astype(np.int64) * (n + 1) + dst
    order = np.argsort(key, kind="stable")
    cols = dst[order]
    indptr = np.searchsorted(src[order], np.arange(n + 1))
    tree = csr_matrix((np.ones(len(src) + n), np.concatenate([cols, np.arange(n)]),
                       np.append(indptr, len(src) + n)), shape=(n + 1, n + 1))
    _, pred = depth_first_order(tree, n, directed=True, return_predecessors=True)
    is_root = pred[:n] == n
    pred[n] = n
    child = np.flatnonzero(~is_root)
    edge = order[np.searchsorted(key[order], pred[child].astype(np.int64) * (n + 1) + child)]
    acc = np.zeros((n + 1, 3), dtype=int)
    acc[child] = shift[edge]
    ptr = pred.copy()
    ptr[np.flatnonzero(is_root)] = np.flatnonzero(is_root)      # roots point at themselves
    ptr[n] = n
    up = pred.copy()
    while np.any(up != n):
        acc = acc + acc[up]
        up = up[up]
    while True:                                                  # each atom's root
        nxt = ptr[ptr]
        if np.array_equal(nxt, ptr):
            break
        ptr = nxt
    rank = np.cumsum(is_root) - 1
    comp = rank[ptr[:n]]
    if np.any(acc[dst] - acc[src] != shift):
        return _unwrap_bfs(n, src, dst, shift)
    return comp, acc[:n]


def _unwrap_bfs(n: int, src, dst, shift) -> tuple[np.ndarray, np.ndarray]:
    """_unwrap along a breadth-first tree from each component's lowest atom (the original
    construction, kept for infinite networks, whose reported bond count depends on the tree)."""
    ones = np.ones(len(src))
    _, comp = connected_components(coo_matrix((ones, (src, dst)), shape=(n, n)), directed=False)
    roots = np.unique(comp, return_index=True)[1]
    # One breadth-first search from a virtual node n wired to every component's root.
    rows = np.concatenate([src, np.full(len(roots), n)])
    cols = np.concatenate([dst, roots])
    tree = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n + 1, n + 1))
    _, pred = breadth_first_order(tree, n, directed=True, return_predecessors=True)
    pred[n] = n
    # Lattice step from each atom's tree parent (zero for roots), then pointer jumping to the root.
    key = src.astype(np.int64) * (n + 1) + dst
    order = np.argsort(key, kind="stable")
    child = np.setdiff1d(np.arange(n), roots, assume_unique=True)
    edge = order[np.searchsorted(key[order], pred[child].astype(np.int64) * (n + 1) + child)]
    acc = np.zeros((n + 1, 3), dtype=int)
    acc[child] = shift[edge]
    ptr = pred
    while np.any(ptr != n):
        acc = acc + acc[ptr]
        ptr = ptr[ptr]
    return comp, acc[:n]


def _group_indices(labels: np.ndarray, ncomp: int) -> list[np.ndarray]:
    """For each component label, the array of atom indices belonging to it (single argsort pass)."""
    order = np.argsort(labels, kind="stable")
    bounds = np.searchsorted(labels[order], np.arange(ncomp + 1))
    return [order[bounds[c]:bounds[c + 1]] for c in range(ncomp)]
