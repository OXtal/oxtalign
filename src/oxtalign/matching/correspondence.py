"""Atom correspondence between two molecules at a fixed pose.

Atoms are paired within *classes*: the topological colours when the two bond graphs agree
(topology.py), otherwise the 1-hop signatures (element, bonded elements) with an element-only
fallback. A `CorrespondencePlan` holds the index bookkeeping of one pair of class tables, built once
and reused at every pose; `atom_correspondence` solves the pairing at one pose, and
`atom_correspondence_stack` at many poses at once with the same arithmetic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import permutations, product

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..align import _cdist_sq, _row_sums, rmsd
from .constants import MAX_START_PERMS


def _signatures(mol) -> list[tuple]:
    """Per-atom signature (element, sorted bonded-element tuple).

    Discriminates atom roles (e.g. a quaternary C from a methyl C) for a precise correspondence,
    while being local enough that flexible-molecule bond noise perturbs only a few atoms.
    """
    nbr: list[list[str]] = [[] for _ in range(mol.n_atoms)]
    for a, b in mol.bonds:
        nbr[a].append(mol.elements[b])
        nbr[b].append(mol.elements[a])
    return [(mol.elements[i], tuple(sorted(nbr[i]))) for i in range(mol.n_atoms)]


def signature_classes(mol) -> dict[tuple, np.ndarray]:
    """{signature: atom-index array} of one molecule."""
    g: dict[tuple, list[int]] = {}
    for i, s in enumerate(_signatures(mol)):
        g.setdefault(s, []).append(i)
    return {s: np.array(idx) for s, idx in g.items()}


@dataclass(frozen=True, slots=True)
class CorrespondencePlan:
    """Index bookkeeping for the atom correspondence between one A molecule and one B molecule.

    Built once per (A molecule, B molecule) pair and reused across every ICP iteration, seed and
    central pair that overlays those two molecules -- thousands of times per comparison.
    """

    n_atoms: int
    single_a: np.ndarray    # A atoms whose signature class has exactly one member in both molecules
    single_b: np.ndarray    # ... and the B atom each one maps to
    exact: tuple            # (ai, bi) index arrays of equal-count signature classes with > 1 atom
    fallback: tuple         # (ai, bi) element-only classes for atoms whose signature counts differ
    complete: bool          # every A atom is covered by single/exact classes (perm never holds -1)
    # Layouts atom_correspondence works on: the single-member classes scattered into a template
    # permutation, and the atoms of every multi-atom class laid out back to back, so that one
    # coordinate gather per molecule serves all classes.
    template: np.ndarray    # perm prefilled with the single-member classes, -1 elsewhere
    order_a: np.ndarray     # concatenation of every class' A indices (exact classes first)
    order_b: np.ndarray     # ... and of their B indices
    classes: tuple          # (ai, bi, sa, ea, sb, eb) slices into the gathered coordinates
    # Bond-graph bookkeeping. ``topo`` is set when the two molecules are WL-equivalent: the classes
    # above are then their topological colour classes, and a correspondence is checked against
    # (and if need be corrected to) a graph isomorphism. None: the classes are 1-hop signatures.
    topo: tuple | None = None    # (A topology, B topology)
    # For the nearest-atom shortcut (see atom_correspondence): over the gathered multi-atom classes,
    # 0 where the A atom (row) and B atom (column) share a class and +inf elsewhere. None when a
    # class is rectangular (unequal atom counts), where nearest atoms cannot be a bijection.
    block: np.ndarray | None = None
    slots: np.ndarray | None = None    # arange(len(order_a)), for the bijection test
    slot_class: np.ndarray | None = None    # index into ``classes`` of each of those slots


def build_plan(a_groups, b_groups, n_atoms, topo=None) -> CorrespondencePlan:
    """The plan for two class tables {class: atom indices}.

    Classes of equal size on both sides are paired as they are. The atoms of every other class fall
    back to element-only classes, which may be rectangular; an element with no B atoms left leaves
    its A atoms unmatched (``complete`` is then False).
    """
    single_a, single_b, exact = [], [], []
    left_a: dict[str, list[int]] = {}
    for s, ai in a_groups.items():
        bi = b_groups.get(s)
        if bi is not None and len(bi) == len(ai):
            if len(ai) == 1:
                single_a.append(ai[0])
                single_b.append(bi[0])
            else:
                exact.append((ai, bi))
        else:
            left_a.setdefault(s[0], []).extend(ai.tolist())
    fallback = []
    if left_a:                                            # element-only fallback for the remainder
        left_b: dict[str, list[int]] = {}
        for s, bi in b_groups.items():
            ai = a_groups.get(s)
            if ai is None or len(ai) != len(bi):
                left_b.setdefault(s[0], []).extend(bi.tolist())
        for el, ai in left_a.items():
            ai_a, bi_a = np.array(ai), np.array(left_b.get(el, []))
            if len(bi_a) == 0:                            # no B atoms of this element: leave unmatched
                continue
            fallback.append((ai_a, bi_a))
    sa_arr, sb_arr = np.array(single_a, dtype=int), np.array(single_b, dtype=int)
    template = np.full(n_atoms, -1, dtype=int)
    template[sa_arr] = sb_arr
    classes, order_a, order_b, pa, pb = [], [], [], 0, 0
    for ai, bi in (*exact, *fallback):
        classes.append((ai, bi, pa, pa + len(ai), pb, pb + len(bi)))
        order_a.append(ai)
        order_b.append(bi)
        pa += len(ai)
        pb += len(bi)
    block = slots = slot_class = None
    if classes and all(len(ai) == len(bi) for ai, bi, *_ in classes):
        block = np.full((pa, pb), np.inf)
        slot_class = np.empty(pa, dtype=np.intp)
        for c, (_, _, sa, ea, sb, eb) in enumerate(classes):
            block[sa:ea, sb:eb] = 0.0
            slot_class[sa:ea] = c
        slots = np.arange(pa)
    return CorrespondencePlan(
        n_atoms, sa_arr, sb_arr, tuple(exact), tuple(fallback), complete=not left_a,
        template=template,
        order_a=np.concatenate(order_a) if order_a else np.empty(0, dtype=int),
        order_b=np.concatenate(order_b) if order_b else np.empty(0, dtype=int),
        classes=tuple(classes), topo=topo, block=block, slots=slots, slot_class=slot_class)


def atom_correspondence(a_coords, b_coords, plan: CorrespondencePlan):
    """Geometric atom correspondence between two molecules. Returns (perm, rmsd): A atom i -> B atom perm[i].

    Atoms sharing a class (topological colour, or local signature) are matched by Hungarian
    assignment on their squared distances, which gives the least-RMSD map within the classes; atoms
    whose signature count differs between the molecules (flexible-bond noise) fall back to
    element-only matching. When the molecules have unequal atom
    counts per element class (allow_partial / disorder drift), the rectangular Hungarian matches
    min(len_A, len_B) atoms per class and the surplus stays unmatched (perm == -1). RMSD is always
    computed over the matched atoms only, so a leftover -1 can never index B with a negative
    wrap-around.

    If every atom's nearest same-class atom is a different one, that map is the optimal assignment
    of every class at once (each term of the sum is individually minimal), so the Hungarian solver
    is only called for the classes whose nearest-atom map is not a bijection. The classes are laid
    out back to back in the same slots on both sides, so the sorted nearest slots differ from
    0..q-1 exactly inside the classes where two atoms share a nearest one.
    """
    perm = plan.template.copy()                           # singles are already scattered into it
    classes = plan.classes
    if classes:
        # One gather per molecule, not two per class: each class is then a contiguous slice of it.
        xa = a_coords[plan.order_a]
        xb = b_coords[plan.order_b]
        block = plan.block
        if block is not None:
            d = _cdist_sq(xa, xb)                      # squared: the assignment minimises RMSD
            near = (d + block).argmin(axis=1)
            perm[plan.order_a] = plan.order_b[near]
            near.sort()
            clash = near != plan.slots
            if clash.any():
                for k in sorted(set(plan.slot_class[clash].tolist())):
                    ai, bi, sa, ea, sb, eb = classes[k]
                    r, c = linear_sum_assignment(d[sa:ea, sb:eb])
                    perm[ai[r]] = bi[c]
        else:
            for ai, bi, sa, ea, sb, eb in classes:
                r, c = linear_sum_assignment(_cdist_sq(xa[sa:ea], xb[sb:eb]))
                perm[ai[r]] = bi[c]                       # rectangular -> only min(len) get matched
    if plan.complete:
        return perm, rmsd(a_coords, b_coords[perm])
    m = perm >= 0
    return perm, (rmsd(a_coords[m], b_coords[perm[m]]) if m.any() else np.inf)


def atom_correspondence_stack(a_coords, posed, plan, want_rmsd=True):
    """atom_correspondence for a stack of posed B molecules (s, n, 3) at once: (perms (s, n), rmsds).

    For a complete plan whose classes are square (or absent). One distance computation and one
    nearest-atom pass serve the whole stack, and the Hungarian solver runs only for the members
    whose nearest atoms collide, on the very distances the one-at-a-time call would hand it: each
    distance is computed by the same kernel from the same two points, so every permutation and
    every RMSD is the one atom_correspondence returns, bit for bit.
    """
    s = len(posed)
    perms = np.empty((s, plan.n_atoms), dtype=plan.template.dtype)
    perms[:] = plan.template
    classes = plan.classes
    if classes:
        xa = a_coords[plan.order_a]
        q = len(xa)
        d = _cdist_sq(xa, posed[:, plan.order_b].reshape(-1, 3)).reshape(q, s, q).transpose(1, 0, 2)
        near = (d + plan.block).argmin(axis=2)
        perms[:, plan.order_a] = plan.order_b[near]
        near.sort(axis=1)
        clash = near != plan.slots
        if clash.any():
            slot_class = plan.slot_class
            for k in np.flatnonzero(clash.any(axis=1)).tolist():
                dk, row = d[k], perms[k]
                for j in sorted(set(slot_class[clash[k]].tolist())):   # the classes that collide
                    ai, bi, sa, ea, sb, eb = classes[j]
                    r, c = linear_sum_assignment(dk[sa:ea, sb:eb])
                    row[ai[r]] = bi[c]
    if not want_rmsd:
        return perms, None
    diff = a_coords - posed[np.arange(s)[:, None], perms]
    diff *= diff
    rr = np.add.reduce(_row_sums(diff), axis=1)
    rr /= plan.n_atoms
    return perms, np.sqrt(rr).tolist()


def class_permutations(a_groups, b_groups, n_atoms, cap=MAX_START_PERMS):
    """All signature-consistent A->B atom correspondences, or [] if there are too many.

    For small/symmetric molecules this is a few permutations (e.g. a methyl/phosphonate's 3! = 6) and
    gives an exact correspondence to seed from; for large symmetric molecules the count blows past
    the cap and we fall back to principal-axis seeding instead.
    """
    if set(a_groups) != set(b_groups):
        return []
    count = 1
    for s, ai in a_groups.items():
        if len(b_groups[s]) != len(ai):
            return []
        count *= math.factorial(len(ai))
        if count > cap:
            return []
    classes = list(a_groups.items())
    orderings = [list(permutations(b_groups[s])) for s, _ in classes]
    perms = []
    for combo in product(*orderings):
        perm = np.empty(n_atoms, dtype=int)
        for (_, ai), b_order in zip(classes, combo, strict=True):
            perm[ai] = b_order
        perms.append(perm)
    return perms
