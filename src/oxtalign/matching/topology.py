"""A molecule's bond graph: canonical atom colours and the minimum-RMSD graph isomorphism.

Colours come from Weisfeiler-Leman refinement of the perceived bond graph (element as the first
colour). Two molecules with the same sorted colours are taken as the same graph class; their colours
are then the classes atoms may be paired within (see correspondence.py), and a pairing that breaks a
bond is replaced by the best isomorphism at that pose (`min_rmsd_isomorphism`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..align import _cdist_sq
from ..model import Structure
from .constants import ISO_NODES

# Mixing constants of the colour hash (those of splitmix64) and its shifts.
_K1, _K2, _K3 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
_S29, _S32 = np.uint64(29), np.uint64(32)


def _wl_step(c, adj):
    """One round of colour refinement: new colour = hash(own colour, multiset of neighbour colours).

    Pure uint64 array arithmetic (wrapping), so it is deterministic on every platform and needs no
    Python-level hashing: each colour is scrambled, the neighbours' scrambled colours are summed (a
    multiset hash, via one small integer matrix product) and the pair is scrambled again.
    """
    h = c * _K1
    h ^= h >> _S29
    h *= _K2
    h ^= h >> _S32
    out = (c ^ _K3) * _K2 + np.matmul(adj, h[..., None])[..., 0] * _K1
    out ^= out >> _S29
    out *= _K3
    out ^= out >> _S32
    return out


@dataclass(frozen=True, slots=True)
class Topology:
    """One molecule's bond graph, as the correspondence needs it. A pure function of the molecule."""

    colours: np.ndarray     # (n,) uint64 stable Weisfeiler-Leman colours, comparable across molecules
    ordered: np.ndarray     # the same, sorted: equal for two molecules iff they are WL-equivalent
    key: bytes              # ordered.tobytes(), a hashable name for the graph class
    adj: np.ndarray         # (n, n) uint64 0/1 adjacency
    linked: np.ndarray      # (n, n) bool adjacency
    bi: np.ndarray          # bond endpoints, each bond once
    bj: np.ndarray
    groups: dict            # colour -> atom-index array


def bond_topology(mol) -> Topology:
    """The Topology of one molecule: element colours refined until the partition is stable.

    The colour hash is a function of the graph alone, so isomorphic graphs get the same colours
    whatever their atom order, and molecules with different sorted colours are not isomorphic.
    """
    n = mol.n_atoms
    linked = np.zeros((n, n), dtype=bool)
    if mol.bonds:
        b = np.asarray(mol.bonds, dtype=np.intp)
        linked[b[:, 0], b[:, 1]] = True
        linked[b[:, 1], b[:, 0]] = True
    bi, bj = np.nonzero(linked)
    upper = bi < bj                  # each bond once, in row-major order
    bi, bj = bi[upper], bj[upper]
    adj = linked.astype(np.uint64)
    c = np.fromiter((int.from_bytes(e.encode(), "little") + 1 for e in mol.elements), dtype=np.uint64,
                    count=n)
    k = len(set(c.tolist()))
    while True:                      # isomorphic graphs stop after the same number of rounds
        c2 = _wl_step(c, adj)
        k2 = len(set(c2.tolist()))
        if k2 == k:
            break
        c, k = c2, k2
    order = np.argsort(c, kind="stable")
    ordered = c[order]
    values = ordered.tolist()
    groups, start = {}, 0
    for stop in range(1, n + 1):     # one class per run of equal colours, in colour order
        if stop == n or values[stop] != values[start]:
            groups[values[start]] = order[start:stop]
            start = stop
    return Topology(c, ordered, ordered.tobytes(), adj, linked, bi, bj, groups)


def _topologies(struct: Structure) -> tuple:
    """(per-molecule Topology slots, per-molecule graph names, (elements, bonds) -> graph name,
    graph name -> Topology) of a structure, filled lazily and memoized on it."""
    got = struct.cache.get("topology")
    if got is None:
        count = len(struct.molecules)
        got = struct.cache["topology"] = ([None] * count, [None] * count, {}, {})
    return got


def graph_name(struct: Structure, index: int) -> tuple:
    """A hashable name for one molecule's labelled graph: its elements and its sorted bond list.

    Symmetry copies list the same bonds in different orders. Everything derived from the graph (the
    colours, the 1-hop signatures) is a function of the bonds as a multiset, so naming the graph
    by its sorted bond list gives all copies one Topology object, hence one correspondence plan,
    and lets assign_shell overlay the whole shell as a single batch.
    """
    _, names, raw, _ = _topologies(struct)
    name = names[index]
    if name is None:
        mol = struct.molecules[index]
        key = (mol.elements, mol.bonds)
        name = raw.get(key)
        if name is None:
            name = raw[key] = (mol.elements,
                               tuple(sorted((a, b) if a < b else (b, a) for a, b in mol.bonds)))
        names[index] = name
    return name


def topology_of(struct: Structure, index: int, other: Structure | None = None) -> Topology:
    """One molecule's Topology; a molecule of ``other`` with the same graph donates its own."""
    slots, _, _, memo = _topologies(struct)
    topo = slots[index]
    if topo is None:
        name = graph_name(struct, index)
        topo = memo.get(name)
        if topo is None:
            if other is not None:
                topo = _topologies(other)[3].get(name)
            if topo is None:
                topo = bond_topology(struct.molecules[index])
            memo[name] = topo
        slots[index] = topo
    return topo


def _refine_pair(colours, adj):
    """Refine two colourings in lockstep to stability; None if they stop being equivalent.

    ``colours`` is the (2, n) stack of the two colourings and ``adj`` the (2, n, n) stack of the
    adjacencies: one round of _wl_step on the stack is that round on each (integer arithmetic,
    exact in any order), at half the array operations.
    """
    known = -1
    while True:
        la, lb = colours.tolist()
        ka, kb = len(set(la)), len(set(lb))
        if ka != kb:
            return None
        if ka == known:
            break
        known = ka
        colours = _wl_step(colours, adj)
    if sorted(la) != sorted(lb):
        return None
    return colours[0], colours[1]


def min_rmsd_isomorphism(xa, xb, ta: Topology, tb: Topology, limit: float, max_nodes: int = ISO_NODES,
                 pins: dict | None = None):
    """Minimum-RMSD graph isomorphism A -> B at a fixed pose: (perm, rmsd), or (None, inf).

    Branch and bound by individualisation-refinement. At every node the atoms are matched by
    Hungarian assignment within the current colour classes; that cost bounds every isomorphism of
    the node from below, so a node is dropped when it cannot beat the incumbent (initially
    ``limit``, the RMSD above which the caller has no use for the molecule) and is solved outright
    when its assignment already preserves every bond. Otherwise one atom of a broken bond is pinned
    to each of its candidates in turn, nearest first, and the colours refined again. Independent
    local symmetries (several phenyls, CF3 groups) are resolved together by each assignment, so the
    tree stays a handful of nodes; ``max_nodes`` bounds the pathological rest, returning the best
    isomorphism found so far.

    Which colouring a pin refines to depends on the two graphs alone, not on the pose. ``pins`` is
    a memo of those refinements for this pair of graphs: the same pins come back for every pose a
    molecule pair is corrected at.
    """
    n = len(xa)
    D = _cdist_sq(np.ascontiguousarray(xa, dtype=np.float64), np.ascontiguousarray(xb, dtype=np.float64))
    best = [limit * limit * n, None]
    nodes = [0]
    bi, bj = ta.bi, ta.bj
    adj = None

    def visit(ca, cb, depth):
        nodes[0] += 1
        cost = np.where(ca[:, None] != cb[None, :], 1e12, D)
        _, perm = linear_sum_assignment(cost)
        total = float(cost[np.arange(n), perm].sum())
        if total >= best[0]:
            return
        broken = np.flatnonzero(~tb.linked[perm[bi], perm[bj]])
        if not len(broken):
            best[0], best[1] = total, perm
            return
        if nodes[0] >= max_nodes:
            return
        # pin an end of the first broken bond that still has a choice (the one with fewer options)
        pick, options = -1, None
        for i in (int(bi[broken[0]]), int(bj[broken[0]])):
            cand = np.flatnonzero(cb == ca[i])
            if len(cand) > 1 and (options is None or len(cand) < len(options)):
                pick, options = i, cand
        if options is None:
            return                                         # both ends are forced: no isomorphism here
        floor = cost.min(axis=1)
        rest = float(floor.sum() - floor[pick])
        nonlocal adj
        if adj is None:
            adj = np.stack((ta.adj, tb.adj))
        mark = np.uint64(0xD6E8FEB86659FD93) + np.uint64(depth)
        for j in options[np.argsort(D[pick, options], kind="stable")]:
            if rest + D[pick, j] >= best[0]:
                break
            if pins is None:
                pinned = np.stack((ca, cb))
                pinned[0, pick] ^= mark
                pinned[1, j] ^= mark
                refined = _refine_pair(pinned, adj)
            else:
                key = (ca.tobytes(), cb.tobytes(), pick, int(j), depth)
                refined = pins.get(key, pins)
                if refined is pins:
                    pinned = np.stack((ca, cb))
                    pinned[0, pick] ^= mark
                    pinned[1, j] ^= mark
                    refined = pins[key] = _refine_pair(pinned, adj)
            if refined is not None:
                visit(*refined, depth + 1)
            if nodes[0] >= max_nodes:
                return

    visit(ta.colours, tb.colours, 0)
    if best[1] is None:
        return None, np.inf
    return best[1], math.sqrt(best[0] / n)
