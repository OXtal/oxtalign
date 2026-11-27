"""Per-comparison tables keyed by molecule pair: correspondence plans and what is seeded from them.

One `Plans` object lives for one directed comparison. It hands out the `CorrespondencePlan` of a
molecule pair (one object for all symmetry copies, which is what lets a whole shell be overlaid as
one stack) and holds the memos of the central-pair seeding (seeding.py).
"""
from __future__ import annotations

import numpy as np

from ..model import Structure
from .correspondence import CorrespondencePlan, build_plan, class_permutations, signature_classes
from .isometry import anchor_atoms, isometry_maps
from .topology import graph_name, topology_of


def principal_axes(x):
    """The principal axes of a point set as rows (the identity for fewer than 3 points)."""
    xc = x - x.mean(axis=0)
    if len(x) < 3:
        return np.eye(3)
    # Only the three right singular vectors are used. A full SVD also constructs
    # an unused n_atoms by n_atoms matrix of left singular vectors.
    _, _, Vt = np.linalg.svd(xc, full_matrices=False)
    return Vt


class Plans:
    """The molecule-pair tables of one directed comparison of A's shell against B.

    ``get(ia, ib)`` is the correspondence plan of A's molecule ia and B's molecule ib. The other
    methods are per-pair or per-molecule tables the seeding reads (start permutations, principal
    axes, element codes, near-isometric maps). All of it is derived from the two structures alone,
    so a Plans object can be shared by every candidate of a comparison.
    """

    def __init__(self, A: Structure, B: Structure, topology: str = "ignore",
                 inversions: tuple = (False, True)):
        self.A, self.B = A, B
        self.topology = topology
        self.inversions = inversions  # the chiralities searched; a central pair is seeded for all at once
        # False when allow_partial pairs two species of different composition: only then can a
        # matched molecule's RMSD (over the shared atoms) be less than its centroid distance
        self.exact_species = True
        self.b_keys = [m.species_key for m in B.molecules]
        self._n_atoms = [m.n_atoms for m in A.molecules]
        # correspondence plans; symmetry copies share class tables, hence plans and permutations
        self.plan_memo: dict[tuple[int, int], CorrespondencePlan] = {}    # (ia, ib) -> plan
        self._shared = {}             # (id(A classes), id(B classes)) -> plan
        self._sig = {}                # (side, index) -> 1-hop signature classes
        self._sig_memo = {}           # graph name -> the same
        self._perms: dict[tuple[int, int], list] = {}                     # (ia, ib) -> start permutations
        self._shared_perms = {}       # (id(A classes), id(B classes)) -> start permutations
        self.sound_maps = set()       # (id(plan), atom maps) known to preserve every bond
        self.pin_memo = {}            # id(plan) -> pinned colour refinements (see min_rmsd_isomorphism)
        # seeding memos (written by seeding.py)
        self.seed_memo = {}           # (ia, ib, iters, max_seeds, tol) -> {invert: seeds}
        self.map_memo: dict[tuple[int, int], list] = {}                   # (ia, ib) -> near-isometric maps
        self.isometry_memo = {}       # (ia, ib, invert, id(base seeds)) -> near-isometry seeds
        self._b_stacks = {}           # sign -> ({n_atoms: (k, n, 3) signed coords}, row of each base)
        self._elements: dict[str, int] = {}                               # element -> code
        self._labels: dict[tuple[str, int], np.ndarray] = {}              # (side, index) -> element codes

    def _signature_groups(self, side: str, index: int) -> dict:
        got = self._sig.get((side, index))
        if got is None:
            struct = self.A if side == "A" else self.B
            key = graph_name(struct, index)
            got = self._sig_memo.get(key)
            if got is None:
                got = self._sig_memo[key] = signature_classes(struct.molecules[index])
            self._sig[(side, index)] = got
        return got

    def b_stack(self, sign: int):
        """B's molecules, sign-folded and stacked by atom count, for the batched correspondence."""
        got = self._b_stacks.get(sign)
        if got is None:
            by_n: dict[int, list] = {}
            row = []
            for m in self.B.molecules:
                rows = by_n.setdefault(m.n_atoms, [])
                row.append(len(rows))
                rows.append(sign * m.coords)
            got = self._b_stacks[sign] = ({k: np.array(v) for k, v in by_n.items()}, row)
        return got

    def groups(self, ia: int, ib: int) -> tuple[dict, dict, tuple | None]:
        """Correspondence classes of a molecule pair: topological colours when the two bond graphs
        are WL-equivalent (and topology is in use), else the geometric 1-hop signatures."""
        if self.topology != "ignore":
            ta, tb = topology_of(self.A, ia, self.B), topology_of(self.B, ib, self.A)
            if ta is tb or ta.key == tb.key:
                return ta.groups, tb.groups, (ta, tb)
        return self._signature_groups("A", ia), self._signature_groups("B", ib), None

    def graph(self, side: str, index: int) -> bytes:
        """A name for the molecule's bond-graph class (equal for WL-equivalent molecules)."""
        if side == "A":
            return topology_of(self.A, index, self.B).key
        return topology_of(self.B, index, self.A).key

    def get(self, ia: int, ib: int) -> CorrespondencePlan:
        plan = self.plan_memo.get((ia, ib))
        if plan is None:
            ga, gb, topo = self.groups(ia, ib)
            # The plan is a function of the two groupings alone, and symmetry copies share those
            # objects: one plan then serves every molecule pair of a Z' = 1 comparison, which is
            # also what lets assign_shell treat the whole shell as one batch.
            key = (id(ga), id(gb))
            plan = self._shared.get(key)
            if plan is None:
                plan = self._shared[key] = build_plan(ga, gb, self._n_atoms[ia], topo)
            self.plan_memo[(ia, ib)] = plan
        return plan

    def perms(self, ia: int, ib: int) -> list:
        """Signature-consistent start correspondences for the central pair (see class_permutations)."""
        perms = self._perms.get((ia, ib))
        if perms is None:
            ga, gb, _ = self.groups(ia, ib)
            key = (id(ga), id(gb))        # a function of the two groupings, like the plan
            perms = self._shared_perms.get(key)
            if perms is None:
                perms = self._shared_perms[key] = class_permutations(ga, gb, self._n_atoms[ia])
            self._perms[(ia, ib)] = perms
        return perms

    def axes(self, side: str, index: int, invert: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(principal axes, centroid) of one molecule, optionally of its inverted coordinates."""
        struct = self.A if side == "A" else self.B
        key = ("axes", index, invert)                      # a function of the molecule alone
        axes = struct.cache.get(key)
        if axes is None:
            coords = struct.molecules[index].coords
            if invert:
                coords = -coords
            axes = struct.cache[key] = (principal_axes(coords), coords.mean(axis=0))
        return axes

    def labels(self, side: str, index: int) -> np.ndarray:
        """One molecule's per-atom element codes, interned across both structures."""
        key = (side, index)
        lab = self._labels.get(key)
        if lab is None:
            mol = (self.A if side == "A" else self.B).molecules[index]
            lab = self._labels[key] = np.fromiter(
                (self._elements.setdefault(e, len(self._elements)) for e in mol.elements),
                dtype=np.intp, count=mol.n_atoms)
        return lab

    def maps(self, ia: int, ib: int) -> list:
        """Near-isometric overlays of central B[ib] onto central A[ia]; shared by both chiralities."""
        found = self.map_memo.get((ia, ib))
        if found is None:
            a, b = self.A.molecules[ia], self.B.molecules[ib]
            if b.n_atoms != a.n_atoms or a.n_atoms < 4:
                self.map_memo[(ia, ib)] = []
                return []
            lab_a = self.labels("A", ia)
            anchors = self.A.cache.get(("anchors", ia))      # a function of the molecule alone
            if anchors is None:
                anchors = self.A.cache[("anchors", ia)] = anchor_atoms(a.coords, lab_a)
            found = self.map_memo[(ia, ib)] = isometry_maps(a.coords, lab_a, anchors, b.coords,
                                                          self.labels("B", ib))
        return found
