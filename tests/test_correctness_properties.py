"""Properties any correct RMSD_n implementation must have, on synthetic crystals (no CSD data needed).

The problem (docs/METHOD.md) is an optimisation: over rigid motions g (proper, or also improper with
inversion allowed), maximise the number of A-shell molecules overlaid within ``mol_rmsd_tol`` on distinct
same-species molecules of B, then minimise the RMSD. Several properties follow from that statement alone,
whatever the search:

* compare(A, A) is a full match at ~0, and so is A against any re-expression of A (P1 expansion, origin
  shift, atom order, supercell, another cell choice, a rigid motion of the whole crystal, and -- for a
  centrosymmetric crystal -- its mirror image even without inversion);
* the reported transform, applied to the shell built around the reported central molecule, reproduces
  the reported n_matched and RMSD (the result is a checkable certificate);
* ``symmetric=True`` is exactly independent of the argument order;
* the optimum is monotone in the tolerance: a pose matching m molecules within tol matches at least m
  within any larger tol;
* allowing inversion only enlarges the search space, so its optimum is never worse than the proper-only one;
* 1e-13 of coordinate noise does not change the answer.

Every test runs once per search tier (``standard``, ``exhaustive``). The properties about what
a result *is* -- exact matches of re-expressions, the certificate, symmetry in the argument order, noise --
hold in every tier. The three about what the search *finds* (monotone in the tolerance, inversion as a
superset, every B molecule a candidate) are properties of the optimum; ``standard`` stops after the first
pass and one rescue, and on the seeds named in ``_BEYOND_STANDARD`` the answer needs a later stage. Those
cases are strict xfails for ``standard`` only, with the stage each needs.
"""
from __future__ import annotations

import gemmi
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

import oxtalign.matching.search as search
from oxtalign import compare as _compare
from oxtalign import from_arrays
from oxtalign.model import Molecule, Structure, UnitCell

_TIERS = ("standard", "exhaustive")
_tier = ["standard"]


@pytest.fixture(autouse=True, params=_TIERS)
def tier(request):
    """Runs every test of this module once per search tier."""
    _tier[0] = request.param
    yield request.param
    _tier[0] = "standard"


def compare(*args, **kw):
    kw.setdefault("search", _tier[0])
    return _compare(*args, **kw)


# (test, seed) -> the stage of the search the property needs there, which ``standard`` does not run.
# Measured by adding the stages to ``standard`` one at a time.
_BEYOND_STANDARD = {
    ("tolerance", 0): "at tol 0.4 A the 5th molecule is reached by any one of: the second pass over "
                      "inequivalent sites, the neighbour anchors, the near-miss hill climb",
    ("inversion", 0): "the proper-only search is re-scored on the mirror shell and gains a molecule there; "
                      "the default mode needs the site pass plus the neighbour anchors or the top-four "
                      "rescue to reach it",
    ("every_b", 4): "the site pass: one B central per distinct environment, not per conformer",
}


def _beyond_standard(request, tier, test, seed):
    reason = _BEYOND_STANDARD.get((test, seed))
    if tier == "standard" and reason:
        request.applymarker(pytest.mark.xfail(strict=True, reason="search='standard' stops short: " + reason))


_EL = ["C", "C", "N", "O", "C", "Cl", "C"]
_MOL = np.array([[0.0, 0.0, 0.0], [1.50, 0.0, 0.0], [2.05, 1.38, 0.0], [1.25, 2.30, 0.45],
                 [-0.62, -1.20, 0.75], [-0.70, 1.45, -0.80], [2.40, -0.95, 1.05]])
_CELL = (9.5, 10.5, 11.5, 90.0, 97.0, 90.0)
_OPS = ["x,y,z", "-x,1/2+y,1/2-z", "-x,-y,-z", "x,1/2-y,1/2+z"]          # P2_1/c


def _orth(cell=_CELL):
    return np.array(gemmi.UnitCell(*cell).orth.mat.tolist())


def _asym():
    O = _orth()
    return (_MOL - _MOL.mean(0) + np.array([0.21, 0.13, 0.17]) @ O.T) @ np.linalg.inv(O).T


def _p1_frac():
    fa = _asym()
    return np.concatenate([fa, fa * [-1, 1, -1] + [0, 0.5, 0.5], -fa, fa * [1, -1, 1] + [0, 0.5, 0.5]])


def _crystal():
    return from_arrays(_EL * 4, _p1_frac(), cell=_CELL)


def _deformed(seed, rot_deg=12.0, shift=0.5):
    """A's P1 cell with every molecule given its own random rigid rotation and translation."""
    rng = np.random.default_rng(seed)
    O = _orth()
    cart = _p1_frac() @ O.T
    n = len(_EL)
    out = []
    for k in range(4):
        X = cart[k * n:(k + 1) * n]
        c = X.mean(0)
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        ang = np.radians(rot_deg) * rng.uniform(0.3, 1.0)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
        out.append((X - c) @ R.T + c + rng.normal(scale=shift, size=3))
    return from_arrays(_EL * 4, np.concatenate(out) @ np.linalg.inv(O).T, cell=_CELL)


def _rigid(s: Structure, R, t, mirror=False) -> Structure:
    """The same crystal moved rigidly (mirror: reflected through x = 0 first)."""
    M = np.diag([-1.0, 1.0, 1.0]) if mirror else np.eye(3)
    Q = R @ M
    orth = Q @ s.cell.orth
    c = s.cell
    cell = UnitCell(c.a, c.b, c.c, c.alpha, c.beta, c.gamma, list(c.symops), orth, np.linalg.inv(orth))
    mols = [Molecule(m.elements, m.coords @ Q.T + t, m.labels, m.bonds, m.species_key) for m in s.molecules]
    return Structure(mols, cell, s.source + "-moved")


def _rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def _reexpressed(kind):
    """A re-expression of the synthetic P2_1/c crystal: the same infinite set of atoms."""
    frac = _p1_frac()
    if kind == "symops":
        return from_arrays(_EL, _asym(), cell=_CELL, symops=_OPS)
    if kind == "origin":
        return from_arrays(_EL * 4, np.mod(frac + [0.137, 0.281, 0.419], 1.0), cell=_CELL)
    if kind == "shuffle":
        order = np.random.default_rng(3).permutation(len(frac))
        return from_arrays([(_EL * 4)[i] for i in order], frac[order], cell=_CELL)
    if kind == "supercell":
        big = np.concatenate([(frac + [i, 0, 0]) / [2, 1, 1] for i in range(2)])
        return from_arrays(_EL * 8, big, cell=(2 * _CELL[0], *_CELL[1:]))
    if kind == "cell_choice":                       # a' = a, b' = a + b, c' = c - a
        T = np.array([[1, 0, 0], [1, 1, 0], [-1, 0, 1]], float)
        L = _orth().T                               # rows a, b, c
        return from_arrays(_EL * 4, np.mod(frac @ np.linalg.inv(T), 1.0), cell=T @ L)
    if kind == "rigid_motion":
        return _rigid(_crystal(), _rotation(1), np.array([3.0, -7.0, 11.0]))
    if kind == "mirror":                            # centrosymmetric: its mirror image is itself
        return _rigid(_crystal(), _rotation(2), np.array([1.0, 2.0, 3.0]), mirror=True)
    raise ValueError(kind)


_KINDS = ["symops", "origin", "shuffle", "supercell", "cell_choice", "rigid_motion", "mirror"]
_MODES = {"default": {}, "noinv": {"allow_inversion": False}, "symmetric": {"symmetric": True}}


@pytest.mark.parametrize("mode", list(_MODES))
def test_self_comparison_is_an_exact_full_match(mode):
    A = _crystal()
    r = compare(A, A, n=15, **_MODES[mode])
    assert r.status == "full" and r.n_matched == 15 and r.rmsd_n < 1e-9


@pytest.mark.parametrize("mode", list(_MODES))
@pytest.mark.parametrize("kind", _KINDS)
def test_reexpressions_of_one_crystal_match_exactly(kind, mode):
    A, B = _crystal(), _reexpressed(kind)
    for x, y in ((A, B), (B, A)):
        r = compare(x, y, n=15, **_MODES[mode])
        assert r.n_matched == 15 and r.rmsd_n < 1e-6, (kind, mode, r)


# --- the result is a certificate -----------------------------------------------------------------------

def _contact_shell(S: Structure, centre: int, n: int):
    """The central molecule plus its n - 1 closest-contact lattice images, by brute force."""
    L = S.cell.lattice_vectors
    X0 = S.molecules[centre].coords
    cand = []
    for k, m in enumerate(S.molecules):
        for s in np.array(np.meshgrid(*[range(-3, 4)] * 3)).reshape(3, -1).T:
            if k == centre and not s.any():
                continue
            X = m.coords + s @ L
            cand.append((float(np.sqrt(((X[:, None] - X0[None]) ** 2).sum(-1).min())), X))
    cand.sort(key=lambda c: c[0])
    return [X0] + [X for _, X in cand[: n - 1]], cand[n - 2][0], cand[n - 1][0]


def _recount(A: Structure, B: Structure, r, n=15, tol=1.0):
    """Independent recount of a result: (n_matched, rmsd) of its transform on its own shell, or None
    when the shell is ambiguous (a tie at the n-th contact) and the certificate is undetermined."""
    if r.transform is None:
        return 0, float("nan")
    shell, d_last, d_next = _contact_shell(A, r.central_a, n)
    if abs(d_next - d_last) < 1e-6:
        return None
    T = r.transform
    sign = -1.0 if r.inverted else 1.0
    L = B.cell.lattice_vectors
    imgs = [(sign * (m.coords + s @ L)) @ T[:3, :3].T + T[:3, 3] for m in B.molecules
            for s in np.array(np.meshgrid(*[range(-4, 5)] * 3)).reshape(3, -1).T]
    cents = np.array([Z.mean(0) for Z in imgs])
    rows, sq, atoms = [], [], 0
    cost = np.full((len(shell), len(imgs)), 1e9)
    for i, X in enumerate(shell):
        for j in np.flatnonzero(np.linalg.norm(cents - X.mean(0), axis=1) < tol):
            D = ((X[:, None] - imgs[j][None]) ** 2).sum(-1)
            a, b = linear_sum_assignment(D)          # every atom of this rigid molecule is distinct
            rr = float(np.sqrt(D[a, b].mean()))
            if rr < tol:
                cost[i, j] = rr
    a, b = linear_sum_assignment(cost)
    for i, j in zip(a, b, strict=True):
        if cost[i, j] < 1e9:
            rows.append(i)
            sq.append(cost[i, j] ** 2 * len(shell[i]))
            atoms += len(shell[i])
    return len(rows), (float(np.sqrt(sum(sq) / atoms)) if atoms else float("nan"))



@pytest.mark.parametrize("mode", ["default", "noinv"])
@pytest.mark.parametrize("seed", range(10))
def test_the_reported_overlay_reproduces_the_reported_match(seed, mode):
    """B (deformed, no symmetry, so no contact ties) supplies the shell: recount the claim independently."""
    A, B = _crystal(), _deformed(seed)
    r = compare(B, A, n=15, **_MODES[mode])
    got = _recount(B, A, r)
    if got is None:
        pytest.skip("tie at the n-th contact: the shell is not unique")
    assert got[0] == r.n_matched
    assert got[1] == pytest.approx(r.rmsd_n, abs=1e-9, nan_ok=True)


def _recount_on_own_shell(A, B, r, n=15):
    """_recount on the shell OXtalign itself builds around the reported central molecule."""
    from oxtalign.cluster import nearest_shell
    shell = [m.coords for m in nearest_shell(A, r.central_a, n)]
    global _contact_shell
    brute = _contact_shell
    _contact_shell = lambda S, c, k: (shell, 0.0, 1.0)      # noqa: E731
    try:
        return _recount(A, B, r, n)
    finally:
        _contact_shell = brute


@pytest.mark.parametrize("seed", [2, 5, 6])
def test_proper_only_overlay_reproduces_on_its_own_shell_without_reexpression(seed):
    A, B = _crystal(), _deformed(seed)
    r = compare(A, B, n=15, allow_inversion=False)
    got = _recount_on_own_shell(A, B, r)
    assert got[0] == r.n_matched and got[1] == pytest.approx(r.rmsd_n, abs=1e-9, nan_ok=True)


@pytest.mark.parametrize("seed", [1, 24])
def test_proper_only_overlay_reproduces_on_its_own_shell(seed):
    """allow_inversion=False with A's improper symmetry s: the inverted overlay onto the shell around a is
    reported as a proper overlay onto the shell around s(a). A P2_1/c shell has symmetry-tied contacts at
    the n-th place and the shell around s(a) breaks the tie differently from the mirror image of the
    scored one, so the overlay has to be scored again on the shell it names."""
    A, B = _crystal(), _deformed(seed)
    r = compare(A, B, n=15, allow_inversion=False)
    got = _recount_on_own_shell(A, B, r)
    assert got[0] == r.n_matched and got[1] == pytest.approx(r.rmsd_n, abs=1e-9, nan_ok=True)


def _translated_copies(xs):
    X0 = _MOL - _MOL.mean(0)
    bonds = tuple((i, i + 1) for i in range(len(_EL) - 1))
    return [Molecule(tuple(_EL), X0 + [x, 0.0, 0.0], tuple(f"A{i}" for i in range(len(_EL))), bonds, "MOL")
            for x in xs]


def test_an_unmatchable_molecule_does_not_take_a_matched_molecules_partner():
    """Shell (n = 3): C at 0, Y at 6, X at 9.9 A; B has C' at 0, Y' at 6.8 and V' at 2.3 (plus far
    molecules that centre both clusters on C). C and Y overlay C' and Y' within 1 A; X can match nothing.
    Minimising the summed centroid distance over all three rows would give Y' to X (3.1) and V' to Y
    (3.7) rather than Y' to Y (0.8) and V' to X (7.6), losing Y: 1 molecule instead of 2."""
    A = Structure(_translated_copies([0.0, 6.0, 9.9, -15.9]), None, "A")
    B = Structure(_translated_copies([0.0, 6.8, 2.3, -9.1]), None, "B")
    r = compare(A, B, n=3)
    assert r.n_matched == 2 and r.rmsd_n == pytest.approx(0.4)


# --- order, tolerance, search-space and noise properties -------------------------------------------------

@pytest.mark.parametrize("seed", range(8))
def test_symmetric_is_independent_of_argument_order(seed):
    A, B = _crystal(), _deformed(seed)
    ab, ba = compare(A, B, symmetric=True), compare(B, A, symmetric=True)
    assert ab.n_matched == ba.n_matched
    assert ab.rmsd_n == pytest.approx(ba.rmsd_n, abs=1e-9, nan_ok=True)


_TOLS = (0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5])
def test_n_matched_is_monotone_in_the_tolerance(seed, tier, request):
    _beyond_standard(request, tier, "tolerance", seed)
    A, B = _crystal(), _deformed(seed)
    counts = [compare(A, B, mol_rmsd_tol=t).n_matched for t in _TOLS]
    assert counts == sorted(counts), counts


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_allowing_inversion_never_loses_a_match(seed, tier, request):
    """allow_inversion=True searches proper and improper motions, a superset of the default."""
    _beyond_standard(request, tier, "inversion", seed)
    A, B = _crystal(), _deformed(seed)
    d, p = compare(A, B, allow_inversion=True), compare(A, B)
    assert (d.n_matched, -d.rmsd_n) >= (p.n_matched, -p.rmsd_n - 1e-9)


@pytest.mark.parametrize("seed", [4])
def test_every_b_molecule_is_a_candidate_counterpart(seed, tier, request):
    """The central molecule of A may sit on any molecule of B; trying all of them cannot do worse."""
    _beyond_standard(request, tier, "every_b", seed)
    A, B = _crystal(), _deformed(seed)
    r = compare(A, B)
    orig = search.central_candidates

    def every_b(s, sp, mc, hands=False):
        if s is B:
            return [i for i, m in enumerate(s.molecules) if m.species_key == sp]
        return orig(s, sp, mc, hands)

    try:
        search.central_candidates = every_b
        everything = compare(A, B)
    finally:
        search.central_candidates = orig
    assert r.n_matched >= everything.n_matched


@pytest.mark.parametrize("seed", range(6))
def test_sub_ulp_noise_does_not_change_the_result(seed):
    A, B = _crystal(), _deformed(seed)
    rng = np.random.default_rng(100 + seed)
    noisy = Structure([Molecule(m.elements, m.coords + rng.normal(scale=1e-13, size=m.coords.shape), m.labels,
                                m.bonds, m.species_key) for m in B.molecules], B.cell, B.source)
    for kw in _MODES.values():
        r, q = compare(A, B, **kw), compare(A, noisy, **kw)
        assert r.n_matched == q.n_matched and r.inverted == q.inverted
        assert r.rmsd_n == pytest.approx(q.rmsd_n, abs=1e-8, nan_ok=True)
