"""Matching correctness: invariances, determinism, golden same-form anchors, polymorph separation."""
import numpy as np
import pytest

from oxtalign import compare
from oxtalign.cluster import image_radius, nearest_shell
from oxtalign.compare import load
from oxtalign.model import Molecule, Structure, UnitCell


def _transform_cluster(s: Structure, R, t, mirror=False) -> Structure:
    sign = -1.0 if mirror else 1.0
    mols = [Molecule(m.elements, (sign * m.coords) @ R.T + t, m.labels, m.bonds, m.species_key)
            for m in s.molecules]
    return Structure(mols, None, s.source + "_T")


def _rand_rot(seed):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_identity_is_zero(exp):
    for rel in ["CAPRYL.cif", "RUSXEM.cif", "XAFQON.cif", "ROY/QAXMEH24.cif", "NOFJEX/NOFJEX.cif"]:
        s = load(str(exp / rel))
        r = compare(s, s, n=15)
        assert r.status == "full" and r.n_matched == 15 and r.rmsd_n < 1e-6, rel


def test_rotation_translation_invariance(pred):
    s = load(str(pred / "CAPRYL_seed0_sample_0.cif"))
    moved = _transform_cluster(s, _rand_rot(7), np.array([12.3, -4.5, 6.7]))
    r = compare(s, moved, n=15)
    assert r.n_matched == 15 and r.rmsd_n < 1e-6


def test_enantiomer_detected_via_inversion(pred):
    s = load(str(pred / "CAPRYL_seed0_sample_0.cif"))
    mirrored = _transform_cluster(s, _rand_rot(3), np.zeros(3), mirror=True)
    r_inv = compare(s, mirrored, n=15, allow_inversion=True)
    assert r_inv.n_matched == 15 and r_inv.rmsd_n < 1e-6 and r_inv.inverted
    r_noinv = compare(s, mirrored, n=15, allow_inversion=False)
    assert r_noinv.rmsd_n > 0.1 or r_noinv.n_matched < 15


def test_determinism(exp):
    a, b = str(exp / "HOLSUX" / "HOLSUX.cif"), str(exp / "HOLSUX" / "HOLSUX01.cif")
    r1, r2 = compare(a, b, n=15), compare(a, b, n=15)
    assert r1.rmsd_n == r2.rmsd_n and r1.n_matched == r2.n_matched


def test_different_compounds_fail(exp):
    r = compare(str(exp / "CAPRYL.cif"), str(exp / "MUZKOL.cif"), n=15)
    assert r.status == "failed" and "not in other structure" in r.message


def test_golden_same_form_anchor(exp):
    """COMPACK calls this pair the same form with RMSD_15 < 0.1 — we must reproduce that."""
    r = compare(str(exp / "HOLSUX" / "HOLSUX.cif"), str(exp / "HOLSUX" / "HOLSUX01.cif"), n=15)
    assert r.status == "full" and r.n_matched == 15 and r.rmsd_n < 0.1


def test_elongated_molecule_uses_compack_contact_shell(csd_families):
    """Centroid-nearest shells miss the long-axis contacts in this elongated molecule.

    The contact-nearest shell reproduces CCDC PackingSimilarity's full-shell RMSD_15 and keeps the
    two distinct packings above the 0.25 A duplicate threshold.
    """
    result = compare(
        str(csd_families / "YUFZOQ" / "YUFZOQ01.cif"),
        str(csd_families / "YUFZOQ" / "YUFZOQ04.cif"),
        n=15,
    )

    assert result.status == "full"
    assert result.n_matched == 15
    assert result.rmsd_n == pytest.approx(0.4407111218991615, abs=1e-10)


def test_symmetric_central_molecule_matches_full_shell(csd_families):
    """Ferrocene's inertia tensor is degenerate, so no principal-axis sign flip reaches the right
    orientation and the packing match is missed outright. Near-isometry seeding must recover it."""
    result = compare(
        str(csd_families / "FEROCE" / "FEROCE28.cif"),
        str(csd_families / "FEROCE" / "FEROCE31.cif"),
        n=15,
    )

    assert result.status == "full"
    assert result.n_matched == 15
    assert result.rmsd_n == pytest.approx(0.219, abs=1e-3)   # COMPACK reports 0.219 A


def test_refine_schedule_leaves_a_full_match_unchanged(exp):
    """The wider early tolerance only widens the basin searched: the assignment is always recomputed
    at ``mol_rmsd_tol``, so a full match keeps its RMSD -- to round-off, not bit for bit."""
    a, b = str(exp / "HOLSUX" / "HOLSUX.cif"), str(exp / "HOLSUX" / "HOLSUX01.cif")
    scheduled, plain = compare(a, b, n=15), compare(a, b, n=15, refine_schedule=())

    assert scheduled.n_matched == plain.n_matched == 15
    assert scheduled.rmsd_n == pytest.approx(plain.rmsd_n, abs=1e-12)


def test_contact_shell_radius_covers_molecule_spanning_narrow_cells():
    """Molecular-radius padding must expose contacts beyond the centroid-only tiling."""
    orth = np.diag([10.0, 10.0, 10.0])
    cell = UnitCell(
        10.0,
        10.0,
        10.0,
        90.0,
        90.0,
        90.0,
        ["x,y,z"],
        orth,
        np.linalg.inv(orth),
    )
    molecule = Molecule(
        ("C", "C"),
        np.asarray([[0.0, 0.0, 0.0], [29.9, 0.0, 0.0]]),
        ("C1", "C2"),
        ((0, 1),),
        "ELONGATED",
    )
    structure = Structure([molecule], cell, "elongated")

    assert image_radius(structure, 2) == 2
    assert image_radius(structure, 2, contact=True) == 5
    shell = nearest_shell(structure, 0, 2)

    assert shell[0].centroid == pytest.approx(molecule.centroid)
    assert np.linalg.norm(shell[1].centroid - molecule.centroid) == pytest.approx(30.0)


def test_distinct_polymorphs_separate(exp):
    """Genuinely different ROY polymorphs must not collapse to a full 15/15 match."""
    r = compare(str(exp / "ROY" / "QAXMEH24.cif"), str(exp / "ROY" / "ROY_R05.cif"), n=15)
    assert r.n_matched < 15


def test_allow_partial_recovers_disorder_drift(csd_families):
    """CEGHED's main molecule is perceived as C21 in some determinations and C24 in others (a
    disordered tert-butyl modelled with vs. without its alternate site). The species gate rejects
    this by default; allow_partial overlays the shared scaffold and recovers COMPACK's tight match."""
    a, b = str(csd_families / "CEGHED" / "CEGHED.cif"), str(csd_families / "CEGHED" / "CEGHED01.cif")
    assert compare(a, b, n=15).status == "failed"                 # formula drift -> gate aborts
    r = compare(a, b, n=15, allow_partial=True)
    assert r.status == "full" and r.n_matched == 15 and r.rmsd_n < 0.1


def test_allow_partial_off_is_unchanged(csd_families):
    """allow_partial must not alter results for a pair whose species already match exactly."""
    a, b = str(csd_families / "CEGHED" / "CEGHED01.cif"), str(csd_families / "CEGHED" / "CEGHED04.cif")
    off, on = compare(a, b, n=15), compare(a, b, n=15, allow_partial=True)
    assert off.n_matched == on.n_matched and off.rmsd_n == on.rmsd_n


def test_allow_partial_still_rejects_different_compounds(exp):
    """The close-formula gate must still refuse two genuinely different compounds with the flag on."""
    r = compare(str(exp / "CAPRYL.cif"), str(exp / "MUZKOL.cif"), n=15, allow_partial=True)
    assert r.status == "failed" and r.n_matched == 0


def _opaque_single_molecule(elements, species_key):
    count = len(elements)
    coords = np.column_stack(
        (
            np.arange(count, dtype=float),
            np.arange(count, dtype=float) ** 2 / max(count, 1),
            np.arange(count, dtype=float) ** 3 / max(count * count, 1),
        )
    )
    molecule = Molecule(
        tuple(elements),
        coords,
        tuple(f"A{index}" for index in range(count)),
        tuple((index, index + 1) for index in range(count - 1)),
        species_key,
    )
    return Structure([molecule], None, species_key)


def test_allow_partial_uses_elements_for_distinct_opaque_species_keys():
    left = _opaque_single_molecule(["C"] * 10, "GLOBAL:CONFORMER:LEFT")
    right = _opaque_single_molecule(["C"] * 10, "GLOBAL:CONFORMER:RIGHT")

    assert compare(left, right, n=1).status == "failed"
    result = compare(left, right, n=1, allow_partial=True)

    assert result.status == "full"
    assert result.n_matched == 1
    assert result.rmsd_n < 1e-8


def test_allow_partial_rejects_incompatible_elements_for_opaque_species_keys():
    left = _opaque_single_molecule(["C"] * 10, "GLOBAL:CONFORMER:LEFT")
    right = _opaque_single_molecule(["C"] * 8 + ["N"] * 2, "GLOBAL:CONFORMER:RIGHT")

    result = compare(left, right, n=1, allow_partial=True)

    assert result.status == "failed"
    assert result.n_matched == 0
    assert "not in other structure" in result.message


def test_match_profile_monotone(exp):
    """The coverage curve is non-decreasing in tolerance and reveals the partial motif at larger tol."""
    from oxtalign import match_profile
    rows = match_profile(str(exp / "galunisertib" / "Galunisertib_FORM_IX.cif"),
                         str(exp / "galunisertib" / "Galunisertib_FORM_VIII.cif"), tols=(1.0, 2.0, 3.0))
    ns = [r["n_matched"] for r in rows]
    assert ns == sorted(ns) and ns[-1] > ns[0]          # tighter core grows into the partial overlay


def test_match_profile_same_form_full(exp):
    """A genuine same-form pair is fully matched at every tolerance."""
    from oxtalign import match_profile
    rows = match_profile(str(exp / "HOLSUX" / "HOLSUX.cif"), str(exp / "HOLSUX" / "HOLSUX01.cif"))
    assert all(r["n_matched"] == 15 for r in rows)


# --- proper-rotation-only comparison (allow_inversion=False) on synthetic crystals -----------------

def _cell(orth, symops=("x,y,z",)) -> UnitCell:
    orth = np.asarray(orth, dtype=float)
    a, b, c = orth.T                                       # columns are the lattice vectors
    la, lb, lc = (float(np.linalg.norm(v)) for v in (a, b, c))

    def angle(u, v):
        return float(np.degrees(np.arccos(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))))

    return UnitCell(la, lb, lc, angle(b, c), angle(a, c), angle(a, b), list(symops), orth,
                    np.linalg.inv(orth))


_TRICLINIC = [[9.0, 1.3, 0.7], [0.0, 10.5, 1.9], [0.0, 0.0, 12.0]]
_CHIRAL = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.1, 1.4, 0.0], [3.5, 1.6, 0.6],
                    [1.2, 2.5, -0.4], [-0.6, -0.9, 0.8]]) + np.array([1.4, 2.2, 3.1])
_CHIRAL_EL = ("C", "C", "N", "O", "C", "S")


def _mol(coords, elements=_CHIRAL_EL):
    n = len(elements)
    return Molecule(tuple(elements), np.asarray(coords, dtype=float), tuple(f"A{i}" for i in range(n)),
                    tuple((i, i + 1) for i in range(n - 1)), "MOL")


def _racemic(symops=("x,y,z",), swap=False, shift=(0.0, 0.0, 0.0)) -> Structure:
    """P-1 with a chiral molecule on a general position; ``swap`` lists the other hand first."""
    cell = _cell(_TRICLINIC, symops)
    mols = [_mol(_CHIRAL), _mol(-_CHIRAL + cell.lattice_vectors.sum(axis=0))]
    if swap:
        mols.reverse()
    return Structure([m.translated(np.asarray(shift)) for m in mols], cell, "racemic")


def _assert_overlay_is_exact(A, B, result, n):
    """Every atom of A's shell coincides with a transformed atom of crystal B (proper motion)."""
    from scipy.spatial import cKDTree
    T = result.transform
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0) and not result.inverted
    shell = np.vstack([m.coords for m in nearest_shell(A, result.central_a, n)])
    reps = [m.coords + s @ B.cell.lattice_vectors for m in B.molecules
            for s in np.array(np.meshgrid(*[range(-4, 5)] * 3)).reshape(3, -1).T]
    images = np.vstack(reps) @ T[:3, :3].T + T[:3, 3]
    assert cKDTree(images).query(shell)[0].max() < 1e-6


@pytest.mark.parametrize("symops", [("x,y,z",), ("x,y,z", "-x,-y,-z")])
def test_no_inversion_reaches_the_other_handed_site(symops):
    """A racemic crystal against itself with the hands listed in the other order: the mirror-invariant
    conformer dedup keeps B's wrong-handed molecule, so the match needs B's own inversion centre --
    found from the listed operators or, for a P1 dump, from the geometry."""
    A = _racemic(symops)
    B = _racemic(symops, swap=True, shift=(0.3, -1.1, 2.0))
    result = compare(A, B, n=8, allow_inversion=False)

    assert result.status == "full" and result.rmsd_n < 1e-6
    _assert_overlay_is_exact(A, B, result, 8)


def test_no_inversion_still_rejects_an_enantiomorph():
    """Neither crystal has an improper symmetry, so the mirror image must not match."""
    cell = _cell(_TRICLINIC)
    A = Structure([_mol(_CHIRAL)], cell, "hand+")
    B = Structure([_mol(-_CHIRAL)], cell, "hand-")

    mirrored = compare(A, B, n=8, allow_inversion=True)
    assert mirrored.inverted and mirrored.rmsd_n < 1e-6
    rejected = compare(A, B, n=8, allow_inversion=False)
    assert rejected.status != "full" or rejected.rmsd_n > 0.1
    assert not rejected.inverted
    assert rejected.rmsd_capped > 0.1
    tighter = compare(A, B, n=8, allow_inversion=False, mol_rmsd_tol=0.1)
    assert tighter.n_matched == 0 and tighter.rmsd_1 > 0.1


def test_no_inversion_uses_the_symmetry_of_a_when_b_has_none():
    """n = 1 against an enantiopure B of the other hand: A's shell around its mirror-image molecule
    is the proper match, and the result must name that molecule and map B onto it."""
    A = _racemic()
    B = Structure([_mol(-_CHIRAL)], _cell(_TRICLINIC), "hand-")
    result = compare(A, B, n=1, allow_inversion=False)

    assert result.rmsd_n < 1e-6 and result.central_a == 1
    _assert_overlay_is_exact(A, B, result, 1)


def test_no_inversion_keeps_both_hands_of_a_cluster():
    """No lattice, no symmetry to fold: the dedup itself must keep one molecule per hand."""
    from oxtalign.matching.candidates import unique_conformers
    mols = [_mol(_CHIRAL), _mol(-_CHIRAL + 9.0), _mol(_CHIRAL + 20.0), _mol(-_CHIRAL - 15.0)]
    planar = [_mol(_CHIRAL * [1, 1, 0]), _mol(-_CHIRAL * [1, 1, 0] + 7.0)]

    assert unique_conformers(mols, range(4)) == [0]
    assert unique_conformers(mols, range(4), hands=True) == [0, 1]
    assert unique_conformers(planar, range(2), hands=True) == [0]      # achiral: one hand


# --- bond-preserving atom correspondence (topology=) ------------------------------------------------

def _graph_mol(elements, coords, bonds, key="MOL"):
    return Molecule(tuple(elements), np.asarray(coords, dtype=float),
                    tuple(f"A{i}" for i in range(len(elements))), tuple(bonds), key)


def _ring(n=6, radius=1.4):
    ang = 2 * np.pi * np.arange(n) / n
    return np.column_stack((radius * np.cos(ang), radius * np.sin(ang), np.zeros(n)))


_RING_BONDS = [(i, (i + 1) % 6) for i in range(6)]
# a substituted benzene: X on atom 0, so the ortho (1, 5) and meta (2, 4) atoms form two classes
_TOLUENE_EL = ["C"] * 6 + ["N"]
_TOLUENE_XYZ = np.vstack([_ring(), [[2.9, 0.0, 0.0]]])
_TOLUENE_BONDS = _RING_BONDS + [(0, 6)]


def test_topology_colours_are_canonical_and_separate_isomers():
    from oxtalign.matching.topology import bond_topology
    para = _graph_mol(["C"] * 6 + ["N", "O"], np.zeros((8, 3)), _RING_BONDS + [(0, 6), (3, 7)])
    ortho = _graph_mol(["C"] * 6 + ["N", "O"], np.zeros((8, 3)), _RING_BONDS + [(0, 6), (1, 7)])
    order = [3, 7, 0, 5, 6, 1, 4, 2]                       # the para isomer, atoms renumbered
    where = {old: new for new, old in enumerate(order)}
    renumbered = _graph_mol([para.elements[i] for i in order], np.zeros((8, 3)),
                            [(where[a], where[b]) for a, b in para.bonds])

    assert bond_topology(para).key == bond_topology(renumbered).key
    assert bond_topology(para).key != bond_topology(ortho).key
    assert len(bond_topology(para).groups) == 6                # C-N, C-O, two CH pairs, N, O


@pytest.mark.parametrize("seed", range(8))
def test_isomorphism_search_is_the_exhaustive_minimum(seed):
    """Against brute force over all atom permutations of a 7-atom molecule at random poses."""
    from itertools import permutations

    from oxtalign.matching.topology import bond_topology, min_rmsd_isomorphism
    rng = np.random.default_rng(seed)
    a = _graph_mol(_TOLUENE_EL, _TOLUENE_XYZ, _TOLUENE_BONDS)
    order = rng.permutation(7)
    where = {int(old): new for new, old in enumerate(order)}
    xb = (_TOLUENE_XYZ[order] + rng.normal(scale=0.4, size=(7, 3))) @ _rand_rot(seed).T * rng.choice([1, 0.2])
    b = _graph_mol([_TOLUENE_EL[i] for i in order], xb, [(where[i], where[j]) for i, j in _TOLUENE_BONDS])
    ta, tb = bond_topology(a), bond_topology(b)
    edges = {frozenset(e) for e in b.bonds}
    best = min(
        float(np.sqrt(((a.coords - xb[list(p)]) ** 2).sum() / 7))
        for p in permutations(range(7))
        if all(a.elements[i] == b.elements[p[i]] for i in range(7))
        and all(frozenset((p[i], p[j])) in edges for i, j in a.bonds))
    perm, r = min_rmsd_isomorphism(a.coords, xb, ta, tb, np.inf)

    assert r == pytest.approx(best, abs=1e-9)
    assert all(frozenset((int(perm[i]), int(perm[j]))) in edges for i, j in a.bonds)
    assert min_rmsd_isomorphism(a.coords, xb, ta, tb, 0.5 * best) == (None, np.inf)   # none within the limit


def test_correspondence_that_breaks_bonds_is_not_reported():
    """B is A with its two meta atoms' positions exchanged: pairing atoms by position overlays them
    exactly but maps the ortho-meta bonds onto non-bonds; every isomorphism leaves two atoms 2.4 A off."""
    xyz = _TOLUENE_XYZ.copy()
    xyz[[2, 4]] = xyz[[4, 2]]
    A = Structure([_graph_mol(_TOLUENE_EL, _TOLUENE_XYZ, _TOLUENE_BONDS)], None, "a")
    B = Structure([_graph_mol(_TOLUENE_EL, xyz, _TOLUENE_BONDS)], None, "b")

    loose = compare(A, B, n=1, mol_rmsd_tol=2.0, topology="ignore")
    assert loose.rmsd_n < 1e-6 and loose.bond_preserving is None
    for mode in ("auto", "strict"):
        kept = compare(A, B, n=1, mol_rmsd_tol=2.0, topology=mode)
        assert kept.n_matched == 1 and kept.rmsd_n > 1.0 and kept.rmsd_1 > 1.0
        assert kept.bond_preserving is True and kept.graphs_differ == 0
        assert compare(A, B, n=1, topology=mode).n_matched == 0     # beyond the default 1 A


def test_constitutional_isomers_match_only_geometrically():
    """Linkage isomers (same formula, same shape, X-N-O against X-O-N): v1.0 overlays them; "auto"
    still does but says the graphs differ; "strict" refuses."""
    chain = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.2, 1.3, 0.0], [3.6, 1.4, 0.3], [4.3, 2.6, 0.5]])
    shifts = [np.array(v, dtype=float) for v in ((0, 0, 0), (0, 0, 4), (0, 4, 0), (6, 0, 0))]
    bonds = [(0, 1), (1, 2), (2, 3), (3, 4)]
    nitro = Structure([_graph_mol("CCCNO", chain + v, bonds) for v in shifts], None, "nitro")
    nitrito = Structure([_graph_mol("CCCON", chain + v + 0.01, bonds) for v in shifts], None, "nitrito")

    assert compare(nitro, nitrito, n=4, topology="ignore").status == "full"
    auto = compare(nitro, nitrito, n=4)
    assert auto.status == "full" and auto.bond_preserving is False and auto.graphs_differ == 4
    strict = compare(nitro, nitrito, n=4, topology="strict")
    assert strict.status == "failed" and "bond graph" in strict.message
    same = compare(nitro, nitro, n=4, topology="strict")
    assert same.status == "full" and same.bond_preserving is True


def test_topology_rejects_unknown_mode():
    s = _opaque_single_molecule(["C"] * 4, "X")
    with pytest.raises(ValueError):
        compare(s, s, n=1, topology="loose")


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_shell_size_must_be_a_positive_integer(size):
    s = _opaque_single_molecule(["C"] * 4, "X")
    with pytest.raises(ValueError, match="positive integer"):
        compare(s, s, n=size)


# --- capped whole-shell score ----------------------------------------------------------------------

def test_capped_rmsd_counts_unmatched_molecules_at_the_tolerance():
    chain = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.2, 1.3, 0.0], [3.6, 1.4, 0.3], [4.3, 2.6, 0.5]])
    shifts = [np.array(v, dtype=float) for v in ((0, 0, 0), (0, 0, 4), (0, 4, 0), (6, 0, 0))]
    bonds = [(0, 1), (1, 2), (2, 3), (3, 4)]
    A = Structure([_graph_mol("CCCNO", chain + v, bonds) for v in shifts], None, "a")
    B = Structure([_graph_mol("CCCNO", chain + v, bonds) for v in shifts[:2]], None, "b")

    same = compare(A, A, n=4)
    assert same.rmsd_capped == pytest.approx(0.0, abs=1e-9)
    perturbed = Structure([_graph_mol("CCCNO", chain * (1 + 1e-9) + v, bonds) for v in shifts], None, "p")
    almost_same = compare(A, perturbed, n=4)
    assert 0 < almost_same.rmsd_n < 1e-8
    assert almost_same.rmsd_capped == pytest.approx(almost_same.rmsd_n, rel=1e-6, abs=0)
    half = compare(A, B, n=4)
    assert half.n_matched == 2 and half.rmsd_n < 1e-6
    assert half.rmsd_capped == pytest.approx(np.sqrt(0.5))           # two of four molecules at the cap
    assert compare(A, B, n=4, mol_rmsd_tol=0.5).rmsd_capped == pytest.approx(0.5 * np.sqrt(0.5))
    short = compare(A, A, n=8)                                       # only 4 molecules exist
    assert short.n_matched == 4 and short.rmsd_capped == pytest.approx(np.sqrt(0.5))
    other = Structure([_graph_mol("CCCNS", chain, bonds, key="OTHER")], None, "c")
    assert compare(A, other, n=4).rmsd_capped == 1.0


# --- symmetric comparison --------------------------------------------------------------------------

def test_symmetric_keeps_the_better_direction_and_still_maps_b_onto_a():
    """B is four scattered molecules of the cluster A: A's own 4-molecule shell holds only two of
    them, while B's whole shell lies inside A. The B-anchored direction is the better one, and its
    transform must come back as B -> A."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(5)
    sites = rng.uniform(-9, 9, size=(40, 3))
    sites = sites[np.argsort(np.linalg.norm(sites, axis=1))]
    keep = [0]
    for i in range(1, len(sites)):
        if np.linalg.norm(sites[keep] - sites[i], axis=1).min() > 4.5:
            keep.append(i)
    sites = sites[keep][:9]
    A = Structure([_mol(_CHIRAL + v) for v in sites], None, "big")
    R, t = _rand_rot(11), np.array([4.0, -2.0, 7.5])
    B = Structure([_mol((_CHIRAL + v) @ R.T + t) for v in sites[[0, 5, 6, 7]]], None, "small")

    forward = compare(A, B, n=4)
    backward = compare(B, A, n=4)
    assert backward.n_matched == 4 and backward.rmsd_n < 1e-6
    both = compare(A, B, n=4, symmetric=True)
    assert both.n_matched == 4 and both.rmsd_n < 1e-6
    assert forward.n_matched < 4 and forward.anchor == "a" and both.anchor == "b"
    T = both.transform
    mapped = np.vstack([m.coords for m in B.molecules]) @ T[:3, :3].T + T[:3, 3]
    assert cKDTree(np.vstack([m.coords for m in A.molecules])).query(mapped)[0].max() < 1e-6
    assert both.central_b == backward.central_a and both.central_a == 0
    assert both.rmsd_capped == pytest.approx(0.0, abs=1e-6) and forward.rmsd_capped > 0.5
    assert compare(A, B, n=4, symmetric=True).rmsd_n == compare(A, B, n=4, symmetric=True).rmsd_n


def test_last_bit_noise_does_not_change_the_result(pred):
    """Symmetry-equivalent centrals, shell neighbours and overlays tie to round-off; the tie-breaks
    must not let 1e-12 A of noise pick a different one."""
    s = load(str(pred / "CAPRYL_seed0_sample_0.cif"))
    other = load(str(pred / "CAPRYL_seed1_sample_0.cif"))
    rng = np.random.default_rng(0)
    exact = compare(s, other, n=15)
    for _ in range(3):
        noisy = Structure([Molecule(m.elements, m.coords + rng.normal(scale=1e-12, size=m.coords.shape),
                                    m.labels, m.bonds, m.species_key) for m in s.molecules], s.cell, s.source)
        r = compare(noisy, other, n=15)
        assert r.n_matched == exact.n_matched and r.inverted == exact.inverted
        assert r.rmsd_n == pytest.approx(exact.rmsd_n, abs=1e-8, nan_ok=True)


def test_tie_between_equal_overlays_keeps_the_first():
    from oxtalign.matching.refine import better
    from oxtalign.model import ComparisonResult
    first = ComparisonResult(0.5, 15, 15, "")
    assert not better(ComparisonResult(0.5 - 1e-13, 15, 15, ""), first)
    assert better(ComparisonResult(0.4, 15, 15, ""), first)
    assert better(ComparisonResult(0.9, 15, 16, ""), first)


# --- the fast paths reproduce the plain ones exactly --------------------------------------------------

def _random_crystal(seed, n_mol=3, n_atoms=7, symmetric=False) -> Structure:
    """A triclinic P1 cell with a few randomly placed copies of one molecule."""
    rng = np.random.default_rng(seed)
    orth = np.array(_TRICLINIC).T * rng.uniform(0.8, 1.6, size=3)
    cell = _cell(orth)
    if symmetric:      # a para-disubstituted ring: classes of 4, 2 and 2 atoms, 96 orderings
        shape = np.vstack([_ring(), [[2.9, 0.0, 0.0], [-2.9, 0.0, 0.0]]])
        elements, bonds = ["C"] * 6 + ["N", "N"], _RING_BONDS + [(0, 6), (3, 7)]
    else:
        shape = np.cumsum(rng.normal(scale=0.9, size=(n_atoms, 3)), axis=0)
        elements, bonds = ["C", "N", "O", "S"] * 2, None
        elements = (elements * n_atoms)[:n_atoms]
        bonds = [(i, i + 1) for i in range(n_atoms - 1)]
    mols = []
    for _ in range(n_mol):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        centre = rng.uniform(0.0, 1.0, size=3) @ cell.lattice_vectors
        coords = (shape - shape.mean(axis=0)) @ (q * np.sign(np.linalg.det(q))).T + centre
        coords = coords + rng.normal(scale=0.02, size=coords.shape)
        order = rng.permutation(len(bonds))                # symmetry copies list bonds in any order
        mols.append(_graph_mol(elements, coords, [bonds[i] for i in order]))
    return Structure(mols, cell, f"random{seed}")


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n", [4, 15, 30])
def test_shell_is_the_contact_ranking_of_the_whole_image_table(seed, n):
    """nearest_shell_images looks at a few cells; the answer is the ranking of every image."""
    from scipy.spatial.distance import cdist

    from oxtalign.cluster import molecule_images, nearest_shell_images
    s = _random_crystal(seed, n_mol=1 + seed % 4)
    for central in range(len(s.molecules)):
        _, base, offsets = molecule_images(s, n)
        own = s.molecules[central].coords
        ranked = sorted(
            (round(float(cdist(s.molecules[b].coords + off, own).min()), 6),
             not (b == central and not off.any()), i)
            for i, (b, off) in enumerate(zip(base.tolist(), offsets, strict=True)))[:n]
        shell = nearest_shell_images(s, central, n)
        assert [b for b, _ in shell] == [int(base[i]) for _, _, i in ranked]
        assert all(np.array_equal(off, offsets[i]) for (_, off), (_, _, i) in zip(shell, ranked, strict=True))


@pytest.mark.parametrize("symmetric", [False, True])
def test_batched_central_seeds_are_the_serial_ones(symmetric):
    """Both chiralities seeded in one stacked ICP give exactly the one-trajectory-at-a-time seeds,
    whether a B molecule is stacked alone or with every other B molecule that shares its plan."""
    from oxtalign.matching.plans import Plans
    from oxtalign.matching.seeding import serial_central_seeds, stackable, stacked_central_seeds
    A = _random_crystal(11, symmetric=symmetric)
    B = _random_crystal(12, symmetric=symmetric)
    plans = Plans(A, B, "auto")
    everyone = list(range(len(B.molecules)))
    assert len(everyone) > 1
    for ia in range(len(A.molecules)):
        assert all(stackable(plans, ia, ib) for ib in everyone)
        assert len({id(plans.get(ia, ib)) for ib in everyone}) == 1
        together = stacked_central_seeds(plans, ia, everyone, (False, True), 6, 16, 1.0)
        for ib in everyone:
            (batched,) = stacked_central_seeds(plans, ia, [ib], (False, True), 6, 16, 1.0)
            for invert in (False, True):
                serial = serial_central_seeds(plans, ia, ib, invert, 6, 16, 1.0)
                assert len(serial) == len(batched[invert]) == len(together[ib][invert]) > 0
                for (R, t, r), (R2, t2, r2), (R3, t3, r3) in zip(serial, batched[invert],
                                                                 together[ib][invert], strict=True):
                    assert np.array_equal(R, R2) and np.array_equal(t, t2) and r == r2
                    assert np.array_equal(R, R3) and np.array_equal(t, t3) and r == r3


def test_copies_with_reordered_bonds_share_one_topology():
    from oxtalign.matching.plans import Plans
    from oxtalign.matching.topology import topology_of
    A = _random_crystal(5, n_mol=4)
    B = _random_crystal(5, n_mol=4)
    assert len({m.bonds for m in A.molecules}) > 1
    assert len({id(topology_of(A, i)) for i in range(4)}) == 1
    plans = Plans(A, B, "auto")
    assert len({id(plans.get(i, j)) for i in range(4) for j in range(4)}) == 1


def test_anchor_search_on_lists_is_the_array_search():
    from oxtalign.matching.isometry import anchor_atoms, anchor_quads, anchor_quads_plain
    rng = np.random.default_rng(2)
    ring = np.vstack([_ring(), _ring(radius=2.8)])
    lab = np.array([0] * 6 + [1] * 6)
    for delta in (0.3, 0.6):
        for _ in range(5):
            order = rng.permutation(12)
            xb, lab_b = ring[order] + rng.normal(scale=0.05, size=(12, 3)), lab[order]
            anchors = anchor_atoms(ring, lab)
            qa = ring[anchors]
            da = np.linalg.norm(qa[:, None, :] - qa[None, :, :], axis=2)
            db = np.linalg.norm(xb[:, None, :] - xb[None, :, :], axis=2)
            want = lab[anchors]
            plain = anchor_quads_plain(db.tolist(), [np.flatnonzero(lab_b == w).tolist() for w in want],
                                        da.tolist(), delta)
            arrays = anchor_quads(db, lab_b, want, da, delta)
            assert plain[1] == arrays[1] and len(plain[0]) > 0
            assert plain[0] == [tuple(int(j) for j in quad) for quad in arrays[0]]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("allow_inversion", [True, False])
def test_neighbourhood_selection_equals_the_full_image_table(seed, allow_inversion, monkeypatch):
    """Refining from a pairing's neighbourhood of B's images selects what the whole table would."""
    import oxtalign.matching.refine as refine
    A = _random_crystal(20 + seed, symmetric=seed % 2 == 0)
    rng = np.random.default_rng(seed)
    B = Structure([Molecule(m.elements, m.coords + rng.normal(scale=0.05, size=m.coords.shape),
                            m.labels, m.bonds, m.species_key) for m in A.molecules], A.cell, "moved")
    fast = compare(A, B, n=15, allow_inversion=allow_inversion)
    monkeypatch.setattr(refine, "NEAR_BAND", 1e30)      # every selection falls back to the table
    for s in (A, B):
        s.cache.clear()
    full = compare(A, B, n=15, allow_inversion=allow_inversion)
    assert fast.n_matched == full.n_matched == 15
    assert fast.rmsd_n == full.rmsd_n and fast.rmsd_capped == full.rmsd_capped
    assert np.array_equal(fast.transform, full.transform)


def _jostled(A: Structure, seed: int, scale: float) -> Structure:
    """Every molecule of A moved rigidly on its own (a generated / relaxed structure)."""
    rng = np.random.default_rng(seed)
    mols = []
    for m in A.molecules:
        centre = m.coords.mean(axis=0)
        turn = _turn(rng.normal(size=3), rng.normal(scale=12.0 * scale))
        moved = (m.coords - centre) @ turn.T + centre + rng.normal(scale=scale, size=3)
        mols.append(Molecule(m.elements, moved, m.labels, m.bonds, m.species_key))
    return Structure(mols, A.cell, "jostled")


def test_large_multispecies_shell_agrees_with_dense_centroid_search(monkeypatch):
    import oxtalign.matching.assignment as assignment
    import oxtalign.matching.images as images
    A = _random_crystal(144)
    A.molecules[0].species_key = "OTHER"
    B = _jostled(A, 4, 0.45)
    fast = compare(A, B, n=80)
    monkeypatch.setattr(images, "_TREE_SCREEN_PAIRS", np.inf)
    monkeypatch.setattr(assignment, "_DENSE_CENTROID_PAIRS", np.inf)
    dense = compare(A, B, n=80)
    assert fast.n_matched == dense.n_matched > 0
    assert fast.rmsd_n == dense.rmsd_n and fast.rmsd_capped == dense.rmsd_capped
    assert np.array_equal(fast.transform, dense.transform)


@pytest.mark.parametrize("seed", [0, 2, 4, 5, 6, 7])
@pytest.mark.parametrize("allow_inversion", [True, False])
def test_memoised_refinement_chain_is_the_plain_one(seed, allow_inversion, monkeypatch):
    """Every assignment the refinements read from the per-context memo, or derive from the one made
    at the same pose for a wider tolerance, is the one assign_shell computes there; and the
    comparison is the one made without any memo."""
    import oxtalign.matching.refine as refine
    from oxtalign.matching.assignment import assign_shell
    Context = refine.RefinementContext
    A = _random_crystal(40 + seed, n_mol=2 + seed % 3, symmetric=seed % 2 == 0)
    B = _jostled(A, seed, 0.75)                             # an incomplete match: the rescue runs
    served = {"derived": 0, "repeated": 0}
    plain_assign, narrowed = Context.assign, refine.narrowed

    def counted(clean, step):
        served["derived"] += 1
        return narrowed(clean, step)

    def checked(self, R, t, step, ahead=0.0):
        entry = self.poses.get(R.tobytes() + t.tobytes())
        served["repeated"] += entry is not None and step in entry[0]
        found = plain_assign(self, R, t, step, ahead)
        direct = assign_shell(self.env, self.mismatch, R, t, step)
        assert found[0] == direct[0] and found[3:] == direct[3:]
        for got, want in zip(found[1:3], direct[1:3], strict=True):
            assert (got is None and want is None) or np.array_equal(got, want)
        return found

    kw = dict(n=15, allow_inversion=allow_inversion)
    monkeypatch.setattr(Context, "assign", checked)
    monkeypatch.setattr(refine, "narrowed", counted)
    memoised = compare(A, B, **kw)
    assert served["derived"] > 0 and served["repeated"] > 0

    class Forgetful(dict):                                  # a memo that never remembers
        def __setitem__(self, key, value):
            pass

    def unmemoised(self, R, t, step, ahead=0.0):
        return assign_shell(self.env, self.mismatch, R, t, step)

    def fresh(self, env, mismatch):
        self.env, self.mismatch = env, mismatch
        self.poses, self.fits, self.climbs = Forgetful(), Forgetful(), Forgetful()

    monkeypatch.setattr(Context, "assign", unmemoised)
    monkeypatch.setattr(Context, "__init__", fresh)
    for s in (A, B):
        s.cache.clear()
    plain = compare(A, B, **kw)
    assert memoised.n_matched == plain.n_matched and memoised.status == plain.status
    assert memoised.rmsd_n == plain.rmsd_n and memoised.rmsd_capped == plain.rmsd_capped
    assert np.array_equal(memoised.transform, plain.transform)


def test_stacked_isometry_maps_are_the_one_at_a_time_ones():
    from oxtalign.matching.isometry import anchor_atoms, isometry_maps, isometry_maps_many
    rng = np.random.default_rng(7)
    shapes = [(np.vstack([_ring(), _ring(radius=2.8)]), np.array([0] * 6 + [1] * 6)),     # D6h: many maps
              (np.vstack([_ring(), [[2.9, 0.0, 0.0], [-2.9, 0.0, 0.3]]]), np.array([0] * 6 + [1, 1])),
              (np.cumsum(rng.normal(scale=0.9, size=(70, 3)), axis=0), np.arange(70) % 3)]  # array search
    for xa, lab in shapes:
        anchors = anchor_atoms(xa, lab)
        others = []
        for k in range(7):
            order = rng.permutation(len(xa)) if k % 2 else np.arange(len(xa))
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            noise = rng.normal(scale=0.02 + 0.03 * (k % 3), size=xa.shape)
            others.append(((xa[order] + noise[order]) @ q.T + rng.normal(size=3), lab[order]))
        others.append((others[0][0], (lab + 1) % 3))                                       # other elements
        together = isometry_maps_many(xa, lab, anchors, others)
        found = 0
        for (xb, lab_b), stacked in zip(others, together, strict=True):
            alone = isometry_maps(xa, lab, anchors, xb, lab_b)
            assert len(alone) == len(stacked)
            found += len(alone)
            for pair, pair2 in zip(alone, stacked, strict=True):
                for (R, t, r), (R2, t2, r2) in zip(pair, pair2, strict=True):
                    assert np.array_equal(R, R2) and np.array_equal(t, t2) and r == r2
        assert found >= len(others) - 1


def test_pinned_colour_memo_does_not_change_the_isomorphism():
    from oxtalign.matching.topology import bond_topology, min_rmsd_isomorphism
    rng = np.random.default_rng(3)
    shape = np.vstack([_ring(), _ring(radius=2.8)])
    mol = _graph_mol(["C"] * 12, shape, _RING_BONDS + [(i, i + 6) for i in range(6)]
                     + [(6 + i, 6 + (i + 1) % 6) for i in range(6)])
    topo = bond_topology(mol)
    pins = {}
    for k in range(40):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        xb = shape @ (0.9 * np.eye(3) + 0.1 * q).T + rng.normal(scale=0.3, size=shape.shape)
        limit = np.inf if k % 2 else 1.5
        plain = min_rmsd_isomorphism(shape, xb, topo, topo, limit)
        memo = min_rmsd_isomorphism(shape, xb, topo, topo, limit, pins=pins)
        assert plain[1] == memo[1]
        assert (plain[0] is None and memo[0] is None) or np.array_equal(plain[0], memo[0])
    assert pins


# --- molecules displaced independently (generated / relaxed structures): the planted match ----------

def _turn(axis, degrees):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    th = np.radians(degrees)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _displaced(variant, scale=2.0) -> Structure:
    """The racemic P-1 crystal as a P1 cell, each of its two molecules moved rigidly on its own."""
    cell = _cell(_TRICLINIC)
    moves = [([1, 2, 0.5 + variant], 9 * scale, np.array([0.25, -0.2, 0.15]) * scale),
             ([-1, 0.4 * variant, 2], -11 * scale, np.array([-0.2, 0.3, -0.25 + 0.1 * variant]) * scale)]
    mols = [_CHIRAL, -_CHIRAL + cell.lattice_vectors.sum(axis=0)]
    return Structure([_mol((c - c.mean(axis=0)) @ _turn(axis, deg).T + c.mean(axis=0) + shift)
                      for c, (axis, deg, shift) in zip(mols, moves, strict=True)], cell, "displaced")


def _planted_count(A, B, n, tol=1.0):
    """Most molecules within ``tol`` over A's anchors, from the known correspondence (trimmed fit)."""
    from oxtalign.align import kabsch
    from oxtalign.cluster import nearest_shell_images
    best = 0
    for k in range(len(A.molecules)):
        images = nearest_shell_images(A, k, n)
        Q = [A.molecules[b].coords + off for b, off in images]
        P = [B.molecules[b].coords + off for b, off in images]          # same lattice on both sides
        for start in (list(range(len(P))), [0]):
            for _ in range(30):
                if not start:
                    break
                R, t = kabsch(np.concatenate([P[i] for i in start]), np.concatenate([Q[i] for i in start]))
                inside = [i for i, (p, q) in enumerate(zip(P, Q, strict=True))
                          if np.sqrt(((p @ R.T + t - q) ** 2).sum(axis=1).mean()) < tol]
                best = max(best, len(inside))
                if inside == start:
                    break
                start = inside
    return best


@pytest.mark.parametrize("variant", range(3))
def test_independently_displaced_molecules_reach_the_planted_match(variant):
    """Every molecule moved on its own: the best overlay does not put B's central molecule exactly on
    A's, and which of B's (now inequivalent) molecules is central matters. The search must still find
    as many molecules as the known correspondence does, with inversion allowed or not."""
    A, B = _racemic(), _displaced(variant)
    planted = _planted_count(A, B, 12)
    assert planted >= 11
    allowed = compare(A, B, n=12, search="exhaustive")
    proper = compare(A, B, n=12, allow_inversion=False, search="exhaustive")
    assert allowed.n_matched >= planted and proper.n_matched >= planted
    assert (allowed.n_matched, -allowed.rmsd_n) >= (proper.n_matched, -proper.rmsd_n - 1e-9)
    assert not proper.inverted
    assert np.linalg.det(proper.transform[:3, :3]) == pytest.approx(1.0)


def test_sites_are_one_per_distinct_environment():
    from oxtalign.matching.candidates import distinct_sites
    assert distinct_sites(_racemic(), "MOL") == [0]                # mirror images of one another: one site
    assert distinct_sites(_racemic(symops=("x,y,z", "-x,-y,-z")), "MOL") == [0]
    # two molecules per cell always form a centrosymmetric centroid pattern; the atoms tell them apart
    assert sorted(distinct_sites(_displaced(0, scale=0.2), "MOL")) == [0, 1]
    cluster = Structure(_racemic().molecules, None, "cluster")
    assert distinct_sites(cluster, "MOL") == []


def test_independent_inversion_centres_are_distinct_sites():
    from oxtalign.matching.candidates import distinct_sites
    cell = _cell(_TRICLINIC, ("x,y,z", "-x,-y,-z"))

    def atom(element, frac):
        return Molecule((element,), cell.frac_to_cart([frac]), (element,), (), element)

    # Each C is fixed by inversion. Only the first one has nearby O neighbours.
    crystal = Structure([atom("C", [0, 0, 0]), atom("C", [.5, .5, .5]),
                         atom("O", [.1, .1, .1]), atom("O", [.9, .9, .9])], cell, "special")
    assert sorted(distinct_sites(crystal, "C")) == [0, 1]


def test_refinement_reports_the_best_pose_it_visited():
    """The trimmed iteration is not monotone; a pose on the way that matched more molecules than
    the fixed point is the answer."""
    A, B = _racemic(), _displaced(0)
    for schedule in ((), (1.5,)):
        r = compare(A, B, n=12, refine_schedule=schedule)
        assert r.n_matched == len(r.per_molecule_rmsd) and max(r.per_molecule_rmsd) < 1.0
        assert r.rmsd_n == pytest.approx(np.sqrt(np.mean(np.square(r.per_molecule_rmsd))))


def test_no_inversion_defers_the_symmetry_search_of_a_p1_cell(monkeypatch):
    """Two P1 cells, proper overlay wins: the geometric symmetry search is never run."""
    import oxtalign.matching.symmetry as symmetry
    calls = []
    original = symmetry.find_improper
    monkeypatch.setattr(symmetry, "find_improper",
                        lambda *a, **k: calls.append(1) or original(*a, **k))
    A = _racemic()
    B = _racemic(shift=(0.3, -1.1, 2.0))
    assert compare(A, B, n=8, allow_inversion=False).rmsd_n < 1e-6 and not calls
    swapped = _racemic(swap=True, shift=(0.3, -1.1, 2.0))     # now only an inverted overlay fits
    result = compare(A, swapped, n=8, allow_inversion=False)
    assert result.status == "full" and not result.inverted and calls


def test_search_tiers_agree_on_a_complete_match_and_reject_unknown_modes(exp):
    """The standard tier may stop at the first good complete match: same count as exhaustive, RMSD
    within the stop threshold's reach of it; an unknown tier is refused."""
    a, b = str(exp / "HOLSUX" / "HOLSUX.cif"), str(exp / "HOLSUX" / "HOLSUX01.cif")
    full, std = compare(a, b, search="exhaustive"), compare(a, b)
    assert std.status == full.status and std.n_matched == full.n_matched
    assert full.rmsd_n - 1e-9 <= std.rmsd_n <= max(full.rmsd_n, 0.1) + 1e-9
    for mode in ("quick", "fast"):
        with pytest.raises(ValueError, match="search must be"):
            compare(a, b, search=mode)



def test_standard_is_the_default_search_and_keeps_a_complete_match(exp):
    """search="standard" stops at a settled complete match at or below 0.1 x the tolerance: the same
    count as the exhaustive search, and an RMSD no further above it than that threshold reaches."""
    a, b = str(exp / "HOLSUX" / "HOLSUX.cif"), str(exp / "HOLSUX" / "HOLSUX01.cif")
    default, standard = compare(a, b), compare(a, b, search="standard")
    full = compare(a, b, search="exhaustive")
    assert (default.n_matched, default.rmsd_n, default.status) == (standard.n_matched, standard.rmsd_n,
                                                                   standard.status)
    assert np.array_equal(default.transform, standard.transform)
    assert standard.status == full.status == "full"
    assert full.rmsd_n - 1e-9 <= standard.rmsd_n <= max(full.rmsd_n, 0.1) + 1e-9


@pytest.mark.parametrize("variant", range(3))
def test_standard_search_runs_the_first_pass_and_one_rescue_only(variant, monkeypatch):
    """The stages of the exhaustive tier -- the second pass over inequivalent sites, the neighbour
    anchors and the near-miss hill climb -- are never entered, and what standard reports is an overlay
    the exhaustive search also has: never more molecules, and sound on its own terms."""
    import oxtalign.matching.refine as refine
    import oxtalign.matching.search as search
    A, B = _racemic(), _displaced(variant)
    full = compare(A, B, n=12, search="exhaustive")

    def forbidden(*args, **kwargs):
        raise AssertionError("a stage of the exhaustive tier ran under search='standard'")

    for module, name in ((search, "distinct_sites"), (refine, "climb")):
        monkeypatch.setattr(module, name, forbidden)
    monkeypatch.setattr(search._Search, "anchor_on_neighbours", forbidden)
    standard = compare(A, B, n=12, search="standard")
    assert 0 < standard.n_matched <= full.n_matched
    assert standard.n_matched == len(standard.per_molecule_rmsd) and max(standard.per_molecule_rmsd) < 1.0
    self_match = compare(A, A, n=12, search="standard")
    assert self_match.status == "full" and self_match.rmsd_n < 1e-9


def test_exhaustive_reaches_a_shell_whose_central_molecule_fits_poorly(csd_families):
    """SUWMIG01/02: the only overlay of the full shell leaves the central molecule itself 0.85 A out,
    so no overlay of two molecules starts near it (every such seed sits at the 0.27 A central fit and
    matches 7 to 9 molecules). The exhaustive tier's centroid seeds place the shell by its centroids.
    The standard tier does not run them."""
    a, b = (str(csd_families / "SUWMIG" / f"SUWMIG{k}.cif") for k in ("01", "02"))
    A, B = load(a), load(b)
    full = compare(A, B, search="exhaustive")
    assert (full.n_matched, full.status) == (15, "full")
    assert 0.80 < full.rmsd_n < 0.90
    assert full.rmsd_1 is not None
    again = compare(A, B, search="exhaustive")
    assert (again.n_matched, again.rmsd_n) == (full.n_matched, full.rmsd_n)
    assert compare(B, A, search="exhaustive").n_matched == 15
    assert compare(A, B).n_matched < 15


def test_contact_shell_reaches_past_density_estimate():
    """An anisotropic cell: the 30 closest copies lie on one line, the next parallel line 61 A away,
    so the shell must reach further along the short axis than the cell's density suggests."""
    from oxtalign.cluster import nearest_shell_images

    lattice = np.diag([4.0, 61.0, 61.0])
    cell = UnitCell(4, 61, 61, 90, 90, 90, ["x,y,z"], lattice, np.linalg.inv(lattice))
    crystal = Structure([Molecule(("C",), np.zeros((1, 3)), ("C1",), (), "C1")], cell, "anisotropic")
    offsets = np.array([offset for _, offset in nearest_shell_images(crystal, 0, 31)])
    assert np.all(offsets[:, 1:] == 0)
    np.testing.assert_array_equal(np.sort(offsets[:, 0]), np.arange(-60, 61, 4))
    assert compare(crystal, crystal, n=31).n_matched == 31
