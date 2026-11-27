"""Explicit bond lists for periodic inputs, and reference-guided assembly of structures whose molecules
were pushed into bonding contact (deformed or predicted crystals)."""
from collections import Counter

import numpy as np
import pytest

from oxtalign import compare, from_arrays, load
from oxtalign.assemble import composition

CELL = 10.0
# Heavy atoms of ethanol: C-C 1.52, C-O 1.43 A.
MOL_A = np.array([[1.0, 1.0, 1.0], [2.52, 1.0, 1.0], [3.0, 2.35, 1.0]])
ELEMENTS = ["C", "C", "O"]


def _inverted_about(mol, point):
    return 2.0 * np.asarray(point) - mol


def _formulas(s):
    return Counter(m.formula() for m in s.molecules)


def _write_p1(path, coords, elements, bonds=None):
    """A P1 CIF of one cubic cell; coordinates are wrapped, bonds carry translation codes."""
    frac = np.asarray(coords) / CELL
    cell_index = np.floor(frac).astype(int)
    wrapped = frac - cell_index
    lines = ["data_t", *(f"_cell_length_{x} {CELL}" for x in "abc"),
             *(f"_cell_angle_{x} 90" for x in ("alpha", "beta", "gamma")),
             "loop_", "_symmetry_equiv_pos_as_xyz", "x,y,z",
             "loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x",
             "_atom_site_fract_y", "_atom_site_fract_z"]
    lines += [f"{e}{i + 1} {e} {f[0]:.6f} {f[1]:.6f} {f[2]:.6f}"
              for i, (e, f) in enumerate(zip(elements, wrapped, strict=True))]
    if bonds is not None:
        lines += ["loop_", "_geom_bond_atom_site_label_1", "_geom_bond_atom_site_label_2",
                  "_geom_bond_site_symmetry_1", "_geom_bond_site_symmetry_2"]
        for i, j in bonds:
            d = cell_index[j] - cell_index[i]
            lines.append(f"{elements[i]}{i + 1} {elements[j]}{j + 1} . 1_{5 + d[0]}{5 + d[1]}{5 + d[2]}")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _o_o_contact_pair():
    """Two ethanols whose O atoms are 1.6 A apart: bonded by covalent radii (O-O cutoff 1.72 A)."""
    b = _inverted_about(MOL_A, MOL_A[2] + [0.0, 0.8, 0.0])
    return np.vstack([MOL_A, b]), ELEMENTS * 2


BONDS = [(0, 1), (1, 2), (3, 4), (4, 5)]


@pytest.fixture
def reference(tmp_path):
    """The same two ethanols far apart: composition {C2O1: 1}."""
    far = np.vstack([MOL_A, _inverted_about(MOL_A, [5.0, 6.0, 6.0])])
    return load(_write_p1(tmp_path / "ref.cif", far, ELEMENTS * 2))


def test_contact_merges_molecules_by_default(tmp_path):
    coords, els = _o_o_contact_pair()
    s = load(_write_p1(tmp_path / "x.cif", coords, els))
    assert _formulas(s) == {"C4O2": 1} and s.assembly == "perceived"


def test_file_bonds_keep_molecules_apart_across_the_cell_boundary(tmp_path):
    coords, els = _o_o_contact_pair()
    coords = coords + [8.6, 0.0, 0.0]                  # molecule A now straddles x = 10 A
    path = _write_p1(tmp_path / "x.cif", coords, els, BONDS)
    s = load(path, bonds="file")
    assert _formulas(s) == {"C2O1": 2} and s.assembly == "explicit"
    for m in s.molecules:                              # whole: bonded atoms adjacent, not a cell apart
        lengths = sorted(np.linalg.norm(m.coords[i] - m.coords[j]) for i, j in m.bonds)
        assert lengths == pytest.approx([1.433, 1.52], abs=1e-3)
    assert _formulas(load(path)) == {"C4O2": 1}       # default still perceives


def test_file_bonds_follow_symmetry_operator_codes(tmp_path):
    """A molecule on an inversion centre: the C1-C1' bond exists only through operator 2."""
    head = ["data_t", *(f"_cell_length_{x} 10" for x in "abc"),
            *(f"_cell_angle_{x} 90" for x in ("alpha", "beta", "gamma")),
            "loop_", "_symmetry_equiv_pos_as_xyz", "x,y,z", "-x,-y,-z",
            "loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x",
            "_atom_site_fract_y", "_atom_site_fract_z", "C1 C 0.07 0 0", "O1 O 0.12 0.12 0",
            "loop_", "_geom_bond_atom_site_label_1", "_geom_bond_atom_site_label_2",
            "_geom_bond_site_symmetry_1", "_geom_bond_site_symmetry_2", "C1 O1 1_555 1_555"]
    split = tmp_path / "split.cif"
    split.write_text("\n".join(head) + "\n")
    joined = tmp_path / "joined.cif"
    joined.write_text("\n".join(head + ["C1 C1 1_555 2_555"]) + "\n")
    assert _formulas(load(str(split), bonds="file")) == {"C1O1": 2}
    assert _formulas(load(str(joined), bonds="file")) == {"C2O2": 1}
    assert _formulas(load(str(joined))) == {"C2O2": 1}


def test_file_bonds_resolve_atoms_of_different_elements_on_one_site(tmp_path):
    """A C/N-disordered site modelled as two full atoms: each bond goes to the atom of its element."""
    coords = np.array([[5.0, 5.0, 5.0], [5.0, 5.0, 5.0], [3.6, 5.0, 5.0], [6.6, 5.0, 5.0]])
    path = _write_p1(tmp_path / "x.cif", coords, ["C", "N", "O", "S"], bonds=[(0, 2), (1, 3)])
    assert _formulas(load(path, bonds="file")) == {"C1O1": 1, "N1S1": 1}


def test_file_bonds_require_a_bond_list(tmp_path):
    coords, els = _o_o_contact_pair()
    with pytest.raises(ValueError, match="no _geom_bond"):
        load(_write_p1(tmp_path / "x.cif", coords, els), bonds="file")


def test_from_arrays_bonds_with_a_cell():
    coords, els = _o_o_contact_pair()
    frac = coords / CELL
    cell = (CELL, CELL, CELL, 90, 90, 90)
    assert _formulas(from_arrays(els, frac, cell=cell)) == {"C4O2": 1}
    s = from_arrays(els, frac, cell=cell, bonds=BONDS)
    assert _formulas(s) == {"C2O1": 2} and s.assembly == "explicit"
    # wrapped coordinates: minimum image by default, or the translation spelled out
    wrapped = np.mod(frac + [0.86, 0, 0], 1.0)
    assert _formulas(from_arrays(els, wrapped, cell=cell, bonds=BONDS)) == {"C2O1": 2}
    explicit = [(0, 1, 1, 0, 0), (1, 2, 0, 0, 0), (3, 4, 0, 0, 0), (4, 5, 0, 0, 0)]
    shifted = from_arrays(els, wrapped, cell=cell, bonds=explicit)
    assert _formulas(shifted) == {"C2O1": 2}
    with pytest.raises(ValueError):
        from_arrays(els, frac, cell=cell, bonds=[(0, 9)])


def test_guided_assembly_splits_a_contact_the_reference_never_bonds(tmp_path, reference):
    coords, els = _o_o_contact_pair()
    path = _write_p1(tmp_path / "x.cif", coords, els)
    s = load(path, like=reference)
    assert _formulas(s) == {"C2O1": 2}
    assert s.assembly.startswith("guided by") and "element pairs bonded in it" in s.assembly
    r = compare(path, reference.source, n=1, reassemble=True)
    assert "a guided by" in r.message
    assert compare(reference.source, path, n=1).status == "failed"     # without the option: species gate


def test_guided_assembly_leaves_a_matching_structure_alone(reference):
    s = load(reference.source, like=reference)
    assert s.assembly == "perceived"


def test_interpenetrating_molecules_are_reported_not_hidden(tmp_path, reference):
    """A C...C contact shorter than the molecule's own C-C bond: no distance rule can separate it."""
    b = _inverted_about(MOL_A, MOL_A[0] + [0.0, 0.0, 0.7])          # C1...C1' = 1.4 A
    path = _write_p1(tmp_path / "x.cif", np.vstack([MOL_A, b]), ELEMENTS * 2)
    s = load(path, like=reference)
    assert _formulas(s) == {"C4O2": 1}
    assert s.assembly.endswith("reference composition not reproduced")


def test_composition_is_z_independent_and_hydrogen_blind():
    from oxtalign.model import Molecule
    m1 = Molecule(("C", "C", "H"), np.zeros((3, 3)), ("a", "b", "c"), ())
    m2 = Molecule(("O",), np.zeros((1, 3)), ("d",), ())
    assert composition([m1, m1, m2, m2]) == composition([m1, m2]) == Counter({"C2": 1, "O1": 1})


def test_mmcif_without_bond_table_is_perceived(tmp_path):
    rows = [f"HETATM {i + 1} {e} {e}{i + 1} . L01 . A 1 {x:.3f} {y:.3f} {z:.3f} 1.0"
            for i, (e, (x, y, z)) in enumerate(zip(ELEMENTS, MOL_A, strict=True))]
    text = "\n".join(["data_t", "loop_", "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol",
                      "_atom_site.label_atom_id", "_atom_site.label_alt_id", "_atom_site.label_comp_id",
                      "_atom_site.label_asym_id_x", "_atom_site.label_asym_id", "_atom_site.label_seq_id",
                      "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z",
                      "_atom_site.occupancy", *rows])
    path = tmp_path / "c.cif"
    path.write_text(text + "\n")
    s = load(str(path))
    assert _formulas(s) == {"C2O1": 1} and s.assembly == "perceived"


def test_score_predictions_reassemble_hook(tmp_path, reference):
    from oxtalign.batch import score_predictions
    pred_dir = tmp_path / "pred"
    pred_dir.mkdir()
    coords, els = _o_o_contact_pair()
    _write_p1(pred_dir / "REF_seed0.cif", coords, els)
    truth = {"REF": [reference.source]}
    plain = score_predictions(str(pred_dir), truth, n=1)
    assert "assembly" not in plain[0]
    rescued = score_predictions(str(pred_dir), truth, n=1, reassemble=True)
    assert rescued[0]["assembly"].startswith("guided by")


def test_deuterium_bonds_like_hydrogen():
    """D took the 1.50 A fallback radius: a D...O hydrogen bond (1.9 A) merged two D2O molecules."""
    water = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    second = water + [2.86, 0.0, 0.0]                         # O...D-O hydrogen bond, D...O 1.90 A
    s = from_arrays(["O", "D", "D"] * 2, np.vstack([water, second]), include_hydrogens=True)
    assert _formulas(s) == {"D2O1": 2}


def test_every_element_through_curium_has_a_covalent_radius():
    import gemmi

    from oxtalign.elements import COVALENT_RADII
    assert all(gemmi.Element(z).name in COVALENT_RADII for z in range(1, 97))
    assert COVALENT_RADII["Th"] == 2.06 and COVALENT_RADII["Pu"] == 1.87


def test_reassemble_returns_failed_when_nothing_assembles(tmp_path):
    """With reassemble=True an unassemblable pair is a failed result, not an exception."""
    bad = tmp_path / "net.cif"
    bad.write_text("\n".join([
        "data_net", "_cell_length_a 1.5", "_cell_length_b 1.5", "_cell_length_c 1.5",
        "_cell_angle_alpha 90", "_cell_angle_beta 90", "_cell_angle_gamma 90",
        "_symmetry_space_group_name_H-M 'P 1'", "loop_", "_symmetry_equiv_pos_as_xyz", "x,y,z",
        "loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x",
        "_atom_site_fract_y", "_atom_site_fract_z", "C1 C 0.0 0.0 0.0"]) + "\n")
    with pytest.raises(ValueError):
        compare(str(bad), str(bad), n=1)
    r = compare(str(bad), str(bad), n=1, reassemble=True)
    assert r.status == "failed" and r.n_matched == 0 and "could not assemble" in r.message


def test_one_way_bond_is_a_bond():
    """Perception can pass a bond lying exactly on its cutoff in one direction only (the two image
    distances differ in the last bit); the unwrap needs it in both."""
    from oxtalign.assemble import _both_ways, _unwrap
    src, dst = np.array([1, 1, 2]), np.array([0, 2, 1])            # 0 -> 1 is missing
    shift = np.array([[-1, 0, 0], [0, 0, -1], [0, 0, 1]])
    with pytest.raises(IndexError):
        _unwrap(3, src, dst, shift)
    src, dst, shift = _both_ways(src, dst, shift)
    assert sorted(zip(src.tolist(), dst.tolist(), map(tuple, shift.tolist()), strict=True)) == [
        (0, 1, (1, 0, 0)), (1, 0, (-1, 0, 0)), (1, 2, (0, 0, -1)), (2, 1, (0, 0, 1))]
    comp, image = _unwrap(3, src, dst, shift)
    assert comp.tolist() == [0, 0, 0] and image.tolist() == [[0, 0, 0], [1, 0, 0], [1, 0, -1]]
    same = _both_ways(src, dst, shift)                              # already symmetric: untouched
    assert same[0] is src and same[2] is shift


def test_guided_assembly_with_bonds_on_the_reference_cutoff():
    """A structure sharing the reference's coordinates puts the reference's longest bond of an
    element pair exactly on the guided cutoff; `load(like=)` raised IndexError on such inputs."""
    cell = (9.0, 10.0, 11.0, 80.0, 95.0, 105.0)
    orth = from_arrays(["C"], np.zeros((1, 3)), cell=cell).cell.orth
    inv = np.linalg.inv(orth)
    frac, els = [], []
    for i in range(27):                       # C-N pairs on a grid, turned by a golden-angle step
        centre = np.array([(i % 3) / 3 + 0.02, ((i // 3) % 3) / 3 + 0.01, (i // 9) / 3 + 0.03]) @ orth.T
        th, ph = 0.3 + 2.399963 * i, np.arccos(1 - 2 * ((i + 0.5) / 27))
        u = np.array([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)])
        for half, el in ((-0.7, "C"), (0.7, "N")):
            frac.append((centre + half * u) @ inv.T)
            els.append(el)
    reference = from_arrays(els, np.array(frac), cell=cell)
    extra = from_arrays([*els, "O"], np.vstack([frac, [[0.17, 0.17, 0.17]]]), cell=cell, like=reference)
    assert _formulas(extra)["O1"] == 1
    assert sum(m.n_atoms for m in extra.molecules) == len(els) + 1
