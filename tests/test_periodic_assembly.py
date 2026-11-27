"""The periodic-graph assembly must reproduce the tiled-supercell construction it replaced, exactly.

`_legacy_assemble_periodic` below is the earlier algorithm (tile a (2k+1)^3 supercell, perceive
bonds, keep the connected components centred in the reference cell, grow k until none touches the
outer ring), kept here only as an oracle. Downstream matching is order-sensitive, so molecule order,
atom order, bonds and coordinates must all agree.
"""
import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from oxtalign import from_arrays
from oxtalign.assemble import _assemble_periodic
from oxtalign.cell import _min_image_distances, _wrap01, expand_unit_cell, lattice_shifts, symop_matrices
from oxtalign.connectivity import perceive_bonds
from oxtalign.elements import covalent_radius, is_hydrogen
from oxtalign.io_cif import read
from oxtalign.model import UnitCell


def _legacy_assemble_periodic(elements, labels, frac, cell):
    el_cell, lab_cell, _, cart_cell = expand_unit_cell(elements, labels, frac, cell)
    radii_cell = np.array([covalent_radius(e) for e in el_cell])
    m = len(cart_cell)
    for k in range(2, 6):
        offsets = lattice_shifts(cell, k)
        coords = (cart_cell[None, :, :] + offsets[:, None, :]).reshape(-1, 3)
        rng = np.arange(-k, k + 1)
        shifts = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), axis=-1).reshape(-1, 3)
        base = np.tile(np.arange(m), len(shifts))
        mag = np.repeat(np.abs(shifts).max(axis=1), m)
        bonds = perceive_bonds(coords, None, radii=radii_cell[base])
        n = len(coords)
        adj = coo_matrix((np.ones(len(bonds)), (bonds[:, 0], bonds[:, 1])), shape=(n, n))
        _, comp = connected_components(adj, directed=False)
        ncomp = comp.max() + 1
        sums = np.zeros((ncomp, 3))
        np.add.at(sums, comp, coords)
        centroids = sums / np.bincount(comp, minlength=ncomp)[:, None]
        max_shift = np.zeros(ncomp)
        np.maximum.at(max_shift, comp, mag)
        central = np.flatnonzero(np.all(np.floor(cell.cart_to_frac(centroids) + 1e-6) == 0, axis=1))
        if np.any(max_shift[central] >= k):
            continue
        out = []
        for c in central:
            node_of = {int(base[nd]): nd for nd in np.flatnonzero(comp == c)}
            bases = sorted(node_of)
            crd = np.array([coords[node_of[b]] for b in bases])
            out.append((tuple(el_cell[b] for b in bases), tuple(lab_cell[b] for b in bases), crd))
        return out
    raise ValueError("could not assemble")


def _assert_same(new, old):
    assert len(new) == len(old)
    for m, (els, labs, crd) in zip(new, old, strict=True):
        assert m.elements == els and m.labels == labs
        np.testing.assert_array_equal(m.coords, crd)
        assert m.bonds == tuple((int(a), int(b)) for a, b in perceive_bonds(crd, list(els)))


def _heavy_input(path):
    raw = read(str(path))
    keep = [i for i, e in enumerate(raw.elements) if not is_hydrogen(e) and raw.occupancies[i] >= 0.5
            and "?" not in raw.labels[i]]
    return ([raw.elements[i] for i in keep], [raw.labels[i] for i in keep],
            raw.cell.cart_to_frac(raw.coords[keep]), raw.cell)


def _check_against_oracle(paths):
    for path in paths:
        args = _heavy_input(path)
        try:
            old = _legacy_assemble_periodic(*args)
        except ValueError:
            with pytest.raises(ValueError):
                _assemble_periodic(*args)
            continue
        _assert_same(_assemble_periodic(*args), old)


def test_matches_tiled_supercell_on_experimental_cifs(exp):
    _check_against_oracle(sorted(exp.rglob("*.cif")))


def test_matches_tiled_supercell_on_csd_families(csd_families):
    _check_against_oracle(sorted(csd_families.rglob("*.cif"))[::3])


def _cell(lattice, symops=("x,y,z",)) -> UnitCell:
    lattice = np.asarray(lattice, dtype=float)
    a, b, c = np.linalg.norm(lattice, axis=1)
    def ang(u, v):
        return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))
    import gemmi
    g = gemmi.UnitCell(a, b, c, ang(lattice[1], lattice[2]), ang(lattice[0], lattice[2]),
                       ang(lattice[0], lattice[1]))
    return UnitCell(g.a, g.b, g.c, g.alpha, g.beta, g.gamma, list(symops), np.array(g.orth.mat.tolist()),
                    np.array(g.frac.mat.tolist()))


def test_rod_spanning_several_cells_is_whole_and_matches_oracle():
    """A rod 2.4 cells long along a skewed direction: whole only if images up to k = 3 are used."""
    lattice = np.array([[3.0, 3.0, 3.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
    cell = _cell(lattice)
    rod = np.array([[1.45 * i, 0.3, 1.0] for i in range(6)])          # 7.25 A long, along x
    frac = _wrap01(rod @ np.linalg.inv(lattice))
    els, labs = ["C"] * 6, [f"C{i}" for i in range(6)]
    mols = _assemble_periodic(els, labs, frac, cell)
    _assert_same(mols, _legacy_assemble_periodic(els, labs, frac, cell))
    assert len(mols) == 1 and len(mols[0].bonds) == 5
    d = np.linalg.norm(np.diff(mols[0].coords[np.argsort(mols[0].coords[:, 0])], axis=0), axis=1)
    np.testing.assert_allclose(d, 1.45)


def test_infinite_chain_is_rejected():
    """A chain bonded to its own lattice image is a polymer, never a finite molecule."""
    with pytest.raises(ValueError, match="infinite"):
        from_arrays(["C", "C"], [[0.0, 0.5, 0.5], [0.5, 0.5, 0.5]], cell=(3.0, 10, 10, 90, 90, 90))


def test_single_atom_bonded_to_its_own_image_is_rejected():
    with pytest.raises(ValueError, match="infinite"):
        from_arrays(["C"], [[0.1, 0.5, 0.5]], cell=(1.5, 10, 10, 90, 90, 90))


def _legacy_dedup(elements, frac, cell):
    ops = symop_matrices(cell.symops)
    cand = _wrap01(np.vstack([frac @ R.T + t for R, t in ops]))
    source = list(range(len(frac))) * len(ops)
    elems = list(elements) * len(ops)
    groups, keep = {}, []
    for index, (element, src) in enumerate(zip(elems, source, strict=True)):
        reps = groups.setdefault(element, [])
        if reps:
            d = _min_image_distances(cand[index] - cand[reps], cell.lattice_vectors)
            tol = np.asarray([0.02 if source[o] == src else 0.005 for o in reps])
            if np.any(d < tol):
                continue
        reps.append(index)
        keep.append(index)
    return keep


@pytest.mark.parametrize("seed", range(6))
def test_vectorized_dedup_matches_greedy_loop(seed):
    """Clusters of near-coincident sites (some through the cell boundary), several symmetry operators."""
    rng = np.random.default_rng(seed)
    cell = _cell([[7.0, 0, 0], [1.0, 8.0, 0], [0.5, 0.7, 9.0]], ["x,y,z", "-x,-y,-z", "x,1/2-y,z"])
    centres = rng.random((12, 3))
    centres[:3, 0] = [0.0, 0.9999, 0.5]                         # on / near a face
    frac = np.vstack([centres + rng.normal(scale=s, size=centres.shape) / 8.0
                      for s in (0.0, 0.002, 0.01, 0.03)])
    elements = list(rng.choice(["C", "N"], size=len(frac)))
    keep = _legacy_dedup(elements, frac, cell)
    el, _, kept_frac, _ = expand_unit_cell(elements, [f"X{i}" for i in range(len(frac))], frac, cell)
    ops = symop_matrices(cell.symops)
    cand = _wrap01(np.vstack([frac @ R.T + t for R, t in ops]))
    np.testing.assert_array_equal(kept_frac, cand[keep])
    assert el == [(list(elements) * len(ops))[i] for i in keep]
