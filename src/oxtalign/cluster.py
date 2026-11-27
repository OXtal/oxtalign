"""Coordination-shell construction: lattice images of molecules and nearest-contact selection.

The shell is always anchored to a chosen central molecule of structure A; B's shell is then
defined by spatial matching (see the matching package), never by an independent nearest-N in B.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from .align import _cdist
from .cell import lattice_shifts
from .model import Molecule, Structure

_DIRECT_PAIRS = 400_000       # atom pairs up to which contact distances are taken without a KD-tree


def base_centroids(struct: Structure) -> np.ndarray:
    """Every molecule's centroid, (Z, 3). Memoized on the structure; read-only for callers."""
    centroids = struct.cache.get("centroids")
    if centroids is None:
        centroids = struct.cache["centroids"] = np.array([m.centroid for m in struct.molecules])
    return centroids


def _shifts(struct: Structure, n: int) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Image table in lattice-index order, covering the contact shell of every reference site."""
    key = ("shifts", n)
    got = struct.cache.get(key)
    if got is None:
        reach = image_radius(struct, n, contact=True)
        cell = struct.cell
        # Every translated copy of the central molecule has a contact at most |shift| away
        # (take corresponding atoms). Any n such shifts therefore bound the nth contact, even
        # if the cell is a needle or all other molecules are clustered far from the anchor.
        j = 0
        while (2 * j + 1) ** 3 < n:
            j += 1
        trial = np.linalg.norm(lattice_shifts(cell, j), axis=1)
        contact = min(np.partition(trial, n - 1)[n - 1], (n // 2) * min(cell.a, cell.b, cell.c))
        # Project the contact ball, both molecules' radii and their base-centroid separation
        # onto each reciprocal axis. Include ties at the shell's 1e-6 A rounding precision.
        radius = contact + 2 * molecular_radii(struct).max(initial=0.0) + 1e-5
        centres = base_centroids(struct)
        span = np.ptp(cell.cart_to_frac(centres), axis=0) if len(centres) > 1 else 0.0
        projected = span + radius * np.linalg.norm(cell.frac, axis=1)
        axes = tuple(int(k) for k in np.maximum(reach, np.floor(projected)))
        if axes == (reach, reach, reach):
            shifts = lattice_shifts(cell, reach)
        else:
            ranges = [np.arange(-k, k + 1) for k in axes]
            grid = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)
            shifts = grid @ cell.lattice_vectors
        got = struct.cache[key] = (shifts, axes)
    return got


def lattice_cells(struct: Structure, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(lattice shifts (C, 3), their lengths (C,)) of the cells molecule_images tiles.

    Image ``cell * Z + base`` of that table is base centroid + shift, so a caller that only needs
    the images near some point can pick the cells first and never form the table. A cluster is a
    single cell with no shift.
    """
    if struct.cell is None:
        return _NO_SHIFT, _NO_SHIFT[:, 0]
    return _shifts(struct, n)[0], _shift_lengths(struct, n)


def _shift_lengths(struct: Structure, n: int) -> np.ndarray:
    if struct.cell is None:
        return _NO_SHIFT[:, 0]
    key = ("shift lengths", n)
    got = struct.cache.get(key)
    if got is None:
        got = struct.cache[key] = np.linalg.norm(_shifts(struct, n)[0], axis=1)
    return got


def molecular_radii(struct: Structure) -> np.ndarray:
    """Each molecule's bounding radius about its own centroid.

    Memoized on the structure: every central molecule's shell, and every comparison the structure
    takes part in, needs the same vector.
    """
    radii = struct.cache.get("radii")
    if radii is None:
        coords, starts, counts = stacked_atoms(struct)
        if len(counts) and counts.min() > 0:
            # every molecule's atom-to-centroid distances in one pass, then a maximum per molecule
            away = np.linalg.norm(coords - np.repeat(base_centroids(struct), counts, axis=0), axis=1)
            radii = np.maximum(np.maximum.reduceat(away, starts), 0.0)
        else:
            radii = np.asarray(
                [
                    np.linalg.norm(molecule.coords - molecule.centroid, axis=1).max(initial=0.0)
                    for molecule in struct.molecules
                ],
                dtype=np.float64,
            )
        struct.cache["radii"] = radii
    return radii


def stacked_atoms(struct: Structure) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All molecule coordinates in one (N,3) array plus each molecule's (start, count) into it.

    Lets a batch of molecule images be built with a handful of array operations instead of one
    Python-level array addition per image. Memoized alongside the radii.
    """
    stacked = struct.cache.get("stacked")
    if stacked is None:
        counts = np.array([m.n_atoms for m in struct.molecules], dtype=np.intp)
        coords = (np.vstack([m.coords for m in struct.molecules]) if struct.molecules
                  else np.zeros((0, 3)))
        starts = np.cumsum(counts) - counts
        stacked = struct.cache["stacked"] = (coords, starts, counts)
    return stacked


def image_radius(struct: Structure, n: int, *, contact: bool = False) -> int:
    """Density-based starting radius for the image table.

    Sized from the cell's *narrowest* perpendicular width: a sphere holding ~n molecules has radius
    R, so we need ceil(R / min_perp_width) cells (+1 pad). For a contact-nearest shell, a candidate
    centroid can be one central radius plus one candidate radius beyond that sphere; ``contact=True``
    adds the conservative maximum of that padding. An isotropic (n/Z)^(1/3) cell count without these
    geometric terms under-tiles elongated/thin cells and can silently drop a nearer contact.
    """
    cell, z = struct.cell, max(1, len(struct.molecules))
    geometry = struct.cache.get("widths")
    if geometry is None:
        volume = cell.volume                              # a determinant; ask for it once
        lat = cell.lattice_vectors.tolist()
        perp = []
        for i in range(3):
            # volume / |a x b|, as np.linalg.norm(np.cross(a, b)) computes it: the same products
            # and differences, then the same dot product and square root.
            (a0, a1, a2), (b0, b1, b2) = lat[(i + 1) % 3], lat[(i + 2) % 3]
            cross = np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])
            perp.append(volume / math.sqrt(cross.dot(cross)))
        geometry = struct.cache["widths"] = (volume, min(perp))
    volume, narrowest = geometry
    R = (3.0 * n * volume / (4.0 * math.pi * z)) ** (1.0 / 3.0)
    if contact:
        R += 2.0 * float(molecular_radii(struct).max(initial=0.0))
    return max(2, int(math.ceil(R / narrowest)) + 1)


def molecule_images(struct: Structure, n: int):
    """All molecule images out to the radius a closest-contact shell of n molecules needs, or
    matching against one (``image_radius(contact=True)``).

    Returns (centroids (M,3), base_index (M,), offsets (M,3)), cell by cell in the order of
    `lattice_cells`; read-only for callers. For a cell-less cluster the molecules are returned as-is.
    """
    key = ("images", n)
    images = struct.cache.get(key)
    if images is not None:                                # read-only for every caller
        return images
    base = base_centroids(struct)
    if struct.cell is None:
        z = len(struct.molecules)
        images = (base, np.arange(z), np.zeros((z, 3)))
    else:
        offsets = _shifts(struct, n)[0]
        z = len(base)
        images = ((base[None, :, :] + offsets[:, None, :]).reshape(-1, 3),
                  np.tile(np.arange(z), len(offsets)),
                  np.repeat(offsets, z, axis=0))
    struct.cache[key] = images
    return images


def materialize(struct: Structure, base_index: int, offset: np.ndarray) -> Molecule:
    return struct.molecules[base_index].translated(offset)


def nearest_shell(struct: Structure, central_base: int, n: int) -> list[Molecule]:
    """The central molecule plus the ``n - 1`` images with the closest interatomic contact."""
    images = nearest_shell_images(struct, central_base, n)
    return [materialize(struct, base, offset) for base, offset in images]


_NO_SHIFT = np.zeros((1, 3))


def _uniform_stack(struct: Structure):
    """All molecules' coordinates as one (Z, atoms, 3) array when they have equal atom counts, else None."""
    if "uniform" not in struct.cache:
        coords, _, counts = stacked_atoms(struct)
        same = len(counts) and counts.min() == counts.max() and counts[0] > 0
        struct.cache["uniform"] = coords.reshape(len(counts), -1, 3) if same else None
    return struct.cache["uniform"]


def nearest_shell_images(struct: Structure, central_base: int, n: int) -> list[tuple[int, np.ndarray]]:
    """``(base_index, lattice_offset)`` of the central molecule plus its ``n - 1`` closest-contact images.

    COMPACK's packing shell is contact-nearest, which matters for elongated molecules: two touching
    molecules can have centroids farther apart than several non-touching images.  Centroid/radius
    lower bounds keep the atom-level work small while preserving the exact contact-distance order.

    The image table is never formed: image ``shift index * Z + base index`` (the layout of
    molecule_images) is base centroid + lattice shift, and only the few cells within the shell's
    reach are looked at. A cluster is a single cell with no shift.

    Memoized per (central molecule, n): matching seeds and screens the same few shells repeatedly,
    and a structure compared against many others rebuilds them for every pair. Read-only for callers.
    """
    key = ("shell", int(central_base), int(n))
    cached = struct.cache.get(key)
    if cached is not None:
        return cached
    z = len(struct.molecules)
    if struct.cell is None:
        shifts, axes = _NO_SHIFT, (0, 0, 0)
    else:
        shifts, axes = _shifts(struct, n)
    total = len(shifts) * z
    if not total:
        struct.cache[key] = []
        return []

    central = struct.molecules[central_base]
    central_coords = np.ascontiguousarray(central.coords, dtype=np.float64)
    centre = central.centroid
    radii = molecular_radii(struct)
    base = base_centroids(struct)
    stack = _uniform_stack(struct)
    required = min(int(n), total)
    tree = None

    def bounds(cells):
        """(cells, Z) lower bounds of contact distance: centroid distance less both radii."""
        cent = base + shifts[cells][:, None, :]
        return np.maximum(0.0, np.linalg.norm(cent - centre, axis=2) - radii[central_base] - radii)

    def contacts(cells, bases):
        """Closest interatomic contact of each image (cell, base) with the central molecule."""
        nonlocal tree
        if stack is not None:
            points = (stack[bases] + shifts[cells][:, None, :]).reshape(-1, 3)
            starts = None
        else:
            mol_coords, mol_starts, mol_counts = stacked_atoms(struct)
            counts = mol_counts[bases]
            starts = np.cumsum(counts) - counts
            # Gather every image's atoms in one shot: atom k of image j lives at mol_starts[base] + k.
            atoms = np.repeat(mol_starts[bases] - starts, counts) + np.arange(int(counts.sum()))
            points = mol_coords[atoms] + np.repeat(shifts[cells], counts, axis=0)
        if len(points) * len(central_coords) <= _DIRECT_PAIRS:
            # A small job: every atom-to-atom distance at once beats building and walking a tree.
            distances = _cdist(points, central_coords)
            if starts is None:
                return distances.reshape(len(cells), -1).min(axis=1).tolist()
            distances = distances.min(axis=1)
        else:
            if tree is None:
                tree = cKDTree(central_coords)
            distances, _ = tree.query(points, k=1)
            if starts is None:
                return distances.reshape(len(cells), -1).min(axis=1).tolist()
        return np.minimum.reduceat(distances, starts).tolist()

    # First the cells around the home cell: the `required`-th smallest contact among their images
    # with the smallest bounds caps the shell's reach.
    reach = min(axes)
    j = min(1, reach)
    while j < reach and (2 * j + 1) ** 3 * z < 2 * required:
        j += 1
    a, b, c = (np.arange(k - j, k + j + 1) for k in axes)
    cells = ((a[:, None, None] * (2 * axes[1] + 1) + b[None, :, None]) *
             (2 * axes[2] + 1) + c[None, None, :]).ravel()
    lower = bounds(cells).ravel()
    chunk = max(2 * required, 16)
    pick = np.argpartition(lower, chunk - 1)[:chunk] if len(lower) > chunk else np.arange(len(lower))
    pick_cells, pick_bases = cells[pick // z], pick % z
    evaluated_indices = (pick_cells * z + pick_bases).tolist()
    evaluated_distances = contacts(pick_cells, pick_bases)
    if len(evaluated_indices) < total:
        cutoff = sorted(evaluated_distances)[required - 1]
        # Nothing whose bound exceeds that cap can enter the shell, so evaluating every other image
        # within it is exact. The margin is wider than the 1e-6 the ranking below rounds to, so an
        # image tying with the last shell member is always among those ranked. An image within the
        # cap has its centroid within cap + both radii of the central one, which bounds the
        # lattice shifts worth looking at before any image is formed.
        cap = cutoff + 1e-5
        span = float(np.linalg.norm(base - centre, axis=1).max())
        far = cap + float(radii[central_base]) + float(radii.max()) + span
        cells = np.flatnonzero(_shift_lengths(struct, n) <= far * (1.0 + 1e-9) + 1e-6)
        rest_cells, rest_bases = np.nonzero(bounds(cells) <= cap)
        rest_cells = cells[rest_cells]
        seen = set(evaluated_indices)
        fresh = [k for k, i in enumerate((rest_cells * z + rest_bases).tolist()) if i not in seen]
        if fresh:
            rest_cells, rest_bases = rest_cells[fresh], rest_bases[fresh]
            evaluated_indices.extend((rest_cells * z + rest_bases).tolist())
            evaluated_distances.extend(contacts(rest_cells, rest_bases))

    # The central molecule itself wins a tie at its own (zero) contact distance. Contact distances
    # of symmetry-equivalent neighbours agree to ~1e-13: rounded, so that the image index decides
    # such a tie identically on every platform.
    home = (len(shifts) // 2) * z + central_base
    ranked = sorted((round(d, 6), i != home, i)
                    for d, i in zip(evaluated_distances, evaluated_indices, strict=True))
    shell = struct.cache[key] = [(i % z, shifts[i // z]) for _, _, i in ranked[:required]]
    return shell
