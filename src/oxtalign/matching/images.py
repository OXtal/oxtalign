"""B's lattice images as one comparison sees them, and the centroid screen of candidate poses.

`ImageTable` is the table of B's molecule images (centroid, base molecule, lattice offset, species)
for one comparison; a `Neighbourhood` is the part of it within reach of one central pair, which is
all a seed of that pair can bring onto A's shell. `screen_scores` counts, for each candidate pose,
the shell centroids that land on a same-species image: the cheap proxy that orders the candidates.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..align import _cdist, _row_sums
from ..cluster import base_centroids, lattice_cells, molecule_images
from ..model import Structure
from .constants import HOOD_PAD, IMAGE_REACH, SCREEN_R

_TREE_SCREEN_PAIRS = 100_000       # dense screens are faster for small shells and image sets


class Neighbourhood:
    """The B images within reach of one central pair (A shell, B central molecule).

    ``screen_*``: the images a seed could bring onto A's shell -- those within the shell's reach
    (2 radius + 6 A) of B's central centroid -- and their species codes when needed. Every
    seed maps B's central molecule onto A's, so this is independent of the seed pose.

    The rest is the part of the image table a refinement can select from. refine keeps the images
    within 2 radius + 6 A of the shell centre's preimage q; when q lies within ``reach`` of B's
    central centroid (it does for every seed: the central molecule of A is in the shell, hence
    within the radius of its centre) all of those are within 2 radius + 6 + reach of that centroid,
    so the selection can be made from this subset, in table order, instead of from every image.
    """

    __slots__ = ("centre", "reach", "cent", "neg_cent", "sq", "base", "off", "neg_off", "spec",
                 "screen_cent", "screen_neg", "screen_spec")


class ImageTable:
    """B's lattice-image table for one comparison, and its neighbourhood for each central pair."""

    __slots__ = ("B", "n", "base_spec", "single", "_full", "_hoods", "_spans", "contexts")

    def __init__(self, B: Structure, n: int, base_spec):
        self.B, self.n = B, n
        self.base_spec = base_spec
        # the one species code of B, or -1: with a single-species shell there is nothing to mask
        self.single = int(base_spec[0]) if len(base_spec) and (base_spec == base_spec[0]).all() else -1
        self._full = None
        self._hoods = {}
        self._spans = {}
        self.contexts = {}        # (shell, neighbourhood, sign, images) -> RefinementContext, see refine

    @property
    def full(self) -> tuple:
        """The whole table: (centroids, squared norms, base indices, offsets, species codes).

        Only a refinement whose pose falls outside its neighbourhood's guarantee needs it.
        """
        if self._full is None:
            cent, base, off = molecule_images(self.B, self.n)
            key = ("images sq", self.n)
            sq = self.B.cache.get(key)
            if sq is None:
                sq = self.B.cache[key] = np.einsum("ij,ij->i", cent, cent)
            self._full = (cent, sq, base, off, self.base_spec[base])
        return self._full

    def hood(self, ia: int, ib: int, shell) -> Neighbourhood:
        hood = self._hoods.get((ia, ib))
        if hood is not None:
            return hood
        B = self.B
        centre = B.molecules[ib].centroid
        limit = 2.0 * shell.radius + IMAGE_REACH
        hood = self._hoods[(ia, ib)] = Neighbourhood()
        hood.centre = centre
        hood.reach = shell.radius + HOOD_PAD
        bound = limit + hood.reach + 1e-6
        # Image (cell, base) of the table is base centroid + lattice shift. One within ``bound`` of
        # the central centroid has a shift no longer than bound + that centroid's distance to the
        # farthest base centroid, so the cells are picked first and only their images are formed:
        # the same centroids, in table order, without the table.
        base = base_centroids(B)
        span = self._spans.get(ib)
        if span is None:
            span = self._spans[ib] = float(np.linalg.norm(base - centre, axis=1).max())
        shifts, lengths = lattice_cells(B, self.n)
        cells = np.flatnonzero(lengths <= (bound + span) * (1.0 + 1e-9) + 1e-6)
        cent = (base + shifts[cells][:, None, :]).reshape(-1, 3)
        away = np.linalg.norm(cent - centre, axis=1)
        part = np.flatnonzero(away <= bound)
        hood.cent = cent[part]
        hood.neg_cent = -hood.cent
        hood.sq = np.einsum("ij,ij->i", hood.cent, hood.cent)
        hood.base = part % len(base)
        hood.off = shifts[cells[part // len(base)]]
        hood.neg_off = -hood.off
        hood.spec = self.base_spec[hood.base]
        keep = np.flatnonzero(away[part] <= limit)
        hood.screen_cent = hood.cent[keep]
        hood.screen_neg = hood.neg_cent[keep]
        hood.screen_spec = None if shell.single == self.single else hood.spec[keep]
        return hood


def screen_scores(shell, hood: Neighbourhood, seeds) -> list[int]:
    """How many of A's shell centroids land on a same-species B image under each seed pose.

    This proxy orders the seeds of a central pair and screens out unpromising refinements.
    Small screens use batched distances and large ones use same-species nearest-neighbour
    queries. Pruning seeds by this count is heuristic. ``seeds`` are (R, t, rmsd, invert).

    A posed image within SCREEN_R of some shell centroid lies within the shell radius + SCREEN_R
    of the shell centre, so only those images are measured against the shell: the same count.
    """
    shell_cent = shell.cent
    count, k, s = len(hood.screen_cent), len(shell_cent), len(seeds)
    if not count or not seeds:
        return [0] * s
    if k >= 48 and k * count * s >= _TREE_SCREEN_PAIRS:
        # For large shells a dense screen costs O(seeds * n * images) distances. A
        # nearest-neighbour query needs only each species' posed image coordinates.
        species = ([(slice(None), slice(None))] if hood.screen_spec is None else
                   [(shell.spec == code, hood.screen_spec == code) for code in np.unique(shell.spec)])
        scores = []
        for R, t, _, invert in seeds:
            posed = (hood.screen_neg if invert else hood.screen_cent) @ R.T + t
            gap = posed - shell.ctr
            inside = np.einsum("ij,ij->i", gap, gap) <= (shell.radius + SCREEN_R + 1e-6)**2
            hits = 0
            for rows, images in species:
                points = posed[images][inside[images]]
                if len(points):
                    nearest, _ = cKDTree(points).query(shell_cent[rows], distance_upper_bound=SCREEN_R)
                    hits += np.count_nonzero(nearest < SCREEN_R)
            scores.append(int(hits))
        return scores
    posed = np.matmul(np.array([hood.screen_neg if s[3] else hood.screen_cent for s in seeds]),
                      np.array([s[0] for s in seeds]).transpose(0, 2, 1))
    posed += np.array([s[1] for s in seeds])[:, None, :]
    posed = posed.reshape(-1, 3)
    gap = posed - shell.ctr
    gap *= gap
    reach = shell.radius + SCREEN_R + 1e-6
    close = np.flatnonzero(_row_sums(gap) <= reach * reach)
    if not len(close):
        return [0] * s
    d = _cdist(shell_cent, posed[close])
    if hood.screen_spec is not None:
        np.copyto(d, np.inf, where=shell.spec[:, None] != hood.screen_spec[close % count])
    rows, cols = np.nonzero(d < SCREEN_R)
    hits = np.unique((close[cols] // count) * k + rows)        # (seed, shell molecule) pairs
    return np.bincount(hits // k, minlength=s).tolist()
