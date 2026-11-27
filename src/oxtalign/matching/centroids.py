"""Seeds from the centroids alone: rigid motions that lay A's shell of centroids on B's.

Every other seed overlays two molecules, the central one of A (or a neighbour standing in for it) and
one of B, and the shell follows from that fit. When the best overlay of the shell is a compromise in
which that molecule is itself poorly fitted, or its atoms cannot be paired sensibly (overlapping
disorder sites kept in the molecule), no molecular overlay starts near it. The centroids of the
shell still say where it is: three of them, the central one and two near neighbours, matched to three
of B's at the same mutual distances, fix a pose without reference to any molecule's orientation.

Deterministic: neighbours and candidates are ordered on distances rounded to ORDER_DECIMALS, then
by index.
"""
from __future__ import annotations

import numpy as np

from .constants import (
    CENTROID_FIRST,
    CENTROID_HIT,
    CENTROID_KEEP,
    CENTROID_ROWS,
    CENTROID_SAME_ROTATION,
    CENTROID_SECOND,
    CENTROID_SIDE_TOL,
    CENTROID_TRIED,
    ORDER_DECIMALS,
)


def _frames(origin, p, q):
    """Right-handed orthonormal frames (as columns) on the triangles origin, p[i], q[i]."""
    u = p - origin
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    v = q - origin
    v = v - (v * u).sum(axis=-1, keepdims=True) * u
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.stack([u, v, np.cross(u, v)], axis=-1)


def centroid_seeds(shell, hood, invert: bool, centre_b, same_species=None) -> list[tuple]:
    """Up to CENTROID_KEEP poses (R, t) of B that put its central molecule's centroid on A's and
    the most of A's shell centroids within CENTROID_HIT of a centroid of B.

    ``shell.cent[0]`` is A's central centroid; ``hood`` holds B's image centroids around its
    central molecule (centroid ``centre_b``), mirrored when ``invert``. ``same_species`` masks the
    images of the central molecule's species.
    """
    a = shell.cent
    a0 = a[0]
    da = np.linalg.norm(a - a0, axis=1)
    near = np.argsort(np.round(da, ORDER_DECIMALS), kind="stable")[1:]
    images = hood.screen_neg if invert else hood.screen_cent
    b0 = -centre_b if invert else centre_b
    db = np.linalg.norm(images - b0, axis=1)
    cand = np.flatnonzero((db > 1e-3) & (db < da.max() + 2.0 * CENTROID_HIT))
    if same_species is not None:
        cand = cand[same_species[cand]]
    if len(cand) < 2:
        return []
    b = images[cand]
    db = db[cand]

    rows = []                                    # (i, j, k, l): triangle 0 i j of A on 0 k l of B
    for i in near[:CENTROID_FIRST].tolist():
        ks = np.flatnonzero(np.abs(db - da[i]) < CENTROID_SIDE_TOL)
        if not len(ks):
            continue
        for j in near[:CENTROID_SECOND].tolist():
            if i == j:
                continue
            ls = np.flatnonzero(np.abs(db - da[j]) < CENTROID_SIDE_TOL)
            if not len(ls):
                continue
            side = np.linalg.norm(b[ks][:, None] - b[ls][None], axis=2)
            kk, ll = np.nonzero((np.abs(side - np.linalg.norm(a[i] - a[j])) < CENTROID_SIDE_TOL)
                                & (ks[:, None] != ls[None]))
            rows.extend((i, j, k, l) for k, l in zip(ks[kk].tolist(), ls[ll].tolist(), strict=True))
            if len(rows) >= CENTROID_ROWS:
                break
        if len(rows) >= CENTROID_ROWS:
            break
    if not rows:
        return []
    rows = np.array(rows[:CENTROID_ROWS])
    with np.errstate(invalid="ignore", divide="ignore"):       # collinear triangles: dropped below
        rotations = (_frames(a0[None], a[rows[:, 0]], a[rows[:, 1]])
                     @ _frames(b0[None], b[rows[:, 2]], b[rows[:, 3]]).transpose(0, 2, 1))
    rotations = rotations[np.isfinite(rotations).all(axis=(1, 2))]
    if not len(rotations):
        return []
    shifts = a0[None] - (rotations @ b0[:, None])[:, :, 0]
    posed = np.einsum("sij,mj->smi", rotations, b) + shifts[:, None, :]
    d = np.linalg.norm(a[None, :, None, :] - posed[:, None, :, :], axis=3).min(axis=2)
    hits = (d < CENTROID_HIT).sum(axis=1)
    miss = np.where(d < CENTROID_HIT, d * d, CENTROID_HIT * CENTROID_HIT).sum(axis=1)
    order = np.lexsort((np.round(miss, ORDER_DECIMALS), -hits))          # stable: then by index

    out = []
    for s in order[:CENTROID_TRIED].tolist():
        if any(np.abs(rotations[s] - R).max() < CENTROID_SAME_ROTATION for R, _ in out):
            continue
        out.append((rotations[s], shifts[s]))
        if len(out) >= CENTROID_KEEP:
            break
    return out
