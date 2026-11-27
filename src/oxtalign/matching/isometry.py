"""Near-isometric atom maps between two copies of a molecule, from four anchor atoms.

A correspondence between two determinations of the same rigid molecule is a near-isometry, and an
isometry is fixed by four non-coplanar points. `anchor_atoms` picks four well-spread atoms of A,
`anchor_quads` enumerates the same-element quadruples of B with matching mutual distances, and
`isometry_maps` keeps the quadruples whose implied rigid motion maps every atom onto a distinct
same-element atom. These supply the seeds for a molecule with a C3 or higher axis, and the atom
maps the symmetry search tests.
"""
from __future__ import annotations

import numpy as np

from ..align import _det, _svd
from .constants import ANCHOR_DELTAS, MAP_CHUNK, MAX_QUADS, PREDICT_R, QUADS_PLAIN


def anchor_atoms(x, lab) -> np.ndarray:
    """Four well-spread atoms: a rarest-element atom, the farthest from it, the farthest from their
    line, the farthest from their plane.

    Four non-coplanar points determine a rigid motion, so mapping just these onto B enumerates the
    candidate overlays; spreading them out keeps that motion well conditioned and the distance
    filter in isometry_maps selective.
    """
    n = len(x)
    counts = np.bincount(lab)
    a0 = int(np.argmin(counts[lab] * n + np.arange(n)))          # rarest element, lowest index
    rel = x - x[a0]
    d0 = np.linalg.norm(rel, axis=1)
    a1 = int(np.argmax(d0))
    u = (x[a1] - x[a0]) / (d0[a1] + 1e-12)
    dl = np.linalg.norm(rel - np.outer(rel @ u, u), axis=1)
    dl[[a0, a1]] = -1.0
    a2 = int(np.argmax(dl))
    (u0, u1, u2), (v0, v1, v2) = u.tolist(), (x[a2] - x[a0]).tolist()
    nrm = np.array([u1 * v2 - u2 * v1, u2 * v0 - u0 * v2, u0 * v1 - u1 * v0])   # == np.cross(u, v)
    nrm /= np.linalg.norm(nrm) + 1e-12
    dp = np.abs(rel @ nrm)
    dp[[a0, a1, a2]] = -1.0
    return np.array([a0, a1, a2, int(np.argmax(dp))])


def anchor_quads_plain(rows, cands, da, delta):
    """anchor_quads on plain lists: the same tests in the same order, for a molecule small enough
    that array calls on a handful of elements cost more than the arithmetic they do.

    ``rows`` is B's distance matrix as nested lists, ``cands`` the atoms of each anchor's element
    (ascending) and ``da`` A's anchor distances as nested lists.
    """
    quads = []
    (_, a01, a02, a03), (_, _, a12, a13), (_, _, _, a23), _ = da
    c0, c1, c2, c3 = cands
    for j0 in c0:
        d0 = rows[j0]
        near2 = [j for j in c2 if abs(d0[j] - a02) < delta]
        near3 = [j for j in c3 if abs(d0[j] - a03) < delta]
        for j1 in c1:
            if j1 == j0 or not abs(d0[j1] - a01) < delta:
                continue
            d1 = rows[j1]
            near3b = [j for j in near3 if abs(d1[j] - a13) < delta]
            for j2 in near2:
                if j2 == j0 or j2 == j1 or not abs(d1[j2] - a12) < delta:
                    continue
                d2 = rows[j2]
                for j3 in near3b:
                    if j3 != j0 and j3 != j1 and j3 != j2 and abs(d2[j3] - a23) < delta:
                        quads.append((j0, j1, j2, j3))
                        if len(quads) >= MAX_QUADS:
                            return quads, True
    return quads, False


def anchor_quads(db, lab_b, want, da, delta):
    """B quadruples whose six pairwise distances match A's anchors within delta, and a cap flag.

    Grown one anchor at a time so the distance filter prunes before the next level: an asymmetric
    molecule yields one or two quadruples, an icosahedral cage 240 (120 rotations x 2 chiralities).
    ``db`` is B's pairwise distance matrix (see isometry_maps), shared by both tolerance passes.
    """
    quads = []
    # Each level's element mask and its distance tests against the anchors already fixed depend
    # only on the outer indices, so they are formed once per level.
    el = [lab_b == w for w in want]

    for j0 in np.flatnonzero(el[0]):
        d0 = db[j0]
        m1 = el[1] & (np.abs(d0 - da[0, 1]) < delta)
        m1[j0] = False
        near2 = el[2] & (np.abs(d0 - da[0, 2]) < delta)
        near3 = el[3] & (np.abs(d0 - da[0, 3]) < delta)
        for j1 in np.flatnonzero(m1):
            d1 = db[j1]
            m2 = near2 & (np.abs(d1 - da[1, 2]) < delta)
            m2[j0] = m2[j1] = False
            near3b = near3 & (np.abs(d1 - da[1, 3]) < delta)
            for j2 in np.flatnonzero(m2):
                m3 = near3b & (np.abs(db[j2] - da[2, 3]) < delta)
                m3[j0] = m3[j1] = m3[j2] = False
                for j3 in np.flatnonzero(m3):
                    quads.append((j0, j1, j2, j3))
                    if len(quads) >= MAX_QUADS:
                        return quads, True
    return quads, False


def kabsch_stack(P, Q):
    """Proper rotations R (q,3,3) and translations t (q,3) with P[q] @ R[q].T + t[q] ~ Q.

    align.kabsch for a stack of point sets that share one target Q (n,3) -- A's anchors, or A's
    central molecule: one SVD call, Q's centroid and centred coordinates formed once, and V D U^T
    taken as a single contraction with V's last row scaled by the reflection sign.
    """
    cP = np.add.reduce(P, axis=1, keepdims=True) / P.shape[1]
    cQ = np.add.reduce(Q, axis=0) / len(Q)
    H = np.einsum("qni,nj->qij", P - cP, Q - cQ)
    U, _, Vt = _svd(H)
    d = np.ones((len(P), 3))
    d[:, 2] = np.sign(_det(np.einsum("qji,qkj->qik", Vt, U)))               # reflection guard
    R = np.einsum("qji,qlj->qil", Vt * d[:, :, None], U)                    # V D U^T
    t = cQ - np.einsum("qij,qj->qi", R, cP[:, 0, :])
    return R, t


def _fits(xa, xb, perms):
    """Full-molecule Kabsch overlay of B onto A under each atom map, for both chiralities.

    The improper overlays are the proper overlays of -B and every fit in the stack is independent,
    so both chiralities are fitted in one stack.
    """
    m = len(perms)
    xp = xb[perms]
    P = np.concatenate((xp, -xp))
    R, t = kabsch_stack(P, xa)
    r = np.sqrt(((np.einsum("mni,mji->mnj", P, R) + t[:, None, :] - xa) ** 2).sum(-1).mean(-1))
    rl = r.tolist()
    return [list(zip(R[k:k + m], t[k:k + m], rl[k:k + m], strict=True)) for k in (0, m)]


def isometry_maps(xa, lab_a, anchors, xb, lab_b) -> list:
    """Element-preserving near-isometries A -> B as (proper fit, improper fit) overlay pairs.

    A correspondence between two determinations of the same rigid molecule is a near-isometry, and
    an isometry is pinned down by four points: enumerate the anchor images whose mutual distances
    agree (anchor_quads), predict every remaining atom's image as the nearest same-element B atom
    under that rigid motion, and keep the maps that are bijective with every atom inside PREDICT_R.
    One full Kabsch per map then gives an exact molecular overlay to seed from. The atom
    correspondence is recomputed downstream anyway, so a map only has to land (R, t) in the basin.
    """
    n = len(xa)
    k = int(max(lab_a.max(), lab_b.max())) + 1
    if not np.array_equal(np.bincount(lab_a, minlength=k), np.bincount(lab_b, minlength=k)):
        return []
    qa = xa[anchors]
    da = np.linalg.norm(qa[:, None, :] - qa[None, :, :], axis=2)
    # B's pairwise distances, shared by both tolerance passes.
    db = np.linalg.norm(xb[:, None, :] - xb[None, :, :], axis=2)
    # +inf on an element mismatch and an exact zero elsewhere: added to a block of predicted
    # distances, it leaves same-element distances as they are and rules the others out.
    block = np.where(lab_a[:, None] != lab_b[None, :], np.inf, 0.0)
    out, seen = [], set()
    want = lab_a[anchors]
    plain = n <= QUADS_PLAIN
    if plain:
        rows, da_rows = db.tolist(), da.tolist()
        cands = [np.flatnonzero(lab_b == w).tolist() for w in want]
    for delta in ANCHOR_DELTAS:                # tight first; loosen only if that found too little
        if plain:
            quads, capped = anchor_quads_plain(rows, cands, da_rows, delta)
        else:
            quads, capped = anchor_quads(db, lab_b, want, da, delta)
        if capped:
            # thousands of near-isometric anchor embeddings: a distance-ambiguous (very regular)
            # molecule whose alternatives are not worth the tail. Keep the existing pass,
            # and the axis/permutation seeds.
            return out
        if not quads:
            continue
        jq = np.array(quads)
        # Proper and improper anchor embeddings in one stack (the improper ones are -B's proper ones).
        xq = xb[jq]
        P = np.concatenate((xq, -xq))
        R, t = kabsch_stack(P, qa)
        fit = np.sqrt(((np.einsum("qni,qji->qnj", P, R) + t[:, None, :] - qa) ** 2)
                      .sum(-1).mean(-1))
        nq = len(jq)
        for lo, xs in ((0, xb), (nq, -xb)):                 # improper maps via inverted B
            ok = np.flatnonzero(fit[lo:lo + nq] <= delta) + lo
            for c0 in range(0, len(ok), MAP_CHUNK):               # chunked: the (chunk, n, n) distances
                idx = ok[c0:c0 + MAP_CHUNK]
                bt = np.einsum("nj,qij->qni", xs, R[idx]) + t[idx][:, None, :]
                # squared distances accumulated one coordinate at a time, so that no
                # (chunk, n, n, 3) array is formed
                e = xa[None, :, None, 0] - bt[:, None, :, 0]
                d = e * e
                e = xa[None, :, None, 1] - bt[:, None, :, 1]
                d += e * e
                e = xa[None, :, None, 2] - bt[:, None, :, 2]
                d += e * e
                np.sqrt(d, out=d)
                d += block
                perms = []
                for ci in np.flatnonzero(d.min(axis=2).max(axis=1) <= PREDICT_R):
                    pm = d[ci].argmin(axis=1)
                    key = pm.tobytes()
                    if key not in seen and np.bincount(pm, minlength=n).max() == 1:
                        seen.add(key)
                        perms.append(pm)
                if perms:
                    out += list(zip(*_fits(xa, xb, np.array(perms)), strict=True))
        if len(out) >= 2:
            break
    return out


def isometry_maps_many(xa, lab_a, anchors, others) -> list:
    """isometry_maps of one A molecule against each (xb, lab_b) of ``others``, as a list.

    The anchor embeddings of every B molecule are fitted in one stack, their predicted images
    measured in one stack and the surviving maps fitted in one stack; every stacked operation
    treats its members independently, and each B's maps are collected in the order the
    one-at-a-time search finds them (tight pass before loose, proper before improper, anchor
    quadruples in order), so each list is the one isometry_maps returns.
    """
    n = len(xa)
    qa = xa[anchors]
    da = np.linalg.norm(qa[:, None, :] - qa[None, :, :], axis=2)
    want = lab_a[anchors]
    plain = n <= QUADS_PLAIN
    da_rows = da.tolist()
    outs = [[] for _ in others]
    blocks = {}
    live = []                                   # per B still searched: (index, xb, geometry, block, seen)
    for b, (xb, lab_b) in enumerate(others):
        k = int(max(lab_a.max(), lab_b.max())) + 1
        if not np.array_equal(np.bincount(lab_a, minlength=k), np.bincount(lab_b, minlength=k)):
            continue
        db = np.linalg.norm(xb[:, None, :] - xb[None, :, :], axis=2)
        key = lab_b.tobytes()
        block = blocks.get(key)
        if block is None:
            block = blocks[key] = np.where(lab_a[:, None] != lab_b[None, :], np.inf, 0.0)
        if plain:
            geometry = (db.tolist(), [np.flatnonzero(lab_b == w).tolist() for w in want])
        else:
            geometry = (db, lab_b)
        live.append((b, xb, geometry, block, set()))
    for delta in ANCHOR_DELTAS:
        jobs, rest = [], []
        for item in live:
            if plain:
                quads, capped = anchor_quads_plain(*item[2], da_rows, delta)
            else:
                quads, capped = anchor_quads(*item[2], want, da, delta)
            if capped:
                continue                        # keeps what the tight pass gave it
            rest.append(item)
            if quads:
                jobs.append((item, np.array(quads)))
        live = rest
        if not jobs:
            continue
        xq = [item[1][jq] for item, jq in jobs]
        P = np.concatenate(xq + [-x for x in xq])            # every proper embedding, then every improper
        R, t = kabsch_stack(P, qa)
        fit = np.sqrt(((np.einsum("qni,qji->qnj", P, R) + t[:, None, :] - qa) ** 2)
                      .sum(-1).mean(-1))
        half = len(P) // 2
        rows, owner, sign = [], [], []
        lo = 0
        for j, (_, jq) in enumerate(jobs):
            for first, sg in ((lo, 1.0), (half + lo, -1.0)):
                ok = np.flatnonzero(fit[first:first + len(jq)] <= delta) + first
                rows.append(ok)
                owner += [j] * len(ok)
                sign += [sg] * len(ok)
            lo += len(jq)
        rows = np.concatenate(rows)
        owner, sign = np.array(owner, dtype=np.intp), np.array(sign)
        stack = np.array([item[1] for item, _ in jobs])
        one_block = len(blocks) == 1
        perms = [[] for _ in jobs]
        for c0 in range(0, len(rows), MAP_CHUNK):                  # chunked: the (chunk, n, n) distances
            idx, own = rows[c0:c0 + MAP_CHUNK], owner[c0:c0 + MAP_CHUNK]
            xs = stack[own] * sign[c0:c0 + MAP_CHUNK, None, None]  # B, or -B for an improper embedding
            bt = np.einsum("knj,kij->kni", xs, R[idx]) + t[idx][:, None, :]
            e = xa[None, :, None, 0] - bt[:, None, :, 0]
            d = e * e
            e = xa[None, :, None, 1] - bt[:, None, :, 1]
            d += e * e
            e = xa[None, :, None, 2] - bt[:, None, :, 2]
            d += e * e
            np.sqrt(d, out=d)
            if one_block:
                d += jobs[0][0][3]
            else:
                d += np.array([jobs[j][0][3] for j in own.tolist()])
            for ci in np.flatnonzero(d.min(axis=2).max(axis=1) <= PREDICT_R).tolist():
                j = int(own[ci])
                seen = jobs[j][0][4]
                pm = d[ci].argmin(axis=1)
                key = pm.tobytes()
                if key not in seen and np.bincount(pm, minlength=n).max() == 1:
                    seen.add(key)
                    perms[j].append(pm)
        if any(perms):
            xp = np.concatenate([item[1][np.array(pj)] for (item, _), pj in zip(jobs, perms, strict=True)
                                 if pj])
            m = len(xp)
            P = np.concatenate((xp, -xp))
            R, t = kabsch_stack(P, xa)
            rl = np.sqrt(((np.einsum("mni,mji->mnj", P, R) + t[:, None, :] - xa) ** 2)
                         .sum(-1).mean(-1)).tolist()
            k = 0
            for (item, _), pj in zip(jobs, perms, strict=True):
                out = outs[item[0]]
                for _ in pj:
                    out.append(((R[k], t[k], rl[k]), (R[m + k], t[m + k], rl[m + k])))
                    k += 1
        live = [item for item in live if len(outs[item[0]]) < 2]
        if not live:
            break
    return outs
