"""Seeds: rigid overlays of B's central molecule on A's, the starting poses of the shell refinement.

A *seed* is (R, t, rmsd_1) with B_central @ R.T + t ~ A_central. Three sources, each for both
chiralities when inversion is searched (the inverted branch overlays -B):

* every class-consistent atom permutation, Kabsch-fitted (small or symmetric molecules);
* the 8 sign flips of the principal frame, each refined by a per-molecule ICP (larger molecules);
* near-isometric atom maps (isometry.py), for molecules whose inertia tensor is degenerate.

`central_seeds` and `isometry_seeds` are the entry points; `seed_ahead` and `maps_ahead` compute
several B molecules in one stack, with the arithmetic of the one-at-a-time path.
"""
from __future__ import annotations

import numpy as np

from ..align import _I3, _sign_det3, _svd, kabsch, rmsd
from .constants import (
    MAX_SEEDS,
    SAME_POSE_ROTATION,
    SAME_POSE_SHIFT,
    SEED_BATCH,
    SEED_FIX_ROUNDS,
    SEED_ITERS,
    SEED_RMSD_CAP,
)
from .correspondence import atom_correspondence, atom_correspondence_stack
from .isometry import anchor_atoms, isometry_maps_many
from .plans import Plans
from .topology import min_rmsd_isomorphism

# The 8 sign flips of the three principal axes (kabsch re-imposes a proper rotation afterwards).
_SIGN_SEEDS = [np.diag(d) for d in
               [(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1),
                (1, -1, -1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1)]]
_SIGN_STACK = np.array(_SIGN_SEEDS, dtype=float)


def _icp(a_coords, b, plan, perm, iters, fits, steps):
    """Trimmed ICP of one molecule onto another, from a starting atom correspondence.

    ``fits`` and ``steps`` are memos shared by every seed of one central pair. With
    ``a_coords``, ``b`` and ``plan`` fixed for that central pair, both the Kabsch fit of a correspondence
    and the correspondence that fit induces are pure functions of the correspondence, so two
    starting permutations whose trajectories meet share the whole remaining path -- about a third of
    all ICP steps are such re-visits. Replaying them from the memo returns exactly the values the
    unmemoized loop computes, bit for bit.
    """
    def _kabsch(perm, key):                  # fit over matched atoms only (all matched if not partial)
        rt = fits.get(key)
        if rt is None:
            if plan.complete:
                rt = kabsch(b[perm], a_coords)
            else:
                m = perm >= 0
                rt = kabsch(b[perm[m]], a_coords[m])
            fits[key] = rt
        return rt

    prev = np.inf
    key = perm.tobytes()
    for _ in range(iters):
        R, t = _kabsch(perm, key)
        step = steps.get(key)
        if step is None:
            new_perm, r = atom_correspondence(a_coords, b @ R.T + t, plan)
            step = steps[key] = (new_perm, new_perm.tobytes(), r)
        new_perm, new_key, r = step
        if new_key == key:
            # Fixed point: one more iteration would recompute exactly this (R, t) and correspondence
            # and then stop, so the converged result is already in hand. With every atom matched, so
            # is its RMSD: atom_correspondence measured it over the same atom pairs of the same
            # transformed B, and gathering rows commutes with the rigid transform of all of them.
            if plan.complete:
                return R, t, r, perm
            break
        perm, key = new_perm, new_key
        if abs(prev - r) < 1e-6:
            R, t = _kabsch(perm, key)
            break
        prev = r
    else:
        R, t = _kabsch(perm, key)
    if plan.complete:
        return R, t, rmsd(b[perm] @ R.T + t, a_coords), perm
    m = perm >= 0
    return R, t, rmsd(b[perm[m]] @ R.T + t, a_coords[m]), perm


def _bond_preserving_seed(a_coords, b, plan, R, t, r, perm, tol, pins=None):
    """A converged central overlay whose correspondence breaks bonds, refitted on an isomorphism.

    The seed's RMSD is reported as rmsd_1, so a good-looking one (below ``tol``) must not rest on a
    correspondence that is chemically impossible. A few rounds of isomorphism + Kabsch settle it;
    the result is usually a much worse overlay (the pose was a false one) or, for a molecule that
    slid along itself, the true one.
    """
    ta, tb = plan.topo
    for _ in range(SEED_FIX_ROUNDS):
        if tb.linked[perm[ta.bi], perm[ta.bj]].all():
            break
        fixed, _ = min_rmsd_isomorphism(a_coords, b @ R.T + t, ta, tb, np.inf, pins=pins)
        if fixed is None:
            return R, t, np.inf
        R, t = kabsch(b[fixed], a_coords)
        r = rmsd(b[fixed] @ R.T + t, a_coords)
        perm, _ = atom_correspondence(a_coords, b @ R.T + t, plan)
    else:
        r = max(r, tol)        # still unsettled: do not report an overlay better than the tolerance
    return R, t, r


def _icp_stack(a_coords, bs, plan, starts, iters):
    """_icp for many starting correspondences at once: one (R, t, rmsd, perm) per start.

    ``bs`` is a stack of B coordinate sets (the molecule and its inverse) and each start a
    (row of bs, permutation). A trajectory is a chain of pure functions of the correspondence --
    its Kabsch fit, then the correspondence that fit induces -- so the trajectories are advanced
    in lockstep: per round one stacked SVD fits every correspondence not seen before and one
    stacked distance pass steps them, instead of one small fit and one small pass per trajectory
    per iteration. Each stacked operation applies the same BLAS / LAPACK / ufunc call to each
    member as align.kabsch and atom_correspondence do one at a time, so the results are bit for bit
    those of the sequential loop; the stopping rules below are that loop's, read from the memo.
    """
    n = plan.n_atoms
    cQ = np.add.reduce(a_coords, axis=0) / n
    Qc = a_coords - cQ
    fits, steps = {}, {}

    def fit(pending):                         # pending: {key: (row of bs, perm)} without a fit yet
        rows = np.array([c for c, _ in pending.values()])
        P = bs[rows[:, None], np.array([p for _, p in pending.values()])]
        cP = np.add.reduce(P, axis=1) / n
        H = np.matmul((P - cP[:, None, :]).transpose(0, 2, 1), Qc)
        U, _, Vt = _svd(H)
        R = np.matmul(Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))
        for i, m in enumerate(R.reshape(-1, 9).tolist()):
            det = (m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
                   + m[2] * (m[3] * m[7] - m[4] * m[6]))
            if not det > 0:                   # reflection guard, as in align.kabsch
                D = _I3.copy()
                D[2, 2] = _sign_det3(R[i])
                R[i] = Vt[i].T @ D @ U[i].T
        t = cQ - np.matmul(R, cP[:, :, None])[:, :, 0]
        for i, key in enumerate(pending):
            fits[key] = (R[i], t[i])

    m = len(starts)
    row = [c for c, _ in starts]
    perm = [p for _, p in starts]
    key = [(c, p.tobytes()) for c, p in starts]
    prev = [np.inf] * m
    out = [None] * m
    active, settle = list(range(m)), []
    for _ in range(iters):
        pending = {key[j]: (row[j], perm[j]) for j in active if key[j] not in fits}
        if pending:
            fit(pending)
        todo = {key[j]: j for j in active if key[j] not in steps}
        if todo:
            js = list(todo.values())
            Rs = np.array([fits[key[j]][0] for j in js])
            ts = np.array([fits[key[j]][1] for j in js])
            posed = np.matmul(bs[[row[j] for j in js]], Rs.transpose(0, 2, 1))
            posed += ts[:, None, :]
            new_perms, rs = atom_correspondence_stack(a_coords, posed, plan)
            for i, j in enumerate(js):
                steps[key[j]] = (new_perms[i], (row[j], new_perms[i].tobytes()), rs[i])
        advancing = []
        for j in active:
            new_perm, new_key, r = steps[key[j]]
            if new_key == key[j]:             # fixed point: the converged result is in hand
                out[j] = (*fits[key[j]], r, perm[j])
                continue
            perm[j], key[j] = new_perm, new_key
            if abs(prev[j] - r) < 1e-6:
                settle.append(j)
                continue
            prev[j] = r
            advancing.append(j)
        active = advancing
        if not active:
            break
    settle += active                          # out of iterations: fit the last correspondence
    if settle:
        pending = {key[j]: (row[j], perm[j]) for j in settle if key[j] not in fits}
        if pending:
            fit(pending)
        for j in settle:
            R, t = fits[key[j]]
            out[j] = (R, t, rmsd(bs[row[j]][perm[j]] @ R.T + t, a_coords), perm[j])
    return out


def central_seeds(plans: Plans, ia: int, ib: int, invert: bool, iters=SEED_ITERS,
                     max_seeds=MAX_SEEDS, tol=1.0):
    """Candidate rigid superpositions of central B onto central A, as distinct (R, t, rmsd) seeds.

    For a symmetric central molecule several near-equal central overlays exist, but only some
    bootstrap the full packing match (e.g. a 2-fold-symmetric arene). We therefore return *all*
    distinct converged seeds (deduplicated by transform) for the caller to grow and rank by packing
    match, rather than collapsing to the single best central-RMSD overlay. Asymmetric molecules
    yield exactly one seed, so this is free in the common case.

    The chirality branches of a central pair (``plans.inversions``) are seeded together on the first
    call, their starts and ICP trajectories sharing every stacked operation, and memoized.
    """
    memo = (ia, ib, iters, max_seeds, tol)
    found = plans.seed_memo.get(memo)
    if found is None:
        found = plans.seed_memo[memo] = {}
    if invert not in found:
        branches = plans.inversions if invert in plans.inversions else (invert,)
        branches = [v for v in branches if v not in found]
        if stackable(plans, ia, ib):
            found.update(stacked_central_seeds(plans, ia, [ib], branches, iters, max_seeds, tol)[0])
        else:
            # unequal atom counts (allow_partial) or a single atom: one trajectory at a time
            found.update({v: serial_central_seeds(plans, ia, ib, v, iters, max_seeds, tol)
                          for v in branches})
    return found[invert]


def stackable(plans: Plans, ia: int, ib: int) -> bool:
    """Can the central pair be seeded by the stacked ICP (every atom matched, square classes)?"""
    plan = plans.get(ia, ib)
    n = plan.n_atoms
    return (plan.complete and n >= 2 and plans.B.molecules[ib].n_atoms == n
            and (plan.block is not None or not plan.classes))


def seed_ahead(plans: Plans, ia: int, ibs, tol) -> None:
    """Seed A[ia] against every B molecule of ``ibs`` not yet seeded, those that share a
    correspondence plan in one stacked pass (see stacked_central_seeds). What central_seeds would
    compute pair by pair, and returns from its memo afterwards."""
    groups: dict[int, list[int]] = {}
    for ib in ibs:
        if (ia, ib, SEED_ITERS, MAX_SEEDS, tol) not in plans.seed_memo and stackable(plans, ia, ib):
            groups.setdefault(id(plans.get(ia, ib)), []).append(ib)
    for members in groups.values():
        if len(members) < 2:
            continue
        plan = plans.get(ia, members[0])
        # 8 starts per chirality, each a (classes x classes) distance block per pass
        per = 8 * len(plans.inversions) * max(1, len(plan.order_a)) ** 2
        step = max(1, SEED_BATCH // per)
        for lo in range(0, len(members), step):
            part = members[lo:lo + step]
            seeds = stacked_central_seeds(plans, ia, part, plans.inversions, SEED_ITERS, MAX_SEEDS, tol)
            for ib, found in zip(part, seeds, strict=True):
                plans.seed_memo[(ia, ib, SEED_ITERS, MAX_SEEDS, tol)] = found


def stacked_central_seeds(plans: Plans, ia: int, ibs, branches, iters, max_seeds, tol) -> list:
    """[{invert: seeds}] for A[ia] against each B molecule of ``ibs``; all pairs stackable and
    sharing one correspondence plan (hence one atom count and one set of start permutations).

    Every (B molecule, chirality) is one row of the stack the ICP trajectories run on. Each
    stacked operation treats its members independently, so a central pair's seeds are the ones it
    gets when seeded alone, whatever else is in the stack.
    """
    a_coords = plans.A.molecules[ia].coords
    plan = plans.get(ia, ibs[0])
    nb = len(branches)
    mols = plans.B.molecules
    bs = np.array([-mols[ib].coords if invert else mols[ib].coords for ib in ibs for invert in branches])
    perms = plans.perms(ia, ibs[0])
    if perms:
        firsts = [perms] * len(bs)
    else:                                                  # large molecule: principal-axis seeds
        Va, ac = plans.axes("A", ia)
        lead = np.matmul(Va.T, _SIGN_STACK)
        posed = []
        for c in range(len(bs)):
            Vb, bc = plans.axes("B", ibs[c // nb], branches[c % nb])
            flips = np.matmul(lead, Vb)
            posed.append(np.matmul(bs[c] - bc, flips.transpose(0, 2, 1)) + ac)
        firsts = atom_correspondence_stack(a_coords, np.concatenate(posed), plan, want_rmsd=False)[0]
        firsts = [list(firsts[8 * c:8 * c + 8]) for c in range(len(bs))]
    starts = []
    for c, first in enumerate(firsts):
        started = set()
        for perm in first:
            start = perm.tobytes()
            if start not in started:                       # same start -> same ICP trajectory; skip
                started.add(start)
                starts.append((c, perm))
    out = [{} for _ in bs]
    settled = []
    fixed = {}            # trajectories that converge together are corrected once: a pure function
    for (c, _), (R, t, r, perm) in zip(starts, _icp_stack(a_coords, bs, plan, starts, iters),
                                       strict=True):
        if plan.topo is not None and r < tol:
            known = (id(plan), perm.tobytes())             # as in assign_shell: sound at any pose
            if known not in plans.sound_maps:
                ta, tb = plan.topo
                if tb.linked[perm[ta.bi], perm[ta.bj]].all():
                    plans.sound_maps.add(known)
                else:
                    key = (c, known[1], R.tobytes(), t.tobytes(), r)
                    got = fixed.get(key)
                    if got is None:
                        got = fixed[key] = _bond_preserving_seed(
                            a_coords, bs[c], plan, R, t, r, perm, tol,
                            plans.pin_memo.setdefault(id(plan), {}))
                    R, t, r = got
        settled.append((c, R, t, r))
    rounded = np.round(np.array([s[1] for s in settled]), 1).reshape(-1, 9).tolist()
    for (c, R, t, r), turn in zip(settled, rounded, strict=True):
        key = (round(r, 3), *turn)
        distinct = out[c]
        if key not in distinct:
            distinct[key] = (R, t, r)
    kept = [sorted(distinct.values(), key=_seed_rmsd)[:max_seeds] for distinct in out]
    return [dict(zip(branches, kept[k:k + nb], strict=True)) for k in range(0, len(kept), nb)]


def _seed_rmsd(seed):
    return seed[2]


def serial_central_seeds(plans: Plans, ia: int, ib: int, invert: bool, iters, max_seeds, tol):
    """stacked_central_seeds for one chirality, one ICP trajectory at a time (any plan)."""
    a_coords = plans.A.molecules[ia].coords
    b = plans.B.molecules[ib].coords
    if invert:
        b = -b
    plan = plans.get(ia, ib)
    perms = plans.perms(ia, ib)
    if not perms:                                          # large molecule: principal-axis seeds
        (Va, ac), (Vb, bc) = plans.axes("A", ia), plans.axes("B", ib, invert)
        bc_b = b - bc                                      # the same for all eight sign flips
        perms = [atom_correspondence(a_coords, bc_b @ (Va.T @ S @ Vb).T + ac, plan)[0]
                 for S in _SIGN_SEEDS]
    distinct = {}
    started = set()
    fits, steps = {}, {}                                   # ICP memo shared by these trajectories
    fixed = {}                                             # corrections, by converged overlay
    for perm in perms:
        start = perm.tobytes()
        if start in started:                               # same start -> same ICP trajectory; skip
            continue
        started.add(start)
        R, t, r, perm = _icp(a_coords, b, plan, perm, iters, fits, steps)
        if plan.topo is not None and r < tol:
            key = (perm.tobytes(), R.tobytes(), t.tobytes(), r)
            got = fixed.get(key)
            if got is None:
                got = fixed[key] = _bond_preserving_seed(a_coords, b, plan, R, t, r, perm, tol,
                                                         plans.pin_memo.setdefault(id(plan), {}))
            R, t, r = got
        key = (round(r, 3), *np.round(R, 1).ravel().tolist())
        if key not in distinct:
            distinct[key] = (R, t, r)
    return sorted(distinct.values(), key=lambda s: s[2])[:max_seeds]


def maps_ahead(plans: Plans, ia: int, ibs) -> None:
    """Fill plans.maps(ia, ib) for the B molecules of ``ibs`` that isometry_seeds will ask it
    for, in one stacked search."""
    a = plans.A.molecules[ia]
    if a.n_atoms < 4:
        return
    todo = []
    for ib in ibs:
        if (ia, ib) in plans.map_memo or plans.B.molecules[ib].n_atoms != a.n_atoms:
            continue
        plan = plans.get(ia, ib)
        if plan.topo is not None and not plan.classes:
            continue                            # isometry_seeds does not look at these
        todo.append(ib)
    if len(todo) < 2:
        return
    lab_a = plans.labels("A", ia)
    anchors = plans.A.cache.get(("anchors", ia))
    if anchors is None:
        anchors = plans.A.cache[("anchors", ia)] = anchor_atoms(a.coords, lab_a)
    found = isometry_maps_many(a.coords, lab_a, anchors,
                                [(plans.B.molecules[ib].coords, plans.labels("B", ib)) for ib in todo])
    for ib, maps in zip(todo, found, strict=True):
        plans.map_memo[(ia, ib)] = maps


def isometry_seeds(plans: Plans, ia: int, ib: int, invert: bool, base) -> list:
    """Central overlays from isometry_maps that the axis/permutation seeds cannot reach.

    A molecule with a C3 or higher axis has a degenerate inertia tensor, so the 8 principal-axis
    sign flips sample only a few of its orientations and the packing match is missed outright
    (ferrocene, a cage, hexasubstituted arenes). Maps supply the rest exactly.
    """
    plan = plans.get(ia, ib)
    if plan.topo is not None and not plan.classes:
        # Every atom is alone in its topological class: the one bond-preserving atom map is the
        # seed already in hand, and any other near-isometry would overlay non-bonded atoms.
        return []
    found = plans.maps(ia, ib)
    if not found:
        return []
    # A function of the central pair, the chirality and the seeds it is filtered against (themselves
    # memoized, so their identity names them): the neighbour anchors ask for the same central pair once
    # per shell member that is a copy of the same molecule.
    memo = (ia, ib, invert, id(base))
    seeds = plans.isometry_memo.get(memo)
    if seeds is not None:
        return seeds[1]
    seeds = []
    known = [(Rs, ts) for Rs, ts, _ in base]
    stack = np.array([Rs for Rs, _ in known]) if known else np.empty((0, 3, 3))
    for proper, improper in found:
        R, t, r = improper if invert else proper
        if r >= SEED_RMSD_CAP:
            continue
        # a map landing on an already-converged pose (~1 deg, 0.1 A) refines into the same basin.
        # The rotation test is the selective one, so it is taken against every known pose at once
        # and only the handful that pass it are measured for translation.
        close = np.abs(stack - R).max(axis=(1, 2)) < SAME_POSE_ROTATION
        if any(np.linalg.norm(t - known[j][1]) < SAME_POSE_SHIFT for j in np.flatnonzero(close)):
            continue
        seeds.append((R, t, r))
        known.append((R, t))
        stack = np.concatenate((stack, R[None]))
    plans.isometry_memo[memo] = (base, seeds)     # ``base`` is held so that its id stays its own
    return seeds
