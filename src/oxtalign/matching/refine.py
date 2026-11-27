"""Refinement of one candidate pose into an overlay of the shell: trimmed ICP, then the report.

`refine` alternates the assignment of the shell at the current pose (assignment.py) with a Kabsch
fit over the molecules inside the inlier tolerance, following a schedule of tolerances that ends on
``mol_rmsd_tol``. It reports the pose that matched the most molecules, which is not always the
fixed point. `climb` is the near-miss hill climb a rescue adds; `better` orders two results.
"""
from __future__ import annotations

import math

import numpy as np

from ..align import kabsch, kabsch_target, radius_of_gyration, rmsd
from ..model import ComparisonResult
from .assignment import Shell, assign_shell, narrowed
from .constants import CLIMB_ROUNDS, CLIMB_TRIES, CONVERGED, IMAGE_REACH, NEAR_BAND, TIE
from .images import ImageTable, Neighbourhood


class RefinementContext:
    """What the refinements of one shell against one set of B images share.

    A refinement is a chain of pure functions: the assignment at a pose, the fit of an assignment.
    The rescue of an incomplete overlay restarts from poses already refined and mostly stays on
    them or returns to them (three quarters of its refinements end on an overlay already in hand),
    so the chain is memoized: an assignment by the bytes of its pose and its tolerance -- and, at a
    pose already assigned for a wider tolerance, derived from that (see narrowed) -- and a fit by
    the identity of the assignment it fits. Every value is the one the unmemoized chain computes.
    """

    __slots__ = ("env", "mismatch", "poses", "fits", "climbs")

    def __init__(self, env, mismatch):
        self.env, self.mismatch = env, mismatch
        self.poses = {}           # pose bytes -> [{tolerance: assignment}, widest clean note]
        self.fits = {}            # id(assignment) -> [assignment, R, t, rmsd of the fit or None]
        self.climbs = {}           # see climb

    def assign(self, R, t, step, ahead=0.0):
        """The assignment at pose (R, t) for the tolerance ``step``. ``ahead`` names a wider
        tolerance the caller will ask for at this pose next: that one is then made first, and
        this one read off it."""
        key = R.tobytes() + t.tobytes()
        entry = self.poses.get(key)
        if entry is None:
            entry = self.poses[key] = [{}, None]
        found = entry[0].get(step)
        if found is None:
            clean = entry[1]
            if ahead > step and (clean is None or clean[0] <= step) and ahead not in entry[0]:
                self.assign(R, t, ahead)
                clean = entry[1]
            if clean is not None and step < clean[0]:
                found = narrowed(clean, step)
            else:
                note = []
                found = assign_shell(self.env, self.mismatch, R, t, step, note)
                if note:
                    entry[1] = (step, found, *note[0])
            entry[0][step] = found
        return found

    def fit(self, shell, found):
        """[assignment, R, t, None]: the Kabsch fit of B's assigned atoms onto A's."""
        fit = self.fits.get(id(found))
        if fit is None:
            rows, A_stack, B_stack = found[0], found[1], found[2]
            if len(A_stack) == shell.atoms and len(rows) == len(shell.sizes):
                # every atom of the shell, in shell order: the same target for every such fit
                target = shell.cache.get("target")
                if target is None:
                    target = shell.cache["target"] = kabsch_target(A_stack)
                R, t = kabsch(B_stack, A_stack, target)
            else:
                R, t = kabsch(B_stack, A_stack)
            fit = self.fits[id(found)] = [found, R, t, None]
        return fit


def _fit_rmsd(fit) -> float:
    """RMSD of a fit over the atoms it fitted, taken once."""
    if fit[3] is None:
        found = fit[0]
        fit[3] = rmsd(found[2] @ fit[1].T + fit[2], found[1])
    return fit[3]


def climb(ctx, found, R, t, tol, reach):
    """Hill-climb a finished overlay: refit with one near miss included, keep it if more match.

    The trimmed iteration stops where refitting on the inliers changes nothing, which says nothing
    about the molecule sitting just outside the tolerance: a pose fitted to the inliers *and* that
    molecule often holds them all (each molecule of a relaxed structure is a little off, and the
    one left out is simply the one the seed happened to favour least). Each molecule within
    ``reach`` is tried in turn, nearest first, and a refit is accepted only if strictly more
    molecules are then inside ``tol``. Returns (assignment, R, t).

    A pure function of the assignment and the pose it stands at, so the climb from an overlay
    that several refinements end on (the two schedules of a rescue start, most often) is made once.
    """
    key = (id(found), R.tobytes() + t.tobytes(), tol, reach)
    known = ctx.climbs.get(key)
    if known is not None:
        return known[1]
    start = found
    for _ in range(CLIMB_ROUNDS):
        wide = ctx.assign(R, t, reach)
        rmsds = wide[3]
        near = sorted((r, k) for k, r in enumerate(rmsds) if r >= tol)[:CLIMB_TRIES]
        if not near:
            break
        stops = np.cumsum(wide[5])
        starts = stops - wide[5]
        inside = [np.arange(starts[k], stops[k]) for k, r in enumerate(rmsds) if r < tol]
        for _, k in near:
            atoms = np.concatenate([*inside, np.arange(starts[k], stops[k])])
            R2, t2 = kabsch(wide[2][atoms], wide[1][atoms])
            again = ctx.assign(R2, t2, tol)
            if len(again[0]) > len(found[0]):
                found, R, t = again, R2, t2
                break
        else:
            break
    ctx.climbs[key] = (start, (found, R, t))      # ``start`` is held so that its id stays its own
    return found, R, t


def refine(shell: Shell, plans, table: ImageTable, hood: Neighbourhood | None, R, t, invert, n, tol,
            max_icp, rmsd_1, schedule=(), reach=0.0, unsettled=None,
            *, overlay=False) -> ComparisonResult:
    """The overlay grown from pose (R, t): trimmed ICP of B (of -B if ``invert``) on A's shell.

    One iteration per entry of ``schedule`` at that inlier tolerance, then at ``tol`` until the fit
    stops changing, ``max_icp`` iterations in all. The result is the assignment at ``tol`` under the
    final pose -- or under the pose visited on the way that matched more molecules, in which case
    ``unsettled`` (a list) gets an entry. ``reach`` > ``tol`` adds the near-miss hill climb.
    ``hood`` limits the B images considered to a central pair's neighbourhood wherever that
    provably loses none; None uses the whole table.

    A result with no molecule matched has status "failed" and a NaN RMSD. Otherwise the status is
    left empty for the caller, and ``radius_of_gyration`` carries B's posed atoms until
    `finish_report` replaces them.
    """
    sign = -1 if invert else 1
    # Restrict B images to the shell neighbourhood under the seed transform (cheap per-iteration cost).
    # R is orthogonal, so ||(sign c) R^T + t - ctr|| == ||sign c - q|| with q = (ctr - t) R: the test
    # needs no per-image matrix product, and squaring both sides removes the square root as well.
    # Only ~6% of the images survive, so gathering by index beats four boolean masks.
    q = (shell.ctr - t) @ R
    limit = 2.0 * shell.radius + IMAGE_REACH
    limit *= limit
    qq = float(q @ q)
    near = None
    local = False
    if hood is not None:
        # The selection below, made from the central pair's neighbourhood when that provably holds
        # every image it can pick (see Neighbourhood). A squared distance within round-off of the limit
        # could fall on the other side when computed on the full table, so then that decides.
        gap = q - sign * hood.centre
        if math.sqrt(float(gap @ gap)) <= hood.reach:
            d2 = hood.sq - (2.0 * sign) * (hood.cent @ q) + qq
            near = np.flatnonzero(d2 <= limit + NEAR_BAND)
            if len(near) and d2[near].max() > limit - NEAR_BAND:
                near = None
            else:
                local = True
    if near is None:
        cent, sq, base, off, spec = table.full
        d2 = sq - (2.0 * sign) * (cent @ q) + qq
        near = np.flatnonzero(d2 <= limit)
    # Everything assign_shell needs that does not depend on (R, t) is a function of the shell, the sign
    # and the images selected: built once, and shared by every refinement that selects the same.
    key = (id(shell), id(hood) if local else None, sign, near.tobytes())
    ctx = table.contexts.get(key)
    if ctx is None:
        if local:
            b_cent = (hood.neg_cent if invert else hood.cent)[near]
            b_off = (hood.neg_off if invert else hood.off)[near]
            b_base, b_spec = hood.base[near], hood.spec[near]
        else:
            b_cent, b_off = sign * cent[near], sign * off[near]
            b_base, b_spec = base[near], spec[near]
        if shell.single == table.single:   # single-species pair: nothing to mask
            spec_mismatch = None
        else:
            spec_mismatch = shell.spec[:, None] != b_spec[None, :]   # constant across the iterations
            if not spec_mismatch.any():
                spec_mismatch = None
        ctx = table.contexts[key] = RefinementContext(
            (shell, shell.bases, plans, b_cent, b_base.tolist(), b_off, plans.b_keys,
             *plans.b_stack(sign), {}), spec_mismatch)

    # A seed whose central molecule is exact but whose neighbours sit 1-2 A off has a single inlier,
    # and a Kabsch fit over one molecule reproduces its own pose, so the trimmed ICP cannot move.
    # The first iterations therefore fit a wider set of molecules; the match itself is unchanged,
    # because the assignment below is always recomputed at `tol` under the final pose.
    prev = np.inf
    last = final = wide = None
    peak = None                          # the best pose visited: (molecules within tol, their msd, R, t)
    for step in schedule + (tol,) * max(1, max_icp - len(schedule)):
        step = max(step, tol)
        found = ctx.assign(R, t, step)
        rows, B_stack = found[0], found[2]
        if not rows:
            break
        # The trimmed iteration is not monotone: refitting on the inliers of a pose can push one of
        # them out again. Every pose visited is an overlay in its own right, so remember the one
        # that matched most (then closest) and report it if the fixed point ends up worse.
        count = msd = 0
        for r, size in zip(found[3], found[5], strict=True):
            if r < tol:
                count += 1
                msd += size * r * r
        if peak is None or count > peak[0]:
            peak = (count, msd, R, t)
        if step == tol and last is not None and (found is last or (
                rows == last[0] and B_stack.shape == last[2].shape and (B_stack == last[2]).all())):
            # The same atoms as the last fit: the fit, its pose and therefore this assignment
            # would all repeat exactly, and the loop below would stop on a zero RMSD change and
            # recompute this very assignment as the final one.
            final = found
            break
        last = found
        fit = ctx.fit(shell, found)
        R, t = fit[1], fit[2]
        if step != tol:
            # The RMSD of this fit matters only as the previous value of the convergence test
            # below; it is taken there, if the iteration gets that far.
            wide = fit
            continue
        if wide is not None:
            prev = _fit_rmsd(wide)
            wide = None
        cur = _fit_rmsd(fit)
        if abs(prev - cur) < CONVERGED:
            break
        prev = cur

    # (a rescue goes on to ask for the near misses of its final pose: see climb)
    found = final if final is not None else ctx.assign(R, t, tol, reach)
    if peak is not None and peak[0] > len(found[0]):
        R, t = peak[2], peak[3]
        found = ctx.assign(R, t, tol, reach)
        if unsettled is not None:
            unsettled.append(True)       # not a fixed point: the caller may want to refine it further
    if reach > tol and 0 < len(found[0]) < len(shell.sizes):
        before = len(found[0])
        found, R, t = climb(ctx, found, R, t, tol, reach)
        if unsettled is not None and len(found[0]) > before:
            unsettled.append(True)
    rows, A_stack, B_stack, per_mol, isos, counts = found
    if not rows:
        return ComparisonResult(float("nan"), n, 0, "failed", rmsd_1=rmsd_1, rmsd_capped=tol)
    B_stack = B_stack @ R.T + t          # the sign is already folded into the stack
    # Capped score: every shell molecule counts, weighted by its atoms, with its squared deviation
    # capped at tol^2 -- the cap is what an unmatched (or missing) molecule contributes.
    sizes = shell.sizes
    atoms = sum(sizes) + (n - len(sizes)) * sizes[0]      # a shell short of n is padded at the cap
    missing_atoms = atoms
    matched_sse = 0.0
    for ri, r in zip(rows, per_mol, strict=True):
        missing_atoms -= sizes[ri]
        matched_sse += sizes[ri] * r * r
    capped = matched_sse + missing_atoms * tol * tol
    differ = len(isos) - sum(isos)
    transform = np.zeros((4, 4))         # [[R, t], [0, 1]]
    transform[:3, :3] = R
    transform[:3, 3] = t
    transform[3, 3] = 1.0
    result = ComparisonResult(
        rmsd_n=rmsd(A_stack, B_stack), n=n, n_matched=len(per_mol), status="",
        per_molecule_rmsd=sorted(per_mol),
        transform=transform,
        radius_of_gyration=(shell.rg, B_stack),          # the posed atoms: see finish_report
        rmsd_1=rmsd_1, inverted=invert, rmsd_capped=math.sqrt(capped / atoms),
        bond_preserving=None if plans.topology == "ignore" else differ == 0,
        graphs_differ=0 if plans.topology == "ignore" else differ)
    if overlay:
        result._overlay_context = (ctx, tol)
    return result


def finish_report(res: ComparisonResult) -> None:
    """Fill in what only the reported overlay needs: the radius of gyration of B's matched atoms,
    which refine leaves as the posed coordinates themselves."""
    rg_a, posed = res.radius_of_gyration
    res.radius_of_gyration = (rg_a, radius_of_gyration(posed))
    if hasattr(res, "_overlay_context"):
        ctx, tol = res._overlay_context
        del res._overlay_context
        partners = {}
        transform = res.transform
        assign_shell(ctx.env, ctx.mismatch, transform[:3, :3], transform[:3, 3], tol,
                     partners=partners)
        res._overlay_partners = partners


def better(res: ComparisonResult, best: ComparisonResult | None) -> bool:
    """Does ``res`` beat ``best``? More molecules matched, then an RMSD lower by more than TIE. A
    result without an RMSD never does; one with an RMSD beats None."""
    if res is None or np.isnan(res.rmsd_n):
        return False
    if best is None:
        return True
    if res.n_matched != best.n_matched:
        return res.n_matched > best.n_matched
    # equal up to round-off is a tie, and the earlier candidate keeps it
    return res.rmsd_n < best.rmsd_n - TIE
