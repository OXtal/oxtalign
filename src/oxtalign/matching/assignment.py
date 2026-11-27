"""Which B image each molecule of A's shell is overlaid on at one pose, and with which atoms.

`Shell` is A's n-molecule shell around one central molecule, in the array forms the overlay needs.
`assign_shell` pairs its molecules with B images at a pose (R, t) -- nearest centroids, the
Hungarian solver only where those collide -- and finds each pair's atom correspondence. The
molecules overlaid within the given tolerance are returned as an *assignment*:

    (shell rows, A atoms (m, 3), B atoms (m, 3) unposed, per-molecule RMSDs, isomorphic flags, atom counts)

`narrowed` reads the assignment for a smaller tolerance off one made at the same pose.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..align import _cdist, _row_sums, radius_of_gyration
from .constants import NO_PARTNER
from .correspondence import atom_correspondence
from .topology import min_rmsd_isomorphism

NOTHING = ([], None, None, [], [], [])       # the assignment that matches no molecule
_DENSE_CENTROID_PAIRS = 32_768               # prune unreachable image columns above this size


class Shell:
    """A's shell around one central molecule, in the forms the refinement needs. Built once per
    central molecule and shared by every seed grown from it."""

    __slots__ = ("coords", "keys", "bases", "cent", "spec", "single", "ctr", "radius", "rg", "sizes",
                 "atoms", "stack", "pos", "rows", "cache", "offsets")

    def __init__(self, struct, images, spec):
        mols = struct.molecules
        self.bases = [base for base, _ in images]
        self.coords = [mols[base].coords + offset for base, offset in images]
        self.keys = [mols[base].species_key for base in self.bases]
        self.spec = spec
        # the shell's one species code, or -2 (never equal to ImageTable.single)
        self.single = int(spec[0]) if len(spec) and (spec == spec[0]).all() else -2
        self.sizes = [len(c) for c in self.coords]
        self.atoms = sum(self.sizes)
        by_n: dict[int, list] = {}
        self.pos = []
        for c in self.coords:
            rows = by_n.setdefault(len(c), [])
            self.pos.append(len(rows))
            rows.append(c)
        self.stack = {n: np.array(v) for n, v in by_n.items()}      # n_atoms -> (k, n, 3)
        # Each molecule's centroid, as its own coords.mean(axis=0) gives it: the same running sum
        # over its atoms, taken for a whole stack at once.
        cents = {n: np.add.reduce(stack, axis=1) / n for n, stack in self.stack.items()}
        if len(cents) == 1:
            (self.cent,) = cents.values()
        else:
            self.cent = np.array([cents[n][p] for n, p in zip(self.sizes, self.pos, strict=True)])
        self.ctr = self.cent.mean(axis=0)
        self.radius = float(np.linalg.norm(self.cent - self.ctr, axis=1).max())
        self.rg = radius_of_gyration(np.vstack(self.coords))
        self.rows = np.arange(len(images))
        self.offsets = [offset for _, offset in images]
        self.cache = {}                                             # id(plan) -> constants of assign_shell


def _first(item):
    return item[0]


def assign_shell(env, spec_mismatch, R, t, max_rmsd, note=None, *, partners=None):
    """Molecule assignment (same species) with per-molecule atom correspondence, at one pose.

    Returns (rows, A_stack, B_stack, rmsds, isomorphic, atom counts) for the shell molecules
    overlaid within ``max_rmsd``, in shell order: their indices, their stacked coordinates, the
    stacked raw (sign-folded, unposed) coordinates of the B atoms they correspond to, and one RMSD
    / flag / size per molecule. Only matched atoms are stacked (all, unless atom counts differ).

    ``env`` bundles everything used here that does not depend on (R, t); refine builds it once per
    set of B images and calls this once per iteration.

    Molecules are assigned by centroid distance. If every shell centroid's nearest image is a
    different one, that is the optimal assignment and the Hungarian solver is skipped. The atom
    correspondences of all molecule pairs that share a plan (every pair, when the crystal has one
    molecule per asymmetric unit) are then found together: one stacked distance computation and
    the nearest-atom shortcut of atom_correspondence, with the Hungarian solver left for the pairs
    where nearest atoms collide and that the lower bound has not already put beyond ``max_rmsd``.

    ``note``, a list, asks for what narrowed needs to give the assignment at this same pose for
    a smaller ``max_rmsd`` without computing anything: appended to only when every molecule's
    outcome here is a function of the pose alone (see narrowed).

    When given a dictionary, ``partners`` records each assigned shell row's B molecule index,
    sign-folded lattice offset and RMSD, for reconstruction of the reported overlay.
    """
    (shell, shell_bases, plans, sb_cent, b_base, sb_off, b_keys, b_stack, b_pos, raws) = env
    plain = note is not None      # so far, nothing below has depended on max_rmsd except as a cut
    solved = None                 # shell row -> (lower bound, atoms) of the collisions solved
    posed_cent = sb_cent @ R.T + t
    k, images = len(shell.cent), len(posed_cent)
    selected = None
    if plans.exact_species and k * images >= _DENSE_CENTROID_PAIRS:
        # Every matchable centroid is in this sphere. Keep the original column order so
        # argmin breaks nearest-image ties identically to the full distance matrix.
        away = posed_cent - shell.ctr
        selected = np.flatnonzero(np.einsum("ij,ij->i", away, away) <= (shell.radius + max_rmsd + 1e-6)**2)
        posed_cent = posed_cent[selected]
        if spec_mismatch is not None:
            spec_mismatch = spec_mismatch[:, selected]
    if not len(posed_cent):
        return NOTHING
    cost = _cdist(shell.cent, posed_cent)
    if spec_mismatch is not None:            # None == single species on both sides: nothing to mask
        np.copyto(cost, NO_PARTNER, where=spec_mismatch)
    cols = cost.argmin(axis=1)
    cl = (cols if selected is None else selected[cols]).tolist()
    cv = cost[shell.rows, cols].tolist()
    if plans.exact_species:
        # A complete atom map cannot bring a molecule's RMSD below its centroid distance, so a
        # molecule with no image inside ``max_rmsd`` matches nothing at this pose. It must not take
        # part in the assignment either: minimising the summed distance over every row would let
        # it take the image a matchable molecule needs.
        live = [r for r in range(k) if cv[r] < max_rmsd]
        if len({cl[r] for r in live}) == len(live):
            rl, cl, cv = live, [cl[r] for r in live], [cv[r] for r in live]
        else:
            plain = False
            sub = cost[live]
            np.copyto(sub, NO_PARTNER, where=sub >= max_rmsd)
            if selected is not None:
                # Keep even the unavailable columns for the solver's deterministic tie break.
                full = np.full((len(live), images), NO_PARTNER)
                full[:, selected] = sub
                sub = full
            rows, cols = linear_sum_assignment(sub)
            rl, cl, cv = [live[r] for r in rows.tolist()], cols.tolist(), sub[rows, cols].tolist()
    elif len(set(cl)) == k:
        plain = False
        rl = range(k)
    else:
        plain = False
        rows, cols = linear_sum_assignment(cost)
        rl, cl, cv = rows.tolist(), cols.tolist(), cost[rows, cols].tolist()
    groups: dict[int, tuple] = {}
    get, known = plans.get, plans.plan_memo
    shell_keys = shell.keys
    for ri, ci, c in zip(rl, cl, cv, strict=True):
        if c >= NO_PARTNER:
            continue
        base = b_base[ci]
        # With every atom present, molecular RMSD is bounded below by centroid distance. Avoid the
        # atom assignment -- and the image's coordinates -- when that bound already excludes the
        # pair. Different formulas may be compared under allow_partial; their matched-atom centroid
        # need not obey this bound.
        if c >= max_rmsd and shell_keys[ri] == b_keys[base]:
            continue
        plan = known.get((shell_bases[ri], base))
        if plan is None:
            plan = get(shell_bases[ri], base)
        group = groups.get(id(plan))
        if group is None:
            group = groups[id(plan)] = (plan, [], [], [])
        group[1].append(ri)
        group[2].append(ci)
        group[3].append(base)
    if not groups:
        return NOTHING
    parts = []                    # (rows, A (j, n, 3) or list, B likewise, rmsds, isomorphic, n)
    limit = max_rmsd * max_rmsd
    shell_coords = shell.coords
    for plan, ris, cis, bases in groups.values():
        n = plan.n_atoms
        m = len(ris)
        batched = (plan.complete and (plan.block is not None or not plan.classes)
                   and plans.B.molecules[bases[0]].n_atoms == n)
        if not batched:                      # a partial plan (unequal atom counts): one at a time
            plain = False
            for ri, ci, base in zip(ris, cis, bases, strict=True):
                # sign * (coords + offset) == (sign * coords) + (sign * offset) exactly for
                # sign = +-1 (negation and round-to-nearest are both sign symmetric), so the stacks
                # hold sign-folded coordinates and only the 3-vector offset is added per image.
                raw = b_stack[plans.B.molecules[base].n_atoms][b_pos[base]] + sb_off[ci]
                perm, r = atom_correspondence(shell_coords[ri], raw @ R.T + t, plan)
                if r < max_rmsd:
                    if partners is not None:
                        partners[ri] = (base, sb_off[ci], r)
                    if plan.complete:
                        parts.append(([ri], shell_coords[ri][None], raw[perm][None], [r], False, n))
                    else:
                        keep = perm >= 0
                        parts.append(([ri], shell_coords[ri][keep][None], raw[perm[keep]][None], [r],
                                      False, int(keep.sum())))
            continue
        A = shell.stack[n]
        whole = m == len(A)       # every shell molecule of this size, in order: nothing to gather
        pre = None
        if plan.classes:
            # Squared distances over the multi-atom classes as |a|^2 + |b|^2 - 2 a.b, taken about
            # the shell centre to keep the cancellation small; everything on A's side of it is
            # constant for the shell. They only rank candidates and feed the lower bound: the RMSD
            # below is taken from the coordinates themselves.
            pre = shell.cache.get(id(plan))
            if pre is None:
                xa = A[:, plan.order_a] - shell.ctr
                pre = shell.cache[id(plan)] = (
                    -2.0 * xa, np.einsum("kqi,kqi->kq", xa, xa)[:, :, None] + plan.block,
                    np.arange(len(xa))[:, None] * n)
        if not whole:
            # the same few subsets of the shell come back pose after pose: gathered once each
            part = shell.cache.get((id(plan), *ris))
            if part is None:
                pos = [shell.pos[ri] for ri in ris]
                part = shell.cache[(id(plan), *ris)] = (
                    (A[pos], pre[0][pos], pre[1][pos]) if pre is not None else (A[pos], None, None))
            A, pre_a, pre_b = part
        elif pre is not None:
            pre_a, pre_b = pre[0], pre[1]
        # The images' raw coordinates do not depend on the pose, and the iterations of a refinement
        # mostly pick the same images.
        picked = (n, *cis)
        raw = raws.get(picked)
        if raw is None:
            raw = b_stack[n][[b_pos[base] for base in bases]]
            raw += sb_off[cis][:, None, :]
            raws[picked] = raw
        posed = raw @ R.T
        posed += t
        todo = perm = None
        if pre is not None:
            xb = posed[:, plan.order_b]
            xb -= shell.ctr
            d = pre_a @ xb.transpose(0, 2, 1)
            d += pre_b
            d += np.einsum("mqi,mqi->mq", xb, xb)[:, None, :]
            near = d.argmin(axis=2)
            perm = np.empty((m, n), dtype=np.intp)
            perm[:] = plan.template
            perm[:, plan.order_a] = plan.order_b[near]
            near.sort(axis=1)
            clash = (near != plan.slots).any(axis=1)
            if clash.any():
                todo = np.flatnonzero(clash)
                floor = d.min(axis=2).sum(axis=1)
            flat = perm + pre[2][:m]
            matched = posed.reshape(-1, 3)[flat]
        else:
            matched = posed[:, plan.template]
        diff = A - matched
        diff *= diff
        dev = _row_sums(diff)                            # squared deviation of every atom
        rr = np.add.reduce(dev, axis=1)
        rr /= n
        rmsds = np.sqrt(rr).tolist()
        if todo is not None:
            # Nearest atoms collide: the true assignment costs at least the single-member classes
            # plus every other atom's nearest candidate. Solve only if that can still be an inlier.
            single = plan.single_a
            lower = floor[todo]
            if len(single):
                lower = lower + np.add.reduce(dev[todo][:, single], axis=1)
            for j, lb in zip(todo.tolist(), lower.tolist(), strict=True):
                if lb >= limit * n:
                    rmsds[j] = np.inf
                    continue
                perm[j], rmsds[j] = atom_correspondence(shell_coords[ris[j]], posed[j], plan)
                flat = None
                if plain:
                    if solved is None:
                        solved = {}
                    solved[ris[j]] = (lb, n)
        keep = [j for j in range(m) if rmsds[j] < max_rmsd]
        if not keep:
            continue
        topo = plan.topo
        if topo is not None:
            pk = (perm if len(keep) == m else perm[keep]) if perm is not None else plan.template[None, :]
            # The class-wise assignment is the cheapest colour-preserving map, hence a lower bound
            # on every isomorphism: only a molecule it puts inside the tolerance needs checking.
            # Whether a correspondence preserves the bonds does not depend on the pose, and the
            # same correspondences come back iteration after iteration: remember the sound ones.
            known = (id(plan), pk.tobytes())
            if known not in plans.sound_maps:
                sound = topo[1].linked[pk[:, topo[0].bi], pk[:, topo[0].bj]].all(axis=1)
                if sound.all():
                    plans.sound_maps.add(known)
                else:
                    plain = False             # the correction is searched within max_rmsd
                    for j, fine in zip(list(keep), sound.tolist(), strict=True):
                        if not fine:
                            pins = plans.pin_memo.get(id(plan))
                            if pins is None:
                                pins = plans.pin_memo[id(plan)] = {}
                            fixed, rmsds[j] = min_rmsd_isomorphism(shell_coords[ris[j]], posed[j], *topo,
                                                           max_rmsd, pins=pins)
                            if fixed is None:
                                keep.remove(j)
                            else:
                                perm[j] = fixed
                                flat = None
                    if not keep:
                        continue
        if perm is None:
            moved = raw[:, plan.template]
        else:
            moved = raw.reshape(-1, 3)[flat if flat is not None else perm + pre[2][:m]]
        if len(keep) == m:
            parts.append((ris, A, moved, rmsds, topo is not None, n))
        else:
            parts.append(([ris[j] for j in keep], A[keep], moved[keep], [rmsds[j] for j in keep],
                          topo is not None, n))
        if partners is not None:
            for j in keep:
                partners[ris[j]] = (bases[j], sb_off[cis[j]], rmsds[j])
    if plain:
        note.append((dict(zip(rl, cv, strict=True)), solved))
    if not parts:
        return NOTHING
    if len(parts) == 1:
        rows, A, moved, rmsds, iso, n = parts[0]
        return (rows, A.reshape(-1, 3), moved.reshape(-1, 3), rmsds, [iso] * len(rows),
                [n] * len(rows))
    # several plans (Z' > 1, several species): interleave their molecules back into shell order
    if len({part[1].shape[1] for part in parts}) == 1 == len({part[2].shape[1] for part in parts}):
        # equal atom counts: stack the parts and reorder the molecules in one gather each
        rows = [ri for part in parts for ri in part[0]]
        order = sorted(range(len(rows)), key=rows.__getitem__)
        rmsds = [r for part in parts for r in part[3]]
        isos = [part[4] for part in parts for _ in part[0]]
        return ([rows[o] for o in order],
                np.concatenate([part[1] for part in parts])[order].reshape(-1, 3),
                np.concatenate([part[2] for part in parts])[order].reshape(-1, 3),
                [rmsds[o] for o in order], [isos[o] for o in order], [parts[0][5]] * len(rows))
    items = sorted(((ri, a, b, r, iso, n) for rows, A, moved, rmsds, iso, n in parts
                    for ri, a, b, r in zip(rows, A, moved, rmsds, strict=True)), key=_first)
    return ([i[0] for i in items], np.concatenate([i[1] for i in items]),
            np.concatenate([i[2] for i in items]), [i[3] for i in items], [i[4] for i in items],
            [i[5] for i in items])


def narrowed(clean, step):
    """The assignment at a pose for the tolerance ``step``, from the one made there for a wider
    tolerance: exactly what assign_shell would return, without any geometry.

    ``clean`` is (wider tolerance, its assignment, {shell row: centroid distance}, {shell row:
    (lower bound, atoms)} of the collisions solved), as assign_shell notes it when every molecule's
    outcome was a function of the pose alone: each shell centroid's nearest image a different one
    (so the molecule pairs are the same for any smaller tolerance, which only drops rows), every
    pair overlaid by the stacked path, and no correspondence in need of a bond-preserving
    correction (whose search is bounded by the tolerance). The tolerance then acts as three cuts,
    made here in the order assign_shell makes them: the centroid distance, the lower bound of a
    colliding pair, and the RMSD itself. A molecule that failed one of them at the wider tolerance
    fails it at the narrower.
    """
    _, found, centroid, solved = clean
    rows, A, B, rmsds, isos, counts = found
    limit = step * step
    keep = []
    for k, (ri, r) in enumerate(zip(rows, rmsds, strict=True)):
        if r < step and centroid[ri] < step:
            if solved is not None:
                bound = solved.get(ri)
                if bound is not None and bound[0] >= limit * bound[1]:
                    continue
            keep.append(k)
    if len(keep) == len(rows):
        return found
    if not keep:
        return NOTHING
    stops = np.cumsum(counts)
    atoms = np.concatenate([np.arange(stops[k] - counts[k], stops[k]) for k in keep])
    return ([rows[k] for k in keep], A[atoms], B[atoms], [rmsds[k] for k in keep],
            [isos[k] for k in keep], [counts[k] for k in keep])
