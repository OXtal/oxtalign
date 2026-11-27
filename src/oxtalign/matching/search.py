"""Search orchestration: which candidates are refined, in which order, and what is reported.

`compare_structures` is the entry point. One directed comparison (`_Search`) runs these stages; the
``search`` tier (constants.TIERS) decides which of them an incomplete match gets:

1. *first pass* -- one central molecule per conformer on each side; the seeds of every central pair
   are screened and refined best screen first (`sweep`);
2. *rescue of the best* -- the best incomplete overlay of each chirality is refined again from its
   own pose with a wide start (`rescue`);
3. *site pass* -- the environment-distinct sites of B, then of A, as further central molecules;
4. *neighbour anchors* -- seeds that put B's central molecule on a neighbour of A's central one;
5. *rescue of the top few* incomplete overlays, each followed by the near-miss hill climb.

Stages 1-2 are ``"standard"``; ``"exhaustive"`` runs all five. Whatever the tier, the
reported overlay is one a refinement actually evaluated at ``mol_rmsd_tol``.
"""
from __future__ import annotations

import operator

import numpy as np

from ..cluster import nearest_shell_images
from ..model import ComparisonResult, Structure
from .assignment import Shell
from .candidates import central_candidates, distinct_sites, element_count_distance, primary_species
from .centroids import centroid_seeds
from .constants import (
    CLIMB_REACH,
    MAX_SITE_PAIRS,
    MIN_VOLUME_PER_ATOM,
    ORDER_DECIMALS,
    PARTIAL_SPECIES_FRACTION,
    RESCUE_SCHEDULES,
    SAME_POSE_ROTATION,
    SAME_POSE_SHIFT,
    SCREEN_SLACK,
    TIERS,
)
from .images import ImageTable, screen_scores
from .plans import Plans
from .refine import better, finish_report, refine
from .seeding import central_seeds, isometry_seeds, maps_ahead, seed_ahead
from .symmetry import as_proper, improper_symmetry, nearest_molecule, symmetry_listed


def compare_structures(A: Structure, B: Structure, *, n: int = 15, allow_inversion: bool = False,
                       mol_rmsd_tol: float = 1.0, match_fraction: float = 0.5,
                       max_central: int = 6, max_icp: int = 8,
                       allow_partial: bool = False,
                       refine_schedule: tuple[float, ...] = (1.5,),
                       topology: str = "auto", symmetric: bool = False,
                       search: str = "standard", _overlay: bool = False) -> ComparisonResult:
    """RMSD_n of B against the n-molecule shell of A. See ``oxtalign.compare`` for the options.

    The shell is A's, so the result depends on the direction. ``symmetric`` runs both directions
    and keeps the better (more molecules matched, then lower RMSD); the transform still maps B onto
    A, and ``anchor`` says whose shell was matched. ``max_central`` caps the conformers tried as the
    central molecule on each side and ``max_icp`` the iterations of one shell refinement.

    Deterministic: the same inputs give the same result, bit for bit, in any process.
    """
    if isinstance(n, (bool, np.bool_)):
        raise ValueError("n must be a positive integer")
    try:
        n = operator.index(n)
    except TypeError as exc:
        raise ValueError("n must be a positive integer") from exc
    if n < 1:
        raise ValueError("n must be a positive integer")
    if topology not in ("auto", "strict", "ignore"):
        raise ValueError(f"topology must be 'auto', 'strict' or 'ignore', not {topology!r}")
    if search not in TIERS:
        raise ValueError(f"search must be one of {tuple(TIERS)}, not {search!r}")
    for side, struct in (("first", A), ("second", B)):
        if struct.cell is not None:
            atoms = sum(m.n_atoms for m in struct.molecules)
            if atoms and struct.cell.volume < MIN_VOLUME_PER_ATOM * atoms:
                # A collapsed cell (overlapping atoms, a near-singular lattice) needs an unbounded
                # number of lattice images to fill a shell: say so instead of exhausting memory.
                return _failed(n, mol_rmsd_tol,
                               f"{side} structure has {struct.cell.volume / atoms:.3g} A^3 per atom "
                               f"(below {MIN_VOLUME_PER_ATOM}): not a molecular crystal")
    kw = dict(n=n, allow_inversion=allow_inversion, mol_rmsd_tol=mol_rmsd_tol,
              match_fraction=match_fraction, max_central=max_central, max_icp=max_icp,
              allow_partial=allow_partial, refine_schedule=refine_schedule, topology=topology,
              search=search, overlay=_overlay)
    res = _compare_directed(A, B, **kw)
    if not symmetric:
        return res
    rev = _compare_directed(B, A, **kw)
    capped = min(res.rmsd_capped, rev.rmsd_capped)
    if better(rev, None if np.isnan(res.rmsd_n) else res):
        res = _reversed(rev, A, B)
    elif np.isnan(res.rmsd_n) and rev.rmsd_1 is not None and (res.rmsd_1 is None
                                                              or rev.rmsd_1 < res.rmsd_1):
        res.rmsd_1 = rev.rmsd_1
    res.rmsd_capped = capped
    return res


def _reversed(rev: ComparisonResult, A: Structure, B: Structure) -> ComparisonResult:
    """A result of compare(B, A), re-expressed for compare(A, B): the transform maps B onto A.

    rev maps A onto B's shell, x_B = R'(s x_A) + t', so x_A = R'^T (s x_B) - s R'^T t'. central_a
    becomes A's molecule lying on B's central one (the transform is shifted by a lattice vector of A
    so that it is a molecule of the stored cell) and central_b records the shell actually matched.
    """
    Rr, tr = rev.transform[:3, :3], rev.transform[:3, 3]
    sign = -1.0 if rev.inverted else 1.0
    R, t = Rr.T, -sign * (Rr.T @ tr)
    centre = B.molecules[rev.central_a].centroid
    ia, shift = nearest_molecule(A, R @ (sign * centre) + t, None)
    t = t - shift
    if hasattr(rev, "_overlay_partners"):
        rev._overlay_transform = rev.transform
    rev.transform = np.block([[R, t[:, None]], [np.zeros(3), 1.0]])
    rev.radius_of_gyration = rev.radius_of_gyration[::-1]
    rev.central_b, rev.central_a, rev.anchor = rev.central_a, ia, "b"
    return rev


def _failed(n: int, tol: float, message: str, rmsd_1=None) -> ComparisonResult:
    return ComparisonResult(float("nan"), n, 0, "failed", rmsd_1=rmsd_1, rmsd_capped=tol, message=message)


def _pair_species(A: Structure, B: Structure, allow_partial: bool):
    """(primary species of A, the B species it is matched to, {B species: the A species it stands
    for}), or None when B has no counterpart of A's primary species.

    The shell is anchored on A's main component and only that has to be present in B (not the whole
    species multiset): minor-solvent or disorder drift between determinations is tolerated, and
    molecules of a species absent from B simply go unmatched. With ``allow_partial`` the primary
    species may also pair with the B species closest in element counts, if they differ by at most
    PARTIAL_SPECIES_FRACTION of its atoms. ``species_key`` may be an opaque identity, so the
    comparison is made on the molecules' elements, never by parsing the key.
    """
    species_b = {m.species_key for m in B.molecules}
    primary = primary_species(A)
    stands_for = {key: key for key in species_b}
    if primary in species_b:
        return primary, primary, stands_for
    if not allow_partial:
        return None

    def representative(struct, key):
        return next(m for m in struct.molecules if m.species_key == key)

    molecule = representative(A, primary)
    primary_b = min(species_b,
                    key=lambda key: (element_count_distance(molecule, representative(B, key)), key))
    if (element_count_distance(molecule, representative(B, primary_b))
            > PARTIAL_SPECIES_FRACTION * molecule.n_atoms):
        return None
    stands_for[primary_b] = primary
    return primary, primary_b, stands_for


def _compare_directed(A: Structure, B: Structure, *, n, allow_inversion, mol_rmsd_tol,
                      match_fraction, max_central, max_icp, allow_partial, refine_schedule,
                      topology, search, overlay=False) -> ComparisonResult:
    """One direction: A's shell searched for in B."""
    species = _pair_species(A, B, allow_partial)
    if species is None:
        return _failed(n, mol_rmsd_tol, f"main component {primary_species(A)} not in other structure")
    best = _Search(A, B, species, n=n, allow_inversion=allow_inversion, tol=mol_rmsd_tol,
                   max_central=max_central, max_icp=max_icp, schedule=refine_schedule,
                   topology=topology, tier=TIERS[search], overlay=overlay).run()
    if best.status != "failed":
        need = int(np.ceil(n * match_fraction))
        best.status = "full" if best.n_matched >= n else ("partial" if best.n_matched >= need else "failed")
    return best


def _candidate_order(candidate):
    # equivalent overlays (a centrosymmetric crystal's proper and inverted fits) differ in rmsd_1 by
    # round-off only: round, so that the enumeration index orders them the same way everywhere
    return candidate[0], round(candidate[1], ORDER_DECIMALS), candidate[2]


def _rescue_order(item):
    res = item[0]
    return -res.n_matched, round(res.rmsd_n, ORDER_DECIMALS)


def _merged(*lists) -> list[int]:
    """The lists' members, each once, in order of first appearance."""
    out, seen = [], set()
    for members in lists:
        for i in members:
            if i not in seen:
                seen.add(i)
                out.append(i)
    return out


class _Search:
    """The state of one directed comparison and the stages that advance it.

    Vocabulary. A *central pair* (ia, ib) puts molecule ib of B on the central molecule ia of A. Its
    *seeds* are rigid overlays of the two molecules; a seed together with A's shell around ia is a
    *candidate*, scored by the centroid screen and, if promising, refined into an *overlay* (a
    ComparisonResult at a *pose* (R, t)). ``best`` is the incumbent overlay.

    Handedness without inversion. With ``allow_inversion=False`` an inverted overlay may still be
    the answer when A or B has an improper symmetry (see symmetry.py), so the inverted chirality is
    searched whenever such a symmetry is known (``sym_a`` / ``sym_b``) or not yet ruled out
    (``deferred``: a P1 cell is searched for a symmetry only if an inverted overlay ends up
    leading, because that search costs about as much as the comparison). While deferred, the proper
    chirality keeps its own incumbent (``proper``) and the candidates the screen skipped on the
    strength of an inverted overlay (``held``), for `resolve` to fall back on.
    """

    def __init__(self, A, B, species, *, n, allow_inversion, tol, max_central, max_icp, schedule,
                 topology, tier, overlay=False):
        self.A, self.B, self.n, self.tol = A, B, n, tol
        self.allow_inversion, self.max_central, self.max_icp = allow_inversion, max_central, max_icp
        self.primary, self.primary_b, stands_for = species
        self.tier = tier
        self.overlay = overlay
        self.stop_rmsd = None if tier["stop_rmsd"] is None else tier["stop_rmsd"] * tol
        self.centrals_a = central_candidates(A, self.primary, max_central)
        self.sym_a = self.sym_b = None
        self.deferred = False
        if not allow_inversion:
            if symmetry_listed(B):
                self.sym_b = improper_symmetry(B, self.primary_b)
            if self.sym_b is None and symmetry_listed(A):
                self.sym_a = improper_symmetry(A, self.primary)
            self.deferred = (self.sym_a is None and self.sym_b is None
                             and not (symmetry_listed(A) and symmetry_listed(B)))
        # Without a symmetry to fold the hands of B together, the other hand of its molecules is a
        # central candidate of its own. It joins the site pass, so that the first pass uses the same
        # central molecules whether or not inversion is allowed.
        self.other_hands = not allow_inversion and self.sym_b is None
        self.centrals_b = central_candidates(B, self.primary_b, max_central)

        self.plans = Plans(A, B, topology)
        self.plans.exact_species = all(key == paired for key, paired in stands_for.items())
        self.strict = topology == "strict"
        # Species are only ever tested for equality: intern them as small integers. With
        # topology="strict" molecules with different bond graphs are different species.
        self._codes = {}
        self.base_spec = np.fromiter(
            (self._code((stands_for[m.species_key], self.plans.graph("B", i)) if self.strict
                        else stands_for[m.species_key])
             for i, m in enumerate(B.molecules)), dtype=np.intp, count=len(B.molecules))
        self.table = ImageTable(B, n, self.base_spec)
        both = allow_inversion or self.sym_a or self.sym_b or self.deferred
        self.inversions = self.plans.inversions = (False, True) if both else (False,)
        self.track_proper = not allow_inversion and len(self.inversions) == 2
        self.schedule = tuple(float(x) for x in schedule)
        self._a_keys = [m.species_key for m in A.molecules]
        self._shells = {}

        self.best = None               # the incumbent overlay
        self.best_n = 0                # most molecules matched by any overlay so far
        self.best_r1 = np.inf          # lowest central-molecule RMSD of any seed
        self.best_capped = float(tol)  # lowest capped score over every overlay refined
        self.proper, self.proper_n = None, 0     # the proper chirality's own incumbent and count
        self.held = []                 # deferred: proper candidates the screen passed over
        self.incomplete = []           # (overlay, shell, hood) a rescue may start from
        self.loose = []                # complete overlays reported at a pose that is not a fixed point
        self.unsettled = []            # (overlay, shell, hood) of every overlay reported at such a pose
        self.rescued = []              # (R, t, inverted, shell) of the poses already rescued
        self.paired = False            # some central pair was seeded (strict topology may leave none)
        self.satisfied = False         # a complete match at or below the tier's stop RMSD is in hand

    # ------------------------------------------------------------------------------- helpers
    def _code(self, key) -> int:
        code = self._codes.get(key)
        if code is None:
            code = self._codes[key] = len(self._codes)
        return code

    def shell_of(self, ia: int) -> Shell:
        """A's shell around molecule ia, built once."""
        shell = self._shells.get(ia)
        if shell is None:
            images = nearest_shell_images(self.A, ia, self.n)
            spec = np.fromiter(
                (self._code((self._a_keys[base], self.plans.graph("A", base)) if self.strict
                            else self._a_keys[base])
                 for base, _ in images), dtype=np.intp, count=len(images))
            shell = self._shells[ia] = Shell(self.A, images, spec)
        return shell

    def _refine(self, shell, hood, R, t, invert, rmsd_1, schedule=None, extra_icp=0, reach=0.0,
                unsettled=None) -> ComparisonResult:
        res = refine(shell, self.plans, self.table, hood, R, t, invert, self.n, self.tol,
                     self.max_icp + extra_icp, rmsd_1, self.schedule if schedule is None else schedule,
                     reach, unsettled, overlay=self.overlay)
        # A mirrored trial may guide a proper-only search. Its score counts only if the pose
        # is re-expressed through crystal symmetry and evaluated as a proper overlay.
        if (self.allow_inversion or not invert) and res.rmsd_capped < self.best_capped:
            self.best_capped = res.rmsd_capped
        return res

    def _stop_early(self) -> bool:
        """Is a settled complete match below the tier's stop RMSD in hand?"""
        return self.satisfied

    def _offer_proper(self, res) -> None:
        if self.track_proper and not res.inverted and better(res, self.proper):
            self.proper = res

    # -------------------------------------------------------------------------------- stages
    def consider(self, shell, hood, ia, R, t, invert, rmsd_1) -> None:
        """Refine one candidate and book the overlay."""
        unsettled = []
        res = self._refine(shell, hood, R, t, invert, rmsd_1, unsettled=unsettled)
        res.central_a = ia
        if res.n_matched > self.best_n:
            self.best_n = res.n_matched
        if unsettled:
            self.unsettled.append((res, shell, hood))
        if 0 < res.n_matched < self.n:
            self.incomplete.append((res, shell, hood))
        elif unsettled and res.n_matched >= self.n:
            # complete, but at a pose the iteration passed through rather than settled on: its RMSD
            # is not the least for those molecules, so it is offered to the wide-start refinement
            self.incomplete.append((res, shell, hood))
            self.loose.append(res)
        if better(res, self.best):
            self.best = res
        if (self.stop_rmsd is not None and res.n_matched >= self.n and not unsettled
                and res.rmsd_n <= self.stop_rmsd and not (self.deferred and invert)):
            self.satisfied = True
        if self.track_proper and not invert:
            if res.n_matched > self.proper_n:
                self.proper_n = res.n_matched
            if better(res, self.proper):
                self.proper = res

    def sweep(self, centrals_a, centrals_b, done=()) -> None:
        """Seed, screen and refine every central pair of the two lists not in ``done``.

        All candidates of one shell are scored by the centroid screen first and refined best screen
        first, so that the bar rises early. One whose score trails the best match so far by more
        than SCREEN_SLACK molecules is skipped: a measured shortcut, not a bound (refinement does
        pull molecules in).
        """
        plans, tol = self.plans, self.tol
        for ia in centrals_a:
            if self._stop_early():
                return
            shell = self.shell_of(ia)
            candidates = []
            wanted = [ib for ib in centrals_b
                      if (ia, ib) not in done
                      and not (self.strict and plans.graph("A", ia) != plans.graph("B", ib))]
            if len(wanted) > 1:
                seed_ahead(plans, ia, wanted, tol)
                maps_ahead(plans, ia, wanted)
            for ib in wanted:
                self.paired = True
                hood = self.table.hood(ia, ib, shell)
                seeds = []
                for invert in self.inversions:
                    base = central_seeds(plans, ia, ib, invert, tol=tol)
                    extra = isometry_seeds(plans, ia, ib, invert, base)
                    for R, t, r1 in (*base, *extra):
                        if self.allow_inversion or not invert:
                            self.best_r1 = min(self.best_r1, r1)
                        seeds.append((R, t, r1, invert))
                for (R, t, r1, invert), score in zip(seeds, screen_scores(shell, hood, seeds), strict=True):
                    candidates.append((-score, r1, len(candidates), R, t, invert, hood))
            candidates.sort(key=_candidate_order)
            for neg, r1, _, R, t, invert, hood in candidates:
                score = -neg
                if self._stop_early():
                    return
                if score + SCREEN_SLACK < self.best_n:
                    if self.deferred and not invert and score + SCREEN_SLACK >= self.proper_n:
                        # skipped on the strength of an inverted overlay that may yet turn out not
                        # to count: kept, for resolve() to come back to
                        self.held.append((score, shell, hood, ia, R, t, r1))
                    continue
                self.consider(shell, hood, ia, R, t, invert, r1)

    def register_centroids(self) -> None:
        """Candidates from the centroids alone, for a first pass left incomplete (centroids.py).

        They do not depend on how well any molecule of B overlays A's central one, which is what
        every other seed starts from: a shell whose best overlay leaves the central molecule
        poorly fitted, or whose molecules cannot be paired atom for atom, is reached this way.
        Refined best screen first, and only while the screen shows more molecules than the best
        match has.
        """
        if self.best is None or self.best.n_matched >= self.n or self._stop_early():
            return
        for ia in self.centrals_a:
            shell = self.shell_of(ia)
            candidates = []
            for ib in self.centrals_b:
                if self.strict and self.plans.graph("A", ia) != self.plans.graph("B", ib):
                    continue
                hood = self.table.hood(ia, ib, shell)
                same = None if hood.screen_spec is None else hood.screen_spec == self.base_spec[ib]
                centre = self.B.molecules[ib].centroid
                seeds = [(R, t, np.inf, invert) for invert in self.inversions
                         for R, t in centroid_seeds(shell, hood, invert, centre, same)]
                for (R, t, _, invert), score in zip(seeds, screen_scores(shell, hood, seeds), strict=True):
                    candidates.append((-score, len(candidates), R, t, invert, hood))
            candidates.sort(key=operator.itemgetter(0, 1))
            for neg, _, R, t, invert, hood in candidates:
                if -neg <= self.best_n or self.best_n >= self.n:
                    break
                self.consider(shell, hood, ia, R, t, invert, None)

    def anchor_on_neighbours(self, centrals_a, centrals_b) -> None:
        """Candidates that put B's central molecule on a *neighbour* of A's central one.

        Every other seed overlays the two central molecules, so a match in which A's central
        molecule is itself the odd one out (its counterpart in B disordered, a different conformer,
        or simply the molecule that moved most) is out of reach however good the rest of the shell
        is. Here each same-species shell member takes the central molecule's place as the anchor of
        the molecular overlay; the shell is unchanged. These are many and mostly idle, so the
        tier's top few by screen score are refined, and only while the screen shows more molecules
        than the best match has.
        """
        plans, tol, strict = self.plans, self.tol, self.strict
        for ia in centrals_a:
            shell = self.shell_of(ia)
            candidates = []
            anchors = [[k for k in range(1, len(shell.bases))
                        if not (shell.spec[k] != self.base_spec[ib] or (
                            strict and plans.graph("A", shell.bases[k]) != plans.graph("B", ib)))]
                       for ib in centrals_b]
            if len(centrals_b) > 1:
                partners: dict[int, list[int]] = {}
                for ib, ks in zip(centrals_b, anchors, strict=True):
                    for base in dict.fromkeys(shell.bases[k] for k in ks):
                        partners.setdefault(base, []).append(ib)
                for base, ibs in partners.items():
                    seed_ahead(plans, base, ibs, tol)
                    maps_ahead(plans, base, ibs)
            for ib, ks in zip(centrals_b, anchors, strict=True):
                hood = self.table.hood(ia, ib, shell)
                seeds = []
                for k in ks:
                    base = shell.bases[k]
                    for invert in self.inversions:
                        found = central_seeds(plans, base, ib, invert, tol=tol)
                        for R, t, r1 in (*found, *isometry_seeds(plans, base, ib, invert, found)):
                            seeds.append((R, t + shell.offsets[k], r1, invert))
                for (R, t, r1, invert), score in zip(seeds, screen_scores(shell, hood, seeds), strict=True):
                    candidates.append((-score, r1, len(candidates), R, t, invert, hood))
            candidates.sort(key=_candidate_order)
            for neg, r1, _, R, t, invert, hood in candidates[:self.tier["neighbours"]]:
                if -neg <= self.best_n or self.best_n >= self.n:
                    break
                self.consider(shell, hood, ia, R, t, invert, r1)

    def rescue(self, top: int) -> None:
        """Refine the best ``top`` incomplete overlays of each chirality once more, from their own
        poses, with a much wider start.

        A seed overlays the central molecule exactly, and when every neighbour is displaced
        relative to it by more than the first tolerance the fit never leaves that pose although a
        compromise pose matches most of the shell (rigidly perturbed molecules, as in a generated
        or relaxed structure). Which incomplete overlay the wide start completes is not known from
        its count, so several are tried; a result is kept only if it is the better match. The
        chiralities are counted separately, so that what the proper one is given does not depend on
        whether the inverted one was searched as well. Each chirality's best start is refined with
        both schedules, the others with the long one. A pose already rescued is not counted again.
        """
        n, best = self.n, self.best
        if best is None or not self.schedule or self.tol >= RESCUE_SCHEDULES[0][0]:
            return
        if best.n_matched >= n and not any(best is res for res in self.loose):
            return
        reach = CLIMB_REACH if self.tier["climb"] else 0.0
        self.incomplete.sort(key=_rescue_order)
        taken = [0, 0]
        for start, shell, hood in list(self.incomplete):
            if start.n_matched < n <= self.best.n_matched:
                break                  # a complete match is in hand: only complete ones can better it
            if taken[start.inverted] >= top:
                continue
            R, t = start.transform[:3, :3], start.transform[:3, 3]
            if any(inv == start.inverted and sh is shell and np.abs(Rk - R).max() < SAME_POSE_ROTATION
                   and np.linalg.norm(tk - t) < SAME_POSE_SHIFT for Rk, tk, inv, sh in self.rescued):
                continue
            taken[start.inverted] += 1
            self.rescued.append((R, t, start.inverted, shell))
            schedules = RESCUE_SCHEDULES if taken[start.inverted] == 1 else RESCUE_SCHEDULES[-1:]
            # Refined longest schedule first, booked in the order listed: the refinements do not
            # depend on one another, and at the poses two schedules share the longer one asks for
            # the wider tolerance, from which the shorter one's assignment is read off.
            outcome = {}
            for wide in reversed(schedules):
                unsettled = []
                outcome[wide] = (self._refine(shell, hood, R, t, start.inverted, start.rmsd_1, wide,
                                              len(wide), reach, unsettled), unsettled)
            for wide in schedules:
                res, unsettled = outcome[wide]
                res.central_a = start.central_a
                if unsettled:
                    self.unsettled.append((res, shell, hood))
                if better(res, self.best):
                    self.best = res
                self._offer_proper(res)

    def settle(self) -> None:
        """If the answer stands at a pose the iteration passed through, or one the hill climb
        jumped to, refine it once more from there in the ordinary way (kept only if better)."""
        for start, shell, hood in self.unsettled:
            if start is self.best or start is self.proper:
                res = self._refine(shell, hood, start.transform[:3, :3], start.transform[:3, 3],
                                   start.inverted, start.rmsd_1)
                res.central_a = start.central_a
                self._offer_proper(res)
                if better(res, self.best):
                    self.best = res

    def resolve(self) -> None:
        """Deferred: an inverted overlay leads, so find out whether one may be reported.

        The quick look at both structures comes first: a symmetric cell usually shows its symmetry
        there, and the thorough search of the other one is then never run. If neither structure has
        an improper symmetry the inverted overlays are genuine enantiomorphs: the proper
        chirality's incumbent takes over, and the candidates it was denied are refined.
        """
        A, B = self.A, self.B
        for thorough in (False, True):
            if self.sym_b is None and self.sym_a is None and not symmetry_listed(B):
                self.sym_b = improper_symmetry(B, self.primary_b, thorough)
            if self.sym_b is None and self.sym_a is None and not symmetry_listed(A):
                self.sym_a = improper_symmetry(A, self.primary, thorough)
        if self.sym_a is None and self.sym_b is None:
            self.inversions = self.plans.inversions = (False,)
            self.incomplete[:] = [item for item in self.incomplete if not item[0].inverted]
            self.best, self.best_n = self.proper, self.proper_n
            for score, shell, hood, ia, R, t, r1 in self.held:
                if score + SCREEN_SLACK >= self.best_n:
                    self.consider(shell, hood, ia, R, t, False, r1)
        self.held.clear()
        self.deferred = False

    def _resolve_if_inverted_and_complete(self) -> None:
        best = self.best
        if self.deferred and best is not None and best.inverted and best.n_matched >= self.n:
            self.resolve()

    # ----------------------------------------------------------------------------------- run
    def run(self) -> ComparisonResult:
        """Run the tier's stages and return the best overlay (status "" unless it failed)."""
        A, B, n, tier = self.A, self.B, self.n, self.tier
        centrals_a, centrals_b = self.centrals_a, self.centrals_b

        self.sweep(centrals_a, centrals_b)
        self._resolve_if_inverted_and_complete()
        self.rescue(1)
        if tier["centroids"]:
            before = self.best
            self.register_centroids()
            if self.best is not before:
                self.rescue(1)
        self._resolve_if_inverted_and_complete()

        # One molecule per conformer is every central candidate only while the molecules of a
        # structure are symmetry copies of one another. Otherwise each distinct site is a candidate
        # in its own right. Those of B are always tried -- which of them lies on A's central
        # molecule decides the RMSD of a complete match too -- together with the other hand of B's
        # molecules when nothing folds the hands together. Those of A change the shell that is
        # matched, and are tried while the match is incomplete.
        sites_a, sites_b = centrals_a, centrals_b
        if tier["sites"] and not self.satisfied:
            hands = ()
            if self.other_hands:
                hands = central_candidates(B, self.primary_b, self.max_central, hands=True)
            sites_b = _merged(centrals_b, hands, distinct_sites(B, self.primary_b))
            del sites_b[max(len(centrals_b), MAX_SITE_PAIRS // len(centrals_a)):]
            if len(sites_b) > len(centrals_b):
                self.sweep(centrals_a, sites_b, {(ia, ib) for ia in centrals_a for ib in centrals_b})
                self._resolve_if_inverted_and_complete()
        if (self.best is None or self.best.n_matched < n) and tier["sites"]:
            sites_a = _merged(centrals_a, distinct_sites(A, self.primary))
            del sites_a[max(len(centrals_a), MAX_SITE_PAIRS // len(sites_b)):]
            if len(sites_a) > len(centrals_a):
                self.sweep(sites_a, sites_b, {(ia, ib) for ia in centrals_a for ib in sites_b})
                self._resolve_if_inverted_and_complete()
        if self.best is not None and self.best.n_matched < n and tier["neighbours"]:
            self.anchor_on_neighbours(sites_a, sites_b)
            self._resolve_if_inverted_and_complete()
        if self.strict and not self.paired:
            return _failed(n, self.tol, "no molecule with the same bond graph in other structure")
        if tier["rescues"]:
            self.rescue(tier["rescues"])
        self.settle()
        if self.deferred and self.best is not None and self.best.inverted:
            self.resolve()

        best = self.best
        unmatched = "central conformer matched but packing did not"
        if best is None:               # no seed grew into an overlay; still report the conformer RMSD
            return _failed(n, self.tol, unmatched, rmsd_1=self.best_r1)
        if best.rmsd_1 is None and np.isfinite(self.best_r1):
            best.rmsd_1 = self.best_r1     # found from the centroids: the best molecular overlay's
        if best.inverted and not self.allow_inversion:
            # The inverted overlay is reported as the proper overlay the symmetry turns it into.
            # That overlay is scored again where it will be checked: on the shell around the central
            # molecule it names (the mirror shell may break a tie at the n-th contact differently)
            # and with B as stored (a symmetry found geometrically holds to a tolerance, not
            # exactly). A proper overlay found directly wins if it is the better match.
            central, R, t = as_proper(best, A, self.sym_a, self.sym_b)
            res = self._refine(self.shell_of(central), None, R, t, False, best.rmsd_1)
            res.central_a = central
            direct = self.proper
            best = direct if direct and better(direct, None if np.isnan(res.rmsd_n) else res) else res
            if np.isnan(best.rmsd_n):
                return _failed(n, self.tol, unmatched, rmsd_1=self.best_r1)
        finish_report(best)
        best.rmsd_capped = self.best_capped
        return best
