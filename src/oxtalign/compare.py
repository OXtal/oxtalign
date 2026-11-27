"""Top-level pairwise comparison API."""
from __future__ import annotations

from pathlib import Path

from .assemble import assemble, composition
from .io_cif import read
from .matching import compare_structures
from .model import ComparisonResult, Structure

_LOAD_BONDS = {"auto": "auto", "file": "explicit", "perceive": "perceive"}


def load(path: str, *, include_hydrogens: bool = False, drop_minor_occupancy: bool = True,
         bonds: str = "auto", like: Structure | str | Path | None = None) -> Structure:
    """Read a CIF and assemble it into whole molecules (one unit cell, or the cluster as-is).

    ``bonds`` chooses where the molecular graph comes from:

    * ``"auto"`` (default): covalent-radius perception for small-molecule CIFs; the file's
      ``_chem_comp_bond`` for mmCIF/PDBx clusters (perception if it has none).
    * ``"file"``: the file's own bond list -- ``_geom_bond_*`` with site-symmetry codes for a
      small-molecule CIF -- instead of perception. Use it when the coordinates may bring molecules
      within bonding distance (deformed or predicted crystals) and the file carries the intended
      connectivity. Experimental bond lists are often incomplete (metal or disordered-atom bonds
      left out), which splits molecules; hence opt-in. ValueError if the file has no bond list.
    * ``"perceive"``: perception even when the file has a bond list.

    ``like`` (a Structure, or a CIF path loaded with the same options) guides the assembly: if the
    perceived molecules do not reproduce its molecular composition (heavy-atom formulas in their
    smallest ratio), or form an infinite network, bonds are re-perceived with per-element-pair
    cutoffs from the reference's own bonds (`assemble.GUIDE_LADDER`) and the first assembly that
    matches is kept. ``Structure.assembly`` says which was used. An ordinary structure costs one
    composition check; an explicit bond list is never overridden.
    """
    if bonds not in _LOAD_BONDS:
        raise ValueError(f"bonds must be one of {tuple(_LOAD_BONDS)}, got {bonds!r}")
    if like is not None and not isinstance(like, Structure):
        like = load(like, include_hydrogens=include_hydrogens, drop_minor_occupancy=drop_minor_occupancy)
    return assemble(read(path, bonds=bonds == "file"), include_hydrogens=include_hydrogens,
                    drop_minor_occupancy=drop_minor_occupancy, bonds=_LOAD_BONDS[bonds], like=like)


def _load_pair(a, b, load_kw: dict, reassemble: bool) -> tuple[Structure, Structure, str]:
    """Load both sides. With ``reassemble``, a path whose assembly fails or whose molecular composition
    differs from the other side's is re-assembled guided by the other side (``load(like=...)``)."""
    def first_try(x):
        if isinstance(x, Structure):
            return x, None
        try:
            return load(x, **load_kw), None
        except ValueError as exc:
            if not reassemble:
                raise
            return None, exc

    A, error_a = first_try(a)
    B, error_b = first_try(b)
    if not reassemble:
        return A, B, ""
    if A is None and B is None:
        raise error_a
    if A is None:
        A = load(a, like=B, **load_kw)
    elif B is None:
        B = load(b, like=A, **load_kw)
    elif composition(A.molecules) != composition(B.molecules):
        for side, x in (("a", a), ("b", b)):
            if isinstance(x, Structure):
                continue
            other = B if side == "a" else A
            redo = load(x, like=other, **load_kw)
            if redo.assembly.startswith("guided"):
                A, B = (redo, B) if side == "a" else (A, redo)
                break
    notes = [f"{side} {s.assembly}" for side, s in (("a", A), ("b", B)) if s.assembly.startswith("guided")]
    return A, B, "; ".join(notes)


def compare(a: str | Structure, b: str | Structure, *, n: int = 15, allow_inversion: bool = False,
            mol_rmsd_tol: float = 1.0, match_fraction: float = 0.5,
            include_hydrogens: bool = False, drop_minor_occupancy: bool = True,
            allow_partial: bool = False,
            refine_schedule: tuple[float, ...] = (1.5,),
            topology: str = "auto", symmetric: bool = False, bonds: str = "auto",
            reassemble: bool = False, search: str = "standard", _overlay: bool = False) -> ComparisonResult:
    """Compute RMSD_n between two structures (CIF paths or pre-loaded Structures).

    Returns a ComparisonResult with rmsd_n, n_matched, status, rmsd_1 (central conformer check),
    the optimal transform, radius of gyration, and the chirality relationship (``inverted``).

    ``allow_inversion`` (default off): also try the mirror image of B, so that a packing matches its
    enantiomorph (``inverted`` is then set). Off, a crystal's own mirror-image sites are still reached
    through its improper symmetry; only a genuine enantiomorph is rejected, as in COMPACK.

    ``allow_partial`` (default off) tolerates molecules whose atom counts differ slightly between
    determinations (disorder / borderline-bond drift) or that carry a different counter-salt: the
    species gate accepts a close element-composition match derived from the molecules themselves,
    and the per-molecule overlay uses a partial atom correspondence over the shared scaffold. Off,
    behaviour is unchanged.

    ``refine_schedule`` is the inlier tolerance the trimmed ICP uses in its first iterations before
    settling on ``mol_rmsd_tol``; it widens the search basin without changing what counts as a match.

    ``topology`` governs the atom correspondence inside each matched molecule pair. ``"auto"``
    (default): when the two molecules' perceived bond graphs are isomorphic the correspondence is a
    graph isomorphism (bonded atoms map to bonded atoms; the isomorphism search has a node budget),
    otherwise atoms are paired by position within local-environment classes as in
    0.1.0 and the result says so (``graphs_differ``, ``bond_preserving=False``). ``"strict"``:
    molecules with non-isomorphic bond graphs never match (linkage isomers, but also a bond perceived
    in one determination and not the other). ``"ignore"``: the 0.1.0 positional pairing throughout.

    ``symmetric`` compares in both directions (A's shell against B and B's against A) and keeps the
    better, at twice the cost; the transform still maps B onto A and ``anchor`` names the shell used.

    ``search`` sets how much work an incomplete match is given; a reported overlay is checked the
    same way in every tier, so the tiers differ in what they find, never in what counts.

    * ``"standard"`` (default): one central molecule per distinct conformer on each side, every
      candidate overlay that passes the screen refined, and one wide-start rescue of the best
      incomplete overlay. Refinement stops at the first settled complete match whose RMSD_n is at
      most 0.1 x ``mol_rmsd_tol``. Structures that are symmetry copies of the same packing are
      found; a deformed, relaxed or generated structure whose molecules have each moved on their
      own can come back with fewer molecules matched than ``"exhaustive"`` finds.
    * ``"exhaustive"``: no early stop, and an incomplete match also gets a second pass over the
      environment-distinct sites of both structures, overlays anchored on the neighbours of the
      central molecule, the rescue of the best four incomplete overlays of each chirality and a
      near-miss hill climb. Several times slower on pairs that do not match completely.

    The result also carries ``rmsd_capped``, a continuous whole-shell score for ranking: unmatched
    molecules count at ``mol_rmsd_tol`` instead of dropping out of the average.

    ``bonds`` is passed to `load` for path inputs (``"file"``: take molecules from the CIFs' bond
    lists). ``reassemble`` (default off) rescues deformed or predicted structures whose molecules
    touch: a path input that cannot be assembled (infinite bonded network), or whose molecular
    composition differs from the other side's, is re-assembled guided by the other structure (see
    `load`, ``like=``). The result's ``message`` names the side and the cutoffs used. Structures
    whose assembly already agrees are untouched, so this costs nothing on ordinary pairs.
    """
    load_kw = dict(include_hydrogens=include_hydrogens, drop_minor_occupancy=drop_minor_occupancy,
                   bonds=bonds)
    try:
        A, B, note = _load_pair(a, b, load_kw, reassemble)
    except ValueError as exc:
        if not reassemble:
            raise
        # A rescue was asked for and no assembly exists (interpenetrating molecules, or neither side
        # loads): that is an answer about the pair, not a usage error, so batch callers get a row.
        return ComparisonResult(float("nan"), n, 0, "failed", message=f"could not assemble: {exc}")
    r = compare_structures(A, B, n=n, allow_inversion=allow_inversion,
                           mol_rmsd_tol=mol_rmsd_tol, match_fraction=match_fraction,
                           allow_partial=allow_partial, refine_schedule=refine_schedule,
                           topology=topology, symmetric=symmetric, search=search, _overlay=_overlay)
    if note:
        r.message = f"{r.message}; {note}" if r.message else note
    return r


def match_profile(a: str | Structure, b: str | Structure, *, n: int = 15,
                  tols: tuple[float, ...] = (1.0, 2.0, 3.0), allow_inversion: bool = False,
                  match_fraction: float = 0.5,
                  include_hydrogens: bool = False, drop_minor_occupancy: bool = True,
                  allow_partial: bool = False,
                  refine_schedule: tuple[float, ...] = (1.5,),
                  topology: str = "auto", symmetric: bool = False, bonds: str = "auto",
                  reassemble: bool = False, search: str = "standard") -> list[dict]:
    """Packing-overlap coverage curve: (n_matched, RMSD_n) at increasing per-molecule tolerances.

    Each tolerance is fit independently (its alignment maximizes molecules within it), so the curve
    shows how much packing is shared as the criterion loosens: a tight same-form core at small tol,
    the partial motif at larger tol. Opt-in (re-runs the match per tolerance); structures load once.
    Takes the options of `compare`, with ``tols`` in place of ``mol_rmsd_tol``. Returns a list of
    {tol, n_matched, rmsd_n, status}. Unlike `compare`, a pair that cannot be assembled raises
    ValueError even with ``reassemble``.
    """
    load_kw = dict(include_hydrogens=include_hydrogens, drop_minor_occupancy=drop_minor_occupancy,
                   bonds=bonds)
    A, B, _ = _load_pair(a, b, load_kw, reassemble)
    rows = []
    for tol in tols:
        r = compare_structures(A, B, n=n, allow_inversion=allow_inversion,
                               mol_rmsd_tol=float(tol), match_fraction=match_fraction,
                               allow_partial=allow_partial, refine_schedule=refine_schedule,
                               topology=topology, symmetric=symmetric, search=search)
        rows.append({"tol": float(tol), "n_matched": r.n_matched, "rmsd_n": r.rmsd_n,
                     "status": r.status})
    return rows
