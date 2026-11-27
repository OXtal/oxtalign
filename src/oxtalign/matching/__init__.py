"""The matching core: RMSD_n of crystal B against the n-molecule shell of crystal A.

RMSD_n is the RMSD over the atoms of the matched molecules of A's shell after the best rigid overlay
of B. The objective couples a continuous problem (the rigid motion) with two discrete ones (which
molecule of B lies on which molecule of the shell, and which atom on which atom); each is solved
exactly given the others -- Kabsch fit, Hungarian assignment, class-wise atom correspondence -- and
the search alternates them from many starting poses. No packing distance/angle tolerances and no
timeouts: the same inputs give the same output.

Modules, in the order a comparison passes through them:

    candidates       which molecules are tried as the central molecule (conformers, sites)
    symmetry         improper symmetry of a crystal; inverted overlays without inversion
    topology         bond-graph colours of a molecule, minimum-RMSD graph isomorphism
    correspondence   atom correspondence of two molecules at a pose
    plans            per-comparison tables of molecule pairs
    isometry         near-isometric atom maps from four anchor atoms
    seeding          seeds: overlays of the two central molecules
    images           B's lattice images around a central pair; the centroid screen
    assignment       A's shell; the assignment of its molecules to B images at a pose
    refine           trimmed ICP of one candidate into an overlay; the hill climb
    search           the stages of a comparison and the search tiers (`compare_structures`)
    constants        every tunable number, with units

Vocabulary used throughout:

    central molecule   the molecule a shell is built around; a *central pair* (ia, ib) overlays
                       molecule ib of B on the central molecule ia of A
    shell              the central molecule of A and its n - 1 closest-contact lattice images
    site               a molecule together with its crystal environment; symmetry copies share one
    seed               a rigid overlay (R, t, rmsd_1) of B's central molecule on A's
    anchor atoms       the four atoms of a molecule that pin down a near-isometry
    neighbour anchor   a seed that overlays B's central molecule on a neighbour of A's central one
    pose               a rigid motion (R, t) of B (of -B on the inverted chirality)
    candidate          a seed for a given shell, with its screen score, before refinement
    assignment         the shell molecules overlaid within a tolerance at one pose, with their atoms
    overlay            a refined candidate: a ComparisonResult at a pose
    rescue             a second refinement of an incomplete overlay from its own pose, wide start
"""
from .search import compare_structures

__all__ = ["compare_structures"]
