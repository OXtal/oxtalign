"""Every tunable number of the matching core, with its unit. Lengths are in Angstrom.

None of these defines what a match *is* (that is ``mol_rmsd_tol`` alone, a caller's option); they
decide where the search looks and when it stops looking. The values are the ones the benchmark
tables were measured with: changing one changes results, so re-run ``benchmark/`` when you do.
"""
from __future__ import annotations

# --- atom correspondence -------------------------------------------------------------------------
ISO_NODES = 64                # search-tree nodes per bond-preserving correction of one molecule
MAX_START_PERMS = 24          # class-consistent atom permutations up to which all of them seed the ICP

# --- central-molecule seeds ----------------------------------------------------------------------
SEED_ITERS = 6                # ICP iterations of a central-molecule seed
MAX_SEEDS = 16                # distinct seeds kept per central pair and chirality
SEED_BATCH = 1 << 21          # atom-pair distances one stacked seeding pass may hold
SEED_FIX_ROUNDS = 4           # isomorphism + refit rounds given to a seed whose atom map breaks bonds

# near-isometry seeds of a symmetric molecule
ANCHOR_DELTAS = (0.3, 0.6)    # A; anchor-distance tolerance: the tight pass, then the loose fallback
PREDICT_R = 1.2               # A; how far a predicted atom image may be from the atom it lands on
SEED_RMSD_CAP = 1.5           # A; a near-isometry seeds a chirality only if its overlay is this good
MAX_QUADS = 512               # anchor quadruples per pass (an icosahedral cage needs 240)
QUADS_PLAIN = 64              # atoms up to which the anchor search runs on plain lists
MAP_CHUNK = 256               # anchor embeddings whose predicted images are measured in one stack
SAME_POSE_ROTATION = 0.02     # two poses are one if every rotation-matrix entry agrees this well ...
SAME_POSE_SHIFT = 0.1         # A; ... and their translations differ by less than this

# --- candidate screen ----------------------------------------------------------------------------
SCREEN_R = 2.0                # A; a shell centroid counts as hit within this distance of a B image
SCREEN_SLACK = 8              # molecules a candidate's screen score may trail the best match by

# --- B images around a central pair --------------------------------------------------------------
IMAGE_REACH = 6.0             # A; images beyond 2 x shell radius + this of the shell centre are ignored
HOOD_PAD = 0.5                # A; how far beyond the shell radius a pose may put the shell centre
NEAR_BAND = 1e-6              # A^2; a squared distance this close to the limit is settled on the full table
NO_PARTNER = 1e9              # assignment cost of a species mismatch (any real distance is far below it)

# --- central candidates, sites and crystal symmetry ----------------------------------------------
CONFORMER_DECIMALS = 2        # interatomic distances are rounded to 10^-this A in a conformer signature
HAND_TOL = 0.05               # A; two copies of a conformer are the same hand if they overlay this well
SITE_ATOMS = 24               # nearest foreign atoms in a site's environment signature
SITE_TOL = 5e-3               # A; sites whose signatures agree this well are taken as equivalent
MAX_SITES = 32                # environment-distinct sites tried per structure
MAX_SITE_PAIRS = 64           # central pairs of the second pass
SYMMETRY_EAGER = 2            # molecules tried as symmetry images before surroundings are compared
SYMMETRY_NEIGHBOURS = 8       # centroid distances compared before a molecule is tried as a symmetry image
SYMMETRY_CHECKS = 64          # whole-cell verifications of a candidate improper symmetry
PARTIAL_SPECIES_FRACTION = 0.15   # allow_partial: element-count difference accepted, per atom

# --- shell refinement ----------------------------------------------------------------------------
CONVERGED = 1e-5              # A; the trimmed ICP stops when the fit RMSD changes by less than this
TIE = 1e-9                    # A; RMSDs closer than this are equal, and the earlier overlay keeps the tie
ORDER_DECIMALS = 6            # orderings among equivalent sites / overlays round to 10^-this A first

# --- rescue of an incomplete overlay -------------------------------------------------------------
# Inlier tolerances (A) of the wide-start refinements, widest first; mol_rmsd_tol follows each.
RESCUE_SHORT = (3.0, 2.0, 1.5)
RESCUE_LONG = (3.0, 2.5, 2.0, 1.75, 1.5, 1.25, 1.1)
RESCUE_SCHEDULES = (RESCUE_SHORT, RESCUE_LONG)
CLIMB_REACH = 1.5             # A; per-molecule RMSD up to which a near miss is tried by the hill climb
CLIMB_ROUNDS = 4              # molecules a rescued overlay may gain by the hill climb
CLIMB_TRIES = 3               # near misses tried per round, nearest first

# --- centroid seeds (centroids.py) ---------------------------------------------------------------
CENTROID_FIRST = 4            # nearest neighbours of A's central molecule tried as a triangle's first corner
CENTROID_SECOND = 8           # ... and as its second
CENTROID_SIDE_TOL = 0.5       # A; a triangle of B's centroids matches one of A's if each side agrees to this
CENTROID_HIT = 1.0            # A; a shell centroid within this of one of B's counts for a pose
CENTROID_ROWS = 4096          # matched triangles per central pair and chirality
CENTROID_TRIED = 256          # poses, best first, looked through for distinct ones
CENTROID_KEEP = 4             # distinct poses kept per central pair and chirality
CENTROID_SAME_ROTATION = 0.05  # largest rotation-matrix entry difference of two poses taken as one

MIN_VOLUME_PER_ATOM = 2.0     # A^3; molecular crystals have 10-20 per atom. A denser cell is not compared

# --- search tiers --------------------------------------------------------------------------------
# What each ``search`` tier does, stage by stage.
#   stop_rmsd   as a fraction of mol_rmsd_tol: the search ends at the first settled complete match
#               at or below it (None: every candidate that passes the screen is refined)
#   sites       second pass over the environment-distinct sites of B, then of A
#   neighbours  neighbour-anchored candidates refined per central molecule of A (0: none)
#   rescues     incomplete overlays per chirality given the wide-start refinement at the end, after
#               the one every tier gives the best overlay of the first pass (0: only that one)
#   climb       near-miss hill climb of a rescued overlay
#   centroids   seeds from the shell's centroids alone, for a first pass left incomplete
TIERS = {
    "standard": {"stop_rmsd": 0.1, "sites": False, "neighbours": 0, "rescues": 0, "climb": False,
                 "centroids": False},
    "exhaustive": {"stop_rmsd": None, "sites": True, "neighbours": 8, "rescues": 4, "climb": True,
                   "centroids": True},
}
