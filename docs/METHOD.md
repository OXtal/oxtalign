# How OXtalign computes RMSD_n

What OXtalign computes, how it searches for it, what is guaranteed and what is only measured, how it
differs from COMPACK, and where it falls short. Version 0.2.0. This document was drafted almost
entirely by an LLM. The measurements it quotes were made on Cambridge Structural Database pairs and on
deformed copies of them during the development of 0.2.0; those structures and the results derived from
them are not redistributed.

## The problem

Take a central molecule of crystal A's largest species and its n − 1 closest-contact lattice images
(n = 15 by default): that is A's *shell*. Over rigid motions g of crystal B (proper rotations, and
improper ones when inversion is allowed), over assignments σ of shell molecules to *distinct* molecules
of B with the same element formula, and over atom correspondences π_k inside each pair:

```
maximise   n_matched = #{ k : RMSD_k(g, σ, π_k) < tol }                    (tol = mol_rmsd_tol, 1 Å)
then       RMSD_n    = sqrt( mean over the atoms of the matched molecules |a_k[i] − g(b_σ(k)[π_k(i)])|² )
```

A molecule's RMSD is taken under an atom map that preserves its bonds when its two perceived bond
graphs are isomorphic (`topology="auto"`); the answer is the best over A's distinct central molecules.
`n_matched` counts molecules, `RMSD_n` measures how well the matched ones fit; a full match (all n
within 1 Å, RMSD typically 0.1–0.3 Å for redeterminations) establishes a local packing match.

The objective couples a continuous problem (the rigid motion) with two discrete ones (which molecule
goes where, which atom goes where). Kabsch minimises the squared error of a fixed set of inlier atom
pairs. Molecules are assigned by centroid distances, a proxy for matching the most molecules by atomic
RMSD. Atom assignments use colour classes and a bounded graph-isomorphism search. Alternating these
steps from many starting poses produces a feasible overlay.

## 1. Reading

`gemmi` reads small-molecule CIFs (fractional coordinates, symmetry operators, e.s.d.'s stripped) and
mmCIF / PDBx clusters (Cartesian coordinates, `_chem_comp_bond`). `from_pdb`, `from_xyz`
(extended-XYZ lattice if present), `from_arrays`, `from_ase` and `from_pymatgen` build the same
structures without a file. Symmetry is expanded and de-duplicated by wrapped fractional position, so an
asymmetric unit and an already-expanded cell give the same atoms. Hydrogens (H and D) are dropped by
default (heavy-atom RMSD, the COMPACK convention). Sites with occupancy below 0.5 are dropped, or one
joint disorder configuration is selected with `io_cif.read(..., disorder="dominant")` /
`selected_labels=`.

## 2. Assembly into molecules

**Bond perception.** Two atoms are bonded if d ≤ r_i + r_j + 0.40 Å, with Cordero covalent radii for
every element through Cm (deuterium takes hydrogen's; anything else falls back to 1.50 Å). This is the
only tolerance in the pipeline, and it is chemistry, not packing geometry.

**Periodic bond graph.** For a cell, the bonds of the cell's atoms are perceived against the images
within one bond-search radius of the cell; each bond carries the lattice shift between its atoms. Every
connected component is unwrapped along a breadth-first spanning tree of its bonds, which gives each atom
the image that keeps the molecule whole, and the molecule is placed in the image whose centroid lies in
the cell (exactly Z molecules per cell). A component with a bond that closes a loop through a lattice
translation is an infinite network -- a polymer, or molecules pushed into one another -- and is
rejected (`ValueError: bonded network is infinite`). If perception percolates, it is retried once with
group 1/2 metals given no covalent radius (`assembly = "perceived, ionic metals"`). The output is
bit-for-bit what the 0.1.0 tiled-supercell construction produced; reading and assembling a pair of
structures takes 2.7 ms at the median, 6.7 times faster than 0.1.0 on the same pairs.

**Explicit bonds** replace perception when the coordinates cannot be trusted to separate molecules
(deformed or predicted crystals): `load(path, bonds="file")` reads a CIF's `_geom_bond` loop with its
site-symmetry codes and maps every bond through every operator onto the cell's atoms (each end must
coincide with an atom of the bond's element within 0.1 Å); `from_arrays(..., bonds=...)` takes (i, j)
pairs (minimum image) or (i, j, na, nb, nc) rows; an mmCIF's `_chem_comp_bond` is used as given, and an
mmCIF without one is bond-perceived.

**Reference-guided assembly** (`load(path, like=reference)`, `compare(..., reassemble=True)`). If
ordinary perception fails, or does not reproduce the reference's molecular composition (heavy-atom
formulas in their smallest integer ratio), bonds are re-perceived with per-element-pair cutoffs taken
from the reference's own bonds -- only element pairs bonded somewhere in the reference can bond -- along
a fixed ladder of seven rungs (`assemble.GUIDE_LADDER`): the ordinary tolerance on those pairs (or the
reference's longest bond of the pair, if that is longer), four tighter rungs (that longest bond plus
0.2, 0.1, 0.05 and 0 Å, never beyond the ordinary tolerance) that split molecules pushed into contact,
and two looser ones (the first rung plus 0.2 and 0.4 Å) that re-join stretched bonds. The first
assembly whose composition matches is kept and `Structure.assembly` names the rung. An explicit bond
list is never overridden, an ordinary structure costs one composition check, and molecules that
genuinely interpenetrate stay merged. With `reassemble=True`, `compare` re-assembles whichever side
fails or differs, and returns a `failed` result with `message = "could not assemble: ..."` (rather than
raising) when no assembly exists.

**Species.** A molecule's species is its element formula, which is robust to bond-perception noise in
flexible molecules; with `topology="strict"` the bond graph is part of the species too.

## 3. The shell

The central molecules of A are taken from A's largest species (most atoms; ties by formula), one per
distinct conformer (sorted interatomic distances rounded to 0.01 Å), ordered from the cell centre
outward, at most six. The shell around one of them is the molecule plus its n − 1 lattice images with
the smallest closest interatomic contact -- the COMPACK definition, which matters for elongated
molecules whose touching neighbour can have a distant centroid. It is computed exactly: lattice cells
are tiled far enough to include the nth contact. The nth shortest of any trial set of translations
bounds that contact from above because each translate of the central molecule contains the same atoms.
The code projects this bound, the molecular radii and the base-centroid span onto the reciprocal axes.
Centroid-minus-radii lower bounds prune images that cannot enter, and only the rest are measured atom
by atom. Contact distances are rounded to 1e-6 Å and ties broken by image index. **B never gets an
independent top-n**: B's shell is whatever the overlay puts on A's.

## 4. The search

A *central pair* (a, b) puts molecule b of B on central molecule a of A. Its *seeds* are rigid overlays
of b on a; a seed with A's shell is a *candidate*, which is screened and possibly *refined* into an
*overlay* (a result at a pose). Stage by stage, with the search tier that runs it:

### 4.1 Atom correspondence (every stage)

Each molecule's perceived bond graph is coloured by Weisfeiler–Leman refinement (element as the first
colour, iterated to a stable partition; integer arithmetic, memoised per graph). `topology` sets the
policy:

* `"auto"` (default). When the two molecules' colour multisets agree, the colours are the classes atoms
  may be paired within, and each class is assigned at minimum cost: if every atom's nearest same-class
  atom is a different atom, that is already the optimal assignment; otherwise the Hungarian solver runs
  for the colliding classes, unless a lower bound has already put the molecule outside the tolerance. A
  class-wise assignment need not preserve bonds (it can pair a ring's ortho atoms one way and its meta
  atoms the other), so every correspondence that puts a molecule inside the tolerance is checked, and
  one that breaks a bond is replaced by the minimum-RMSD graph isomorphism at that pose: branch and
  bound by individualisation–refinement, the class-wise cost as the bound, capped at 64 nodes (the best
  isomorphism found by then is used; a molecule with none inside the tolerance is unmatched). When the
  graphs are not isomorphic -- bond perception can differ between two determinations -- atoms are paired
  by position within 1-hop signature classes (element, bonded elements) with an element-only fallback,
  and the result says so (`graphs_differ` > 0, `bond_preserving = False`).
* `"strict"`: molecules with different bond graphs are different species and never match.
* `"ignore"`: the 0.1.0 positional pairing throughout; nothing is checked (`bond_preserving = None`).

Unequal atom counts (`allow_partial`) leave a rectangular assignment over the shared atoms; RMSD is
always over matched atoms.

### 4.2 Seeds (every stage)

Seeds overlay B's central molecule on A's, for each chirality searched (the inverted branch overlays
−B, a coordinate inversion, not an improper rotation):

* *Permutations.* For a molecule with at most 24 class-consistent atom permutations, each one starts a
  per-molecule trimmed ICP.
* *Principal axes.* Otherwise the 8 sign flips of the principal frame start the ICP. Every distinct
  converged overlay is kept (up to 16, de-duplicated by rounded transform), not just the best: a
  2-fold-symmetric arene has several near-equal central fits and only some bootstrap the packing.
* *Near-isometries.* A molecule with a C3 or higher axis (ferrocene, cubane, coronene,
  hexamethylenetetramine, cages) defeats both: too many permutations and a degenerate inertia tensor.
  An isometry is fixed by four points, so four well-spread anchor atoms of A are matched to the
  same-element quadruples of B whose six mutual distances agree within 0.3 Å (0.6 Å if that yields
  fewer than two maps), proper and improper; each quadruple's rigid motion predicts every other atom's
  image as the nearest same-element atom within 1.2 Å, and the bijective maps are Kabsch-fitted into
  seeds (at most 512 quadruples per pass; overlays worse than 1.5 Å, or within ~1° and 0.1 Å of a seed
  in hand, are dropped). A molecule whose atoms are each alone in their colour class gets none: its one
  bond-preserving map is the seed already in hand.

A converged seed whose correspondence breaks bonds is refitted on an isomorphism (up to four rounds),
so `rmsd_1`, the central molecule's RMSD, never rests on a chemically impossible map.

### 4.3 Screen and refinement order (every stage)

Every candidate of a shell is scored by how many of the shell's centroids land within 2 Å of a
same-species B image under the seed pose -- one distance computation for all seeds of a central pair --
and refined best score first (ties: the seed's RMSD rounded to 1e-6 Å, then enumeration order). A
candidate whose score trails the best `n_matched` so far by more than 8 molecules is skipped. That is a
measured shortcut, not a bound (refinement does pull molecules in): refining every candidate instead
changes no count on 8,021 real or 4,240 planted pairs and lowers two planted RMSDs, by up to 0.027 Å.

### 4.4 Trimmed ICP (every stage)

From a pose, alternate:

1. *Assignment.* Shell molecules are assigned to same-species B images by centroid distance; if every
   centroid's nearest image is a different one that is the optimal assignment, otherwise the Hungarian
   solver resolves it. A shell molecule with no image whose centroid lies inside the current inlier
   tolerance takes no part (a complete atom map cannot bring its RMSD below its centroid distance), so
   it cannot take the image a matchable molecule needs. Atom correspondences follow (4.1).
2. *Fit.* The Kabsch rotation and translation over the atoms of the molecules inside the inlier
   tolerance, with the proper-rotation correction.

The inlier tolerance follows `refine_schedule`: one iteration per entry (default `(1.5,)`), then
`mol_rmsd_tol` until the fit RMSD changes by less than 1e-5 Å, at most 8 iterations. Without the wider
first step a seed whose central molecule fits exactly but whose neighbours sit 1–2 Å off has a single
inlier, and a Kabsch fit over one molecule reproduces its own pose. The schedule changes the search
path, never the definition of a match: the reported assignment is always recomputed at `mol_rmsd_tol`.
The iteration is not monotone (refitting on the inliers can push one out), so the refinement reports
the pose it *visited* that matched the most molecules, not necessarily its fixed point. B's images are
restricted to the central pair's neighbourhood wherever that provably holds every image the pose can
reach.

### 4.5 Rescue of an incomplete overlay

A seed overlays the central molecule exactly; if every neighbour is displaced relative to it by more
than the first inlier tolerance -- the normal situation in a generated, relaxed or deformed structure
whose molecules each moved on their own -- the fit never leaves the seed pose although a compromise
pose matches most of the shell. So incomplete overlays are refined once more from their own pose with a
wide, slowly narrowing start, `(3, 2, 1.5)` Å and `(3, 2.5, 2, 1.75, 1.5, 1.25, 1.1)` Å, then the
tolerance, and a result is kept only if it is the better match. A complete overlay reported at a pose
the iteration only passed through is offered to the rescue too (its RMSD is not yet the least for its
molecules).

* `standard`: the best incomplete overlay of each chirality after the first pass, with both schedules.
* `exhaustive`: that, and at the end the best four of each chirality (the first with both schedules,
  the others with the long one), each followed by a *near-miss hill climb*: every molecule left just
  outside the tolerance (up to 1.5 Å) is added to the fit in turn, nearest first, and the refit is
  accepted if strictly more molecules are then inside.

### 4.6 Second pass over environment-distinct sites (`exhaustive`)

One central molecule per conformer is a complete list only while the molecules of a structure are
symmetry copies of one another. In a structure without that symmetry equal molecules sit in different
surroundings, and which of B's molecules lies on A's central one changes the match -- its count, and the
RMSD of a complete one. The second pass therefore takes one molecule per distinct *environment*: a
site's signature is the sorted distances from its centroid to the 24 nearest atoms of other molecules,
equal (within 5e-3 Å) for symmetry-equivalent sites, mirror images included. B's sites are tried in
every comparison, A's (which change the shell being matched) while the match is incomplete; at most 32
sites per structure and 64 central pairs. A structure with no more molecules than listed symmetry
operators has one site per conformer, so ordinary crystals pay nothing. With inversion off and no
improper symmetry of B to fold its hands together, the other hand of B's molecules joins this pass.

### 4.7 Neighbour anchors (`exhaustive`)

Every seed so far overlays the two central molecules, so a match in which A's central molecule is
itself the odd one out (its counterpart disordered, in another conformation, or simply the molecule that
moved most) is out of reach however well the rest fits. While the match is incomplete, each
same-species member of A's shell takes the central molecule's place as the anchor of the molecular
overlay (the shell is unchanged); the eight with the best screen are refined, and only while the
screen shows more molecules than the best match has.

### 4.8 Centroid seeds (`exhaustive`)

Every seed above overlays two molecules. Two kinds of match have no such starting point: one whose
only complete overlay is a compromise in which the anchoring molecule is itself poorly fitted (in
SUWMIG01/02 the full shell matches with the central molecule 0.85 Å out, while every molecular
overlay starts from its 0.27 Å fit and reaches 7 to 9 molecules), and one whose molecules cannot be
paired atom for atom (overlapping disorder sites kept in the molecule, NISLOQ02/03). The shell's
centroids still say where it lies. When the first pass and its rescue leave the match incomplete, A's
central centroid and two near neighbours (the first among the 4 nearest, the second among the 8
nearest) are matched to triples of B's same-species image centroids whose three sides agree within
0.5 Å; each matched triangle gives a pose, scored by how many shell centroids land within 1 Å of a
centroid of B. The best four distinct poses per central pair and chirality pass through the same
screen and refinement as any other candidate, best screen first and only while the screen shows more
molecules than the best match has; if one becomes the incumbent it is rescued (4.5) like the first
pass's best. Neighbours and poses are ordered on values rounded to 1e-6 Å, then by index, so the stage
is deterministic. A complete first pass never runs it.

### 4.9 Settling (every stage)

If the answer stands at a pose that was not a fixed point of the iteration (a visited pose, or one the
hill climb jumped to), it is refined once more from there in the ordinary way and kept if better.

### 4.10 Search tiers

`compare(..., search=...)` and `--search` choose how much work an incomplete match gets; the reported
overlay is checked in the same way in both tiers, so they differ in what they find, never in what
counts (`oxtalign/matching/constants.py`, `TIERS`).

| stage | `standard` (default) | `exhaustive` |
|---|---|---|
| first pass: one central molecule per conformer on each side, every candidate the screen passes | yes | yes |
| stop at the first settled complete match with RMSD_n ≤ 0.1 × `mol_rmsd_tol` | yes | no |
| rescue of the best incomplete overlay of each chirality (4.5) | yes | yes |
| centroid seeds for an incomplete first pass (4.8) | no | yes |
| second pass over environment-distinct sites of B, then A (4.6) | no | yes |
| neighbour anchors, 8 per central molecule (4.7) | no | yes |
| rescue of the best four per chirality, with the near-miss hill climb (4.5) | no | yes |
| settling refinement (4.9) | yes | yes |

A *settled* complete match is one at a fixed point of the refinement. Because `standard` stops there,
a complete match below 0.1 Å is reported at the first such overlay rather than the least-RMSD one, and
because it rescues only one overlay per chirality, it can find fewer molecules than `exhaustive` on a
structure whose molecules moved independently. The measured cost is in *Guaranteed and measured*.

**When to ask for `exhaustive`.** (i) A target with Z′ > 1, or a prediction of one built from a single
rigid conformer: `standard` takes one central molecule per conformer, and equal conformers in
different surroundings then stand for one another (a blind-test XXIX prediction matches 11 of 15
under `standard` and 15 of 15 under `exhaustive`). (ii) Ranking near misses: partial-match counts and
RMSDs are only reliable from `exhaustive`. (iii) Generated or relaxed structures whose molecules moved
independently. (iv) A disputed non-match. It does not help a structure that cannot be *assembled*:
for noisy structures whose molecules come within bonding distance, supply the bond list
(`bonds="file"`, or `reassemble=True` with a reference), see *Limits*.

## 5. Handedness without inversion

With `allow_inversion=False` (the default) only proper rotations are allowed, as in COMPACK, so a
crystal does not match its enantiomorph. But the hand that matters is that of
each molecule's whole environment: an achiral molecule on a general position of P2₁/c has left- and
right-handed sites, and the conformer de-duplication (mirror-invariant distances) keeps one of them.
The other-handed sites are reached through the crystal's own improper symmetry s, from the listed
operators, or found geometrically and verified on the whole cell (0.05 Å) for a P1 cell: an inverted
overlay of B is a proper overlay of s(B) = B. So the inverted branch is searched whenever A or B has such
an s, and an inverted result is re-expressed as the proper overlay it stands for; when neither has one,
an inverted overlay is a genuine enantiomorph and is not reported. The re-expressed overlay is refined
and scored again on the shell around the central molecule it names and against B as stored, because
the mirror shell can break a tie at the n-th contact differently and a geometric symmetry holds to a
tolerance; a proper overlay found directly wins if it is better. For a P1 cell the geometric symmetry
search costs about as much as a comparison, so it is deferred: both branches are searched, and the
symmetry is looked for only if an inverted overlay ends up the answer; if none exists, the proper
branch's own best stands, including candidates the screen had skipped on the strength of an inverted
overlay. The first pass uses the same central molecules with inversion allowed or not, so allowing
inversion searches a superset of first-pass candidates. Clusters have no lattice and no symmetry to look
for.

## 6. What is reported

* `rmsd_n` over the atoms of the matched molecules; `n_matched`; `per_molecule_rmsd`; `status`: `full`
  when all n are matched, `partial` when at least ⌈n × `match_fraction`⌉ (default ½) are, `failed`
  otherwise (and when nothing matched, with a NaN RMSD).
* `transform`, the 4×4 overlay of B onto A (applied to −B when `inverted`); `central_a`; `rmsd_1`, the
  central molecule's RMSD under the seed of the reported overlay (on a failed comparison, the best seed's);
  `radius_of_gyration` of both shells.
* `rmsd_capped`, a continuous whole-shell score for ranking: the atom-weighted RMSD over all n molecules
  with each molecule's deviation capped at `mol_rmsd_tol`, so an unmatched molecule costs exactly the cap;
  it lies in [0, `mol_rmsd_tol`], equals RMSD_n for a full match, and is the lowest value over every
  overlay refined -- usually, not necessarily, the one `transform` describes.
* `bond_preserving` (every matched molecule overlaid by a graph isomorphism; None with
  `topology="ignore"`) and `graphs_differ` (matched molecules paired by position because the graphs
  differ).
* `symmetric=True` runs both directions -- the shell is A's, so compare(A, B) and compare(B, A) can
  differ -- and keeps the better; the transform still maps B onto A, `anchor` (`"a"`/`"b"`) and
  `central_b` say whose shell was matched, and `rmsd_capped` is the lower of the two. It costs twice as
  much.
* `message`: why a comparison failed, and which side was re-assembled and how.

One overlay beats another if it matches more molecules, then if its RMSD is lower by more than 1e-9 Å;
the earlier one keeps a tie.

## 7. Determinism and tie-breaks

Every step is closed-form (Kabsch), an exact assignment (Hungarian) or an enumeration in a fixed order,
with no random seeds, timeouts or wall-clock decisions in the search, so the same inputs give the same
result bit for bit in any process and with any worker count (`batch` runs the same function in its
workers; its optional per-pair wall-clock guard is defensive only). Symmetry-equivalent sites agree only
to round-off, so every ordering that chooses among them -- the central molecule, shell membership at
the n-th contact, candidate and rescue order, equal-RMSD overlays -- compares values rounded to 1e-6 Å
and falls back on the index; the colour hash is integer arithmetic. Without the rounding, 1e-12 Å of
coordinate noise changed 519 of 10,082 results. Determinism is not continuity: with
it, the same noise still changes 14 of 8,021 real results, 12 of them complete matches whose RMSD moves
by at most 1.1e-5 Å.

## Guaranteed and measured

**By construction.** A reported result is a certificate: the transform applied to the shell around the
reported central molecule reproduces the reported count and RMSD, because the reported overlay is one a
refinement evaluated at `mol_rmsd_tol`. Each sub-step is exact for what it solves (Kabsch, Hungarian,
class-wise assignment; the isomorphism search up to its 64-node cap). The result is deterministic.

**Not guaranteed.** That the count is the maximum or the RMSD the minimum: the problem is non-convex and
the search is a heuristic, however many starts it tries.

**Measured** (a correctness audit run before the release):

* *Soundness.* An independent reader and verifier re-derived every claim on 8,082 real CSD pairs and
  5,000 planted deformations, in four modes: no false count, no false RMSD, no invalid shell; 2–3
  claims per mode in which more molecules are inside the tolerance at the reported pose than reported,
  all on pairs whose bond graphs differ.
* *Completeness.* An independent reference solver enumerates a start from every isomorphism of the
  anchor molecule; a theorem bounds how far those starts are from any match, and on real pairs it
  covers 59 % of matched molecules (63 % of complete matches entirely). Against the best answer known
  from every engine and the solver, on 938 real pairs chosen for being hard or disputed, the standard
  tier misses a match decision (≥ 8 of 15) on 15 and a full match on 3; exhaustive on 3 and 1;
  COMPACK on 191 and 203.
* *Standard against exhaustive* on every pair: on 8,021 real pairs exhaustive matches more molecules on
  490 (7 more complete matches) and gives a lower RMSD on 173 of 5,942 complete matches, by at most
  0.026 Å; on 4,240 planted deformations, more molecules on 1,076 (133 more complete) and a lower RMSD
  on 1,150 of 2,013 complete matches, by up to 0.28 Å. On the planted-solution
  benchmark with bonds supplied, 75.8 % of pairs reach the planted count under standard, 94.6 % under
  exhaustive.

## How this differs from COMPACK

COMPACK (Chisholm & Motherwell, *J. Appl. Cryst.* **38**, 228–231, 2005) matches two molecular
clusters by comparing intermolecular distances and angles within tolerances (20 % / 20° by default in
the CSD Python API), by a backtracking search under a timeout.

1. **No packing-geometry tolerances.** A molecule matches if its RMSD is below 1 Å; nothing else is a
   tolerance except the covalent-radius bond cutoff. COMPACK's verdict depends on its distance and angle
   tolerances: changing them from 50 %/75° to 20 %/20° changes n_matched on 548 of the 2,000 reference
   pairs, and it can call 15 molecules matched at an
   RMSD above 1 Å (25 pairs in the suite), which OXtalign never does.
2. **No timeouts, deterministic.** COMPACK re-run at identical settings changes n_matched on 14 of the
   2,000 pairs, and a 300 s instead of a 20 s timeout on 87; OXtalign gives the same answer every run.
3. **Exact sub-steps and many starts**, including the near-isometric maps of symmetric molecules, where
   a single-seed greedy match falls into a local optimum.
4. **Species by formula, correspondences by graph.** Molecules are gated by element formula before any
   atom map is sought, and the atom map is a graph isomorphism wherever the two bond graphs agree.
   COMPACK compares connectivity and can match the common part when a shell species' formula differs
   between two entries; OXtalign requires A's main species in B (`allow_partial` relaxes this to a
   15 % element-count difference) and leaves molecules of a species absent from B unmatched. On the
   2,000-pair reference that accounts for 71 COMPACK-only and 19 OXtalign-only match decisions.
5. **A's shell, both ways only on request.** The shell is always A's (B's shell is the overlay's image of
   it); COMPACK can score B's shell, which OXtalign does with `symmetric=True`.
6. **Free, fast, open.** No licence; about 3.4 ms per comparison on one core at the median (6.4 ms with reading
   both files), and process parallel.

## Limits

**Of the metric (shared with COMPACK).**

* *Finite-shell incompleteness.* For any fixed shell size, distinct crystals can share that local packing,
  for example by repeating a layer sequence with different stacking outside the shell. RMSD_n is a
  tunable, interpretable similarity, not a universal classifier.
* *Not continuous.* At near-ties the shell membership, the central molecule or an atom correspondence can
  switch and the answer jumps. Fine for thresholded duplicate detection; a Lipschitz invariant (PDD, AMD)
  is better for smooth ranking.

**Of this implementation.**

* *The default tier stops short.* `standard` gives up partial-match molecules and the least RMSD of some
  complete matches, most on structures whose molecules moved independently (numbers above); use
  `exhaustive` there. It is also not monotone in its candidates: adding B molecules as centrals inside
  it can lose molecules, because only the best first-pass overlay is rescued.
* *Seeds overlay the central molecules.* A better pose in which A's central molecule is itself
  unmatched or poorly fitted is reachable only through the neighbour anchors and centroid seeds of
  `exhaustive` (4.7, 4.8); `standard` does not look for it.
* *One central molecule per conformer in `standard`.* Equal conformers in different surroundings
  (Z′ > 1 built from one rigid conformer, a superstructure) are not tried separately; `exhaustive`
  tries environment-distinct sites, but its site signature (4.6) sees only the distances from the
  site's centroid to the 24 nearest foreign atoms, not the site molecule's own orientation, so sites
  that differ only beyond that reach, or only in orientation, are still merged. No such case was found
  on 8,082 real pairs; a supercell with one molecule turned is a synthetic one.
* *Overlapping disorder sites* left in a molecule (atoms of one molecule closer than 0.8 Å, 1.6 % of
  the CSD structures tested) give bond graphs that differ between determinations; select one
  configuration (`disorder="dominant"`) or use `exhaustive`.
* *Assembly of clashing structures.* Without a bond list, a structure whose molecules are pushed into
  bonding distance cannot be assembled: 15.2 % of the planted-deformation pairs give no answer with
  perceived bonds, 9.1 % with `reassemble=True`, none with the planted bond list. Molecules that genuinely interpenetrate stay merged.
* *Verified misses.* At the suite's harmonised settings, 32 of the 5,845 real pairs with a verified
  full match are not full under `standard` (30 under `exhaustive`; COMPACK misses 269): 19 search misses,
  10 structures that do not assemble (infinite bonded network), 3 whose species differ under OXtalign's
  bond perception.
* *Pairs whose bond graphs differ* are paired within 1-hop signature classes, which can cost more RMSD
  than the best element-preserving map: in the audit, 2–3 claims per mode left molecules out that are
  inside the tolerance at the reported pose.
* *An enantiomorph is not a match by default.* `allow_inversion=True` also tries the mirror image
  (`inverted` reports it): right for an achiral molecule in a handed packing (P4₁ against P4₃), wrong
  for a chiral molecule, whose mirror crystal holds the other enantiomer. 204 of 8,021 real pairs are
  complete matches only with inversion.
* *Inversion as a superset* holds for the first-pass candidates, not for every result: with
  `exhaustive` the proper-only search reports more molecules on 1 of 8,021 real and 3 of 4,240 planted
  pairs, because a re-expressed overlay is re-scored on the shell its central molecule names.
* *The isomorphism search* is capped at 64 nodes per correction; past that it returns the best
  isomorphism found.
* *Disorder is a filter, not a search*; `compare` does not search over joint configurations of both
  sides.
* *`allow_partial`* accepts a close formula within a 15 % heavy-atom difference and overlays the shared
  scaffold: useful for salts and disorder drift, a threshold rather than a maximum common substructure.
* *No tie-aware shell.* Exactly n images are taken with a fixed tie-break; a borderline n-th contact is
  not flagged.
* *Polymers* (infinite bonded networks) are out of scope.
* *Batch start-up.* On Linux with Python 3.14 or later the default process start method is forkserver,
  under which `batch` workers each receive a pickled copy of the loaded structures; start-up then grows
  with workers × structures.
