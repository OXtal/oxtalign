# Changelog

## 0.2.1

- Fixed: atom maps now minimise RMSD (squared distances); 0.2.0 could overstate a molecule's RMSD by up to 0.09 Å.

## 0.2.0

**Behaviour changes**

- Mirror images no longer match by default (`allow_inversion=False`; CLI `--inversion` turns it on). A
  crystal still reaches its own mirror-image sites through its symmetry; only a true enantiomorph is
  rejected, as in COMPACK.
- Atom correspondences preserve bonds wherever the two molecules' bond graphs agree
  (`topology="auto"`; `"ignore"` restores the 0.1.0 pairing, `"strict"` requires equal graphs).
- Two search tiers: `search="standard"` (default) stops at the first good complete match;
  `search="exhaustive"` works harder on an incomplete one. Use it for Z′ > 1 targets, for ranking near
  misses, and for generated or relaxed structures.
- Tie-breaks are deterministic and no longer depend on the last bits of the coordinates.

**Added**

- A browser app (`web/`): compare two structures or score a batch of predictions entirely in the
  browser; nothing is uploaded.
- Molecules from a CIF's own bond list (`bonds="file"`) and reference-guided assembly
  (`reassemble=True`, `load(like=...)`) for noisy or predicted structures whose molecules touch.
- `rmsd_capped`, a continuous whole-shell score for ranking; `symmetric=True`; the result fields
  `bond_preserving` and `graphs_differ`. Every CLI verb takes the same comparison options.

**Faster**

- Reading a pair of CIFs is 6.7× faster than in 0.1.0 (2.7 ms at the median); reading and comparing a
  pair takes 6.4 ms at the median on one core, and 64 workers run 11,200 comparisons per second. Large
  shells (n ≥ 100) and the slowest pairs improved most.

**Fixed**

- Without inversion, a match that needed the other-handed site of an achiral packing was missed.
- Search defects that lost molecules: an unmatchable molecule could take a matchable one's place, and the
  refinement could end on a worse pose than one it had visited. `exhaustive` also tries
  environment-distinct sites, neighbour anchors and centroid-based poses.
- The contact shell of a strongly anisotropic cell could miss nearer molecules.
- Covalent radii for every element through Cm; an mmCIF without a bond list is bond-perceived instead of
  split into atoms; an infinite bonded network says so in its error.

## 0.1.0

First public release.

- RMSD_n engine: deterministic COMPACK-style packing comparison for experimental CIFs, predicted mmCIF
  clusters, and in-memory structures (`from_arrays`, `from_ase`, `from_pymatgen`).
- CLI verbs `compare`, `matrix`, `dedup`, `score`, `overlay`; parallel batch API with balanced dispatch.
- Interactive HTML overlay viewer and PDB export.
- Benchmarks against CCDC COMPACK bundled under `benchmark/`, figures under `docs/figures/`.
