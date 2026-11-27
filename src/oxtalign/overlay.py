"""Reconstruct a packing-similarity overlay for visualization (the "save outputs" flag).

The overlay draws the winning comparison's reference shell and assigned partners in its
coordinate frame. For unmatched shell molecules it can also display nearby, unassigned images
of the same species for context.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .cluster import molecule_images, nearest_shell
from .compare import compare, load
from .matching.candidates import interior_order, primary_species, unique_conformers
from .matching.constants import MIN_VOLUME_PER_ATOM
from .model import ComparisonResult, Structure


def _pick_central(struct) -> int:
    """The primary central molecule index in ``struct``, chosen exactly as the matcher does.

    The matcher anchors on the largest species (most atoms), orders its molecules from the
    structure centre outward, dedups conformers, and uses the first as the primary central. We
    reproduce that here so the reconstructed A-shell matches the one the comparison ran on.
    """
    primary = primary_species(struct)
    ordered = interior_order(struct, primary)
    uniq = unique_conformers(struct.molecules, ordered)
    return uniq[0] if uniq else ordered[0]


def _cell_frame(struct, central_idx: int, offset=0):
    """The unit cell containing the central molecule, as (origin, a, b, c) cartesian vectors.

    Anchored at the cell the central molecule sits in so the box sits among the displayed shell.
    Returns None for cell-less inputs (predicted clusters).
    """
    cell = struct.cell
    if cell is None:
        return None
    lat = cell.lattice_vectors                       # rows a, b, c (cartesian)
    frac = cell.cart_to_frac(struct.molecules[central_idx].centroid + offset)
    origin = np.floor(frac) @ lat
    return origin, lat[0], lat[1], lat[2]


def _cell_record(origin, a, b, c, decimals: int = 3) -> dict:
    def r(v):
        return np.round(np.asarray(v, dtype=float), decimals).tolist()
    return {"origin": r(origin), "a": r(a), "b": r(b), "c": r(c)}


def _mol_record(mol, role: str, shell_index: int, *, matched: bool,
                rmsd: float | None, coords: np.ndarray, decimals: int = 3) -> dict:
    return {
        "role": role,
        "shell_index": int(shell_index),
        "species": mol.species_key,
        "matched": bool(matched),
        "rmsd": None if rmsd is None else round(float(rmsd), 4),
        "elements": list(mol.elements),
        "coords": np.round(np.asarray(coords, dtype=float), decimals).tolist(),
        "bonds": [[int(i), int(j)] for (i, j) in mol.bonds],
    }


def build_overlay(a_cif: str | Structure, b_cif: str | Structure, *, n: int = 15, match_tol: float = 1.0,
                  **compare_kw) -> dict:
    """Compute the overlay payload (dict) without writing a file. Inputs are CIF paths or Structures.

    ``compare_kw`` are the options of `compare`; the loading ones (``include_hydrogens``,
    ``drop_minor_occupancy``, ``bonds``) apply to path inputs.
    """
    return compare_overlay(a_cif, b_cif, n=n, match_tol=match_tol, **compare_kw)[1]


def compare_overlay(a: str | Structure, b: str | Structure, *, n: int = 15, match_tol: float = 1.0,
                    **compare_kw) -> tuple[ComparisonResult, dict]:
    """Compare once and return the result and the matching viewer payload."""
    def _prep(x):
        return x if isinstance(x, Structure) else load(
            x, include_hydrogens=compare_kw.get("include_hydrogens", False),
            drop_minor_occupancy=compare_kw.get("drop_minor_occupancy", True),
            bonds=compare_kw.get("bonds", "auto"))

    A, B = _prep(a), _prep(b)
    compare_kw.setdefault("mol_rmsd_tol", match_tol)
    result = compare(A, B, n=n, _overlay=True, **compare_kw)
    if result.anchor == "b":
        A, B = B, A
    transform = getattr(result, "_overlay_transform", result.transform)

    rmsd_n = result.rmsd_n
    payload: dict = {
        "rmsd_n": None if (rmsd_n is None or np.isnan(rmsd_n)) else round(float(rmsd_n), 4),
        "n": int(n),
        "n_matched": int(result.n_matched),
        "status": result.status,
        "inverted": bool(result.inverted),
        "a_source": A.source,
        "b_source": B.source,
        "match_tol": float(compare_kw["mol_rmsd_tol"]),
        "molecules": [],
    }
    if result.anchor == "b":
        payload["reference"] = "b"

    # A collapsed lattice was rejected before matching because expanding it can exhaust memory.
    atoms = sum(m.n_atoms for m in A.molecules)
    if A.cell is not None and A.cell.volume < MIN_VOLUME_PER_ATOM * atoms:
        payload["message"] = result.message
        return result, payload

    central = result.central_b if result.anchor == "b" else result.central_a
    if central < 0:
        central = _pick_central(A)
    shell = nearest_shell(A, central, n)
    partners = getattr(result, "_overlay_partners", {})
    a_records = [_mol_record(m, "A", i, matched=i in partners, rmsd=partners[i][2] if i in partners
                             else None, coords=m.coords) for i, m in enumerate(shell)]

    cell_a = _cell_frame(A, central)
    if cell_a is not None:
        payload["cell_a"] = _cell_record(*cell_a)
    if transform is None:
        payload["molecules"] = a_records
        payload["message"] = result.message
        return result, payload

    R, t = transform[:3, :3], transform[:3, 3]
    sign = -1 if result.inverted else 1
    if partners:
        base, offset, _ = partners[min(partners)]
        cell_b = _cell_frame(B, base, sign * offset)
        if cell_b is not None:
            o, ea, eb, ec = cell_b
            payload["cell_b"] = _cell_record(_map(o, sign, R, t),
                                             (sign * ea) @ R.T, (sign * eb) @ R.T, (sign * ec) @ R.T)

    b_records = []
    for i, (base, offset, rmsd) in partners.items():
        mol = B.molecules[base]
        posed = (sign * mol.coords + offset) @ R.T + t
        b_records.append(_mol_record(mol, "B", i, matched=True, rmsd=rmsd, coords=posed))
    if len(partners) < len(shell):
        b_records.extend(_unmatched_images(shell, B, partners, n, sign, R, t))
    payload["molecules"] = a_records + sorted(b_records, key=lambda m: m["shell_index"])
    return result, payload


def _unmatched_images(shell, B, partners, n, sign, R, t):
    """Show nearby unused images of rejected shell molecules without assigning an RMSD."""
    cent, bases, offsets = molecule_images(B, n)
    posed = _map(cent, sign, R, t)
    species = np.array([B.molecules[i].species_key for i in bases])
    used = {(base, tuple(sign * offset)) for base, offset, _ in partners.values()}
    for i, mol in enumerate(shell):
        if i in partners:
            continue
        candidates = np.flatnonzero(species == mol.species_key)
        dist = np.linalg.norm(posed[candidates] - mol.centroid, axis=1)
        for j in candidates[dist.argsort(kind="stable")]:
            base, offset = bases[j], offsets[j]
            key = (base, tuple(offset))
            if key in used:
                continue
            used.add(key)
            other = B.molecules[base]
            yield _mol_record(other, "B", i, matched=False, rmsd=None,
                              coords=_map(other.coords + offset, sign, R, t))
            break


def _map(coords: np.ndarray, sign: int, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Map B-frame coords into A's frame: mapped = (sign*coords) @ R.T + t."""
    return (sign * np.asarray(coords, dtype=float)) @ R.T + t


def save_overlay(a_cif: str, b_cif: str, out_json: str, n: int = 15,
                 match_tol: float = 1.0, **compare_kw) -> dict:
    """Build the overlay payload and write it to ``out_json``. Returns the payload dict."""
    payload = build_overlay(a_cif, b_cif, n=n, match_tol=match_tol, **compare_kw)
    with open(out_json, "w") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    return payload


# The interactive viewer is a single self-contained HTML template (no CDN/deps) that renders the
# overlay payload on a canvas. We inject the real payload between these markers in its <script>.
_VIEWER_TEMPLATE = Path(__file__).with_name("viewer_template.html")
_JSON_START, _JSON_END = "/*__OVERLAY_JSON__*/", "/*__END__*/"


def render_html(payload: dict) -> str:
    """Embed an overlay ``payload`` into the bundled viewer template -> a complete HTML document."""
    body = _VIEWER_TEMPLATE.read_text()
    i = body.index(_JSON_START) + len(_JSON_START)
    j = body.index(_JSON_END)
    data = json.dumps(payload, ensure_ascii=True).replace("</", "<\\/")  # neutralize literal </script>
    body = body[:i] + " " + data + " " + body[j:]
    return ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            + body + "\n</html>\n")


def save_html(a_cif: str, b_cif: str, out_html: str, *, n: int = 15,
              match_tol: float = 1.0, **compare_kw) -> dict:
    """Compute a match overlay and write a self-contained interactive 3D viewer to ``out_html``.

    Open the file in any browser: drag to rotate, scroll to zoom, toggle A / B / matched-only.
    ``compare_kw`` accepts the usual ``compare`` options (allow_inversion, allow_partial,
    include_hydrogens, ...). Returns the overlay payload dict.
    """
    payload = build_overlay(a_cif, b_cif, n=n, match_tol=match_tol, **compare_kw)
    Path(out_html).write_text(render_html(payload))
    return payload


def pdb_text(payload: dict) -> str:
    """The overlay as one PDB model: A's coordination shell is chain A, the overlaid B molecules chain B,
    one residue per molecule, B-factor = that molecule's accepted overlay RMSD (zero if unmatched),
    CONECT records from the perceived bonds. Opens in Mercury, ChimeraX, VESTA, PyMOL, ...
    """
    rmsd_n = payload["rmsd_n"]
    lines = [f"REMARK   1 oxtalign overlay: RMSD_{payload['n']} = {rmsd_n if rmsd_n is not None else 'nan'}  "
             f"matched {payload['n_matched']}/{payload['n']}  status {payload['status']}",
             f"REMARK   1 chain A = {payload['a_source']}",
             f"REMARK   1 chain B = {payload['b_source']} mapped into A's frame",
             "REMARK   1 B-factor = accepted molecular RMSD in A (zero for unmatched molecules)"]
    conect: list[str] = []
    serial = 1
    for mol in payload["molecules"]:
        chain, resseq = mol["role"], (mol["shell_index"] + 1) % 10000
        bfactor = min(float(mol["rmsd"]) if mol["rmsd"] is not None else 0.0, 999.99)
        start = serial
        for el, (x, y, z) in zip(mol["elements"], mol["coords"], strict=True):
            name = f"{el:>2s}  " if len(el) == 2 else f" {el:<3s}"
            lines.append(f"HETATM{serial % 100000:5d} {name} MOL {chain}{resseq:4d}    "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{bfactor:6.2f}          {el:>2s}")
            serial += 1
        conect.extend(f"CONECT{(start + i) % 100000:5d}{(start + j) % 100000:5d}" for i, j in mol["bonds"])
    return "\n".join(lines + conect + ["END"]) + "\n"


def save_pdb(a_cif, b_cif, out_pdb: str, *, n: int = 15, match_tol: float = 1.0, **compare_kw) -> dict:
    """Compute a match overlay and write it as a two-chain PDB (see :func:`pdb_text`)."""
    payload = build_overlay(a_cif, b_cif, n=n, match_tol=match_tol, **compare_kw)
    Path(out_pdb).write_text(pdb_text(payload))
    return payload
