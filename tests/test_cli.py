"""The CLI verbs, the bare two-file legacy form, and the overlay writers."""
import csv
import json
import shutil
from pathlib import Path

from oxtalign.cli import main


def test_bare_two_files_is_compare(exp, capsys):
    assert main([str(exp / "HOLSUX" / "HOLSUX.cif"), str(exp / "HOLSUX" / "HOLSUX01.cif")]) == 0
    out = capsys.readouterr().out
    assert "RMSD_15 = 0.09" in out and "matched 15/15" in out


def test_compare_json_and_profile(exp, capsys):
    a, b = str(exp / "HOLSUX" / "HOLSUX.cif"), str(exp / "HOLSUX" / "HOLSUX01.cif")
    main(["compare", a, b, "--json"])
    d = json.loads(capsys.readouterr().out)
    assert d["n_matched"] == 15 and d["status"] == "full" and abs(d["rmsd_n"] - 0.0925) < 1e-3
    main(["compare", a, b, "--profile"])
    assert capsys.readouterr().out.count("matched 15/15") == 3


def test_matrix_legacy_flag_and_csv(exp, tmp_path, capsys):
    files = [str(exp / "HOLSUX" / "HOLSUX.cif"), str(exp / "HOLSUX" / "HOLSUX01.cif"),
             str(exp / "CAPRYL.cif")]
    out = tmp_path / "m.csv"
    assert main([*files, "--matrix", "--csv", str(out)]) == 0
    rows = list(csv.reader(open(out)))
    assert rows[0] == ["file", *files]
    assert float(rows[1][2]) < 0.1 and rows[1][3] == "inf" and rows[3][3] == "0.000000"


def test_dedup_groups_matching_packings(exp, tmp_path, capsys):
    files = [str(exp / "HOLSUX" / "HOLSUX.cif"), str(exp / "HOLSUX" / "HOLSUX01.cif"),
             str(exp / "CAPRYL.cif"), str(exp / "ROY" / "QAXMEH24.cif"), str(exp / "ROY" / "ROY_R05.cif")]
    out = tmp_path / "clusters.csv"
    assert main(["dedup", *files, "--csv", str(out)]) == 0
    text = capsys.readouterr().out
    assert "4 distinct packings among 5 structures" in text
    rows = list(csv.DictReader(open(out)))
    by_file = {r["file"]: r for r in rows}
    assert by_file[files[0]]["cluster"] == by_file[files[1]]["cluster"]
    assert by_file[files[3]]["cluster"] != by_file[files[4]]["cluster"]
    assert by_file[files[1]]["representative"] == files[0]


def test_score_predictions_against_truth_directory(exp, tmp_path, capsys):
    preds = tmp_path / "preds"
    preds.mkdir()
    shutil.copy(exp / "HOLSUX" / "HOLSUX01.cif", preds / "HOLSUX_pred1.cif")
    shutil.copy(exp / "CAPRYL.cif", preds / "HOLSUX_pred2.cif")            # wrong compound -> fails
    out = tmp_path / "scores.csv"
    assert main(["score", str(preds), "--truth", str(exp / "HOLSUX"), "--csv", str(out)]) == 0
    text = capsys.readouterr().out
    assert "1/2 predictions match" in text
    rows = {r["file"]: r for r in csv.DictReader(open(out))}
    assert rows["HOLSUX_pred1.cif"]["passed"] == "True" and rows["HOLSUX_pred2.cif"]["passed"] == "False"


def test_overlay_writes_html_and_pdb(exp, tmp_path, capsys):
    a, b = str(exp / "HOLSUX" / "HOLSUX.cif"), str(exp / "HOLSUX" / "HOLSUX01.cif")
    html, pdb = tmp_path / "o.html", tmp_path / "o.pdb"
    assert main(["overlay", a, b, "-o", str(html), "--pdb", str(pdb)]) == 0
    assert "matched 15/15" in capsys.readouterr().out
    page = html.read_text()
    assert page.startswith("<!DOCTYPE html>") and '"role": "B"' in page
    lines = pdb.read_text().splitlines()
    atoms = [ln for ln in lines if ln.startswith("HETATM")]
    chains = {ln[21] for ln in atoms}
    per_chain = {c: sum(ln[21] == c for ln in atoms) for c in chains}
    assert chains == {"A", "B"} and per_chain["A"] == per_chain["B"] > 0   # same atoms on both sides
    assert all(len(ln) == 78 for ln in atoms)                              # fixed-column PDB records
    assert any(ln.startswith("CONECT") for ln in lines) and lines[-1] == "END"
    assert max(float(ln[60:66]) for ln in atoms if ln[21] == "B") < 1.0    # B-factor = per-molecule RMSD


def test_search_option_reaches_every_verb(exp, tmp_path, capsys, monkeypatch):
    """--search is handed to the comparison by compare, matrix, dedup, score and overlay alike."""
    import sys

    import pytest

    seen = []
    for module in (sys.modules["oxtalign.compare"], sys.modules["oxtalign.batch"]):
        original = module.compare_structures

        def spy(*args, _original=original, **kw):
            seen.append(kw.get("search"))
            return _original(*args, **kw)

        monkeypatch.setattr(module, "compare_structures", spy)
    a, b = str(exp / "HOLSUX" / "HOLSUX.cif"), str(exp / "HOLSUX" / "HOLSUX01.cif")
    preds = tmp_path / "preds"
    preds.mkdir()
    shutil.copy(exp / "HOLSUX" / "HOLSUX01.cif", preds / "HOLSUX_pred1.cif")
    for argv in (["compare", a, b], ["compare", a, b, "--profile"], ["matrix", a, b], ["dedup", a, b],
                 ["score", str(preds), "--truth", str(exp / "HOLSUX")],
                 ["overlay", a, b, "-o", str(tmp_path / "o.html")]):
        seen.clear()
        assert main([*argv, "--search", "exhaustive"]) == 0
        assert seen and set(seen) == {"exhaustive"}, argv
    seen.clear()
    assert main(["compare", a, b]) == 0 and seen == ["standard"]
    with pytest.raises(SystemExit):
        main(["compare", a, b, "--search", "quick"])
    capsys.readouterr()


def test_version_flag(capsys):
    import pytest

    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and capsys.readouterr().out.startswith("oxtalign 0.")


def test_score_and_profile_take_the_shared_match_options(exp, tmp_path, capsys):
    a, b = str(exp / "HOLSUX" / "HOLSUX.cif"), str(exp / "HOLSUX" / "HOLSUX01.cif")
    preds = tmp_path / "preds"
    preds.mkdir()
    shutil.copy(b, preds / "HOLSUX_pred1.cif")
    shared = ["--n", "12", "--tol", "1.2", "--no-inversion", "--topology", "ignore", "--symmetric",
              "--allow-partial", "--bonds", "perceive", "--search", "exhaustive"]
    assert main(["score", str(preds), "--truth", str(exp / "HOLSUX"), "--reassemble", *shared]) == 0
    assert "1/1 predictions match" in capsys.readouterr().out
    assert main(["compare", a, b, "--profile", "--reassemble", *shared]) == 0
    assert capsys.readouterr().out.count("matched 12/12") == 3
    for verb in (["matrix", a, b], ["dedup", a, b], ["overlay", a, b, "-o", str(tmp_path / "o.html")]):
        assert main([*verb, *shared]) == 0
    capsys.readouterr()


def test_overlay_follows_the_anchor_of_a_symmetric_match():
    """With symmetric=True the overlay draws the shell the reported match was found on."""
    from oxtalign import compare
    from oxtalign.overlay import build_overlay
    pred = sorted((Path(__file__).parent / "data" / "predicted").glob("CAPRYL_seed*_sample_0.cif"))
    checked = 0
    for a in pred[:6]:
        for b in pred[:6]:
            if a == b:
                continue
            r = compare(str(a), str(b), symmetric=True)
            payload = build_overlay(str(a), str(b), symmetric=True)
            assert payload["n_matched"] == r.n_matched
            for role in ("A", "B"):
                matched = [m for m in payload["molecules"] if m["role"] == role and m["matched"]]
                assert sorted(m["rmsd"] for m in matched) == [round(x, 4) for x in r.per_molecule_rmsd]
            assert payload.get("reference", "a") == r.anchor
            checked += r.anchor == "b"
    assert checked, "no b-anchored pair among the fixtures: pick different ones"


def test_overlay_keeps_matcher_assignments_for_ritonavir(exp):
    from oxtalign.overlay import compare_overlay

    crystals = exp / "Ritonavir"
    result, payload = compare_overlay(str(crystals / "YIGPIO05.cif"), str(crystals / "YIGPIO06.cif"))
    for role in ("A", "B"):
        molecules = [m for m in payload["molecules"] if m["role"] == role]
        matched = [m for m in molecules if m["matched"]]
        assert len(matched) == result.n_matched
        assert sorted(m["rmsd"] for m in matched) == [round(x, 4) for x in result.per_molecule_rmsd]
        assert all(m["rmsd"] is None for m in molecules if not m["matched"])
