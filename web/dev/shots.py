#!/usr/bin/env python3
"""Drive the real app headlessly, check it end to end, and save screenshots.

    uv run --with playwright python web/dev/shots.py OUT_DIR [--browser chromium|firefox|webkit]

Covers, in light and dark at desktop width and on a phone-sized screen: start-up, the three Compare
examples, exports, options (shell size, thorough search), pasted and unreadable input, the file
picker, files dropped on a slot (Chromium, through the DevTools protocol), the Batch example with
its CSV, the About tab, and the service worker (a repeat visit with the HTTP cache off, and an
offline reload).

Exits non-zero if the page logs an error, makes a request off its own origin, or a flow fails.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).parent))
from bench import WEB, Quiet, serve  # noqa: E402

problems: list[str] = []
EX = WEB / "examples" / "predicted"


# Firefox warns that Pyodide's WebAssembly uses the older exception-handling instructions. That is
# about how the pinned runtime was compiled, not about this site, and nothing fails; it is counted
# and reported rather than treated as a failure.
TOLERATED = ("The WebAssembly exception handling 'try' instruction is deprecated",)
tolerated: dict[str, int] = {}


def on_console(m):
    if m.type not in ("error", "warning"):
        return
    for known in TOLERATED:
        if known in m.text:
            tolerated[known] = tolerated.get(known, 0) + 1
            return
    problems.append(f"console {m.type}: {m.text}")


def watch(page, base):
    page.on("console", on_console)
    page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
    page.on("request", lambda r: problems.append(f"off-origin request: {r.url}")
            if not r.url.startswith((base, "data:", "blob:")) else None)


def full(page, path):
    """A full-page screenshot from the top (so the sticky header is drawn where it belongs)."""
    page.evaluate("scrollTo(0, 0)")
    page.wait_for_timeout(80)
    page.screenshot(path=path, full_page=True)


def ready(page):
    page.wait_for_function("() => document.getElementById('runtime').dataset.state === 'ready'", timeout=120000)


def result_done(page, root="#compare-result"):
    page.wait_for_selector(f"{root} .viewer canvas", timeout=120000)


def headline(page, root="#compare-result"):
    stats = " | ".join(page.locator(f"{root} .stat .v").all_inner_texts()).replace("\n", " ")
    return f"{page.locator(f'{root} .verdict h2').inner_text()} | {stats}"


def folder_fixture(tmp: Path) -> Path:
    """A folder as a user would drop it: sub-folders, a stray file, and one file name used twice."""
    root = tmp / "landscape"
    (root / "run1").mkdir(parents=True)
    (root / "run2" / "deep").mkdir(parents=True)
    for i in range(3):
        shutil.copy(EX / f"CAPRYL_seed{i}_sample_0.cif", root / "run1" / f"seed{i}.cif")
    for i in range(3, 6):
        shutil.copy(EX / f"CAPRYL_seed{i}_sample_0.cif", root / "run2" / "deep" / f"seed{i}.cif")
    shutil.copy(EX / "CAPRYL_seed6_sample_0.cif", root / "run2" / "seed0.cif")     # same name as run1/seed0.cif
    (root / "notes.txt").write_text("not a structure\n")
    return root


def desktop(browser, base, out, theme, engine, tmp):
    ctx = browser.new_context(viewport={"width": 1360, "height": 900}, device_scale_factor=2, color_scheme=theme,
                              accept_downloads=True)
    page = ctx.new_page()
    watch(page, base)
    t = time.perf_counter()
    page.goto(base + "/")
    page.wait_for_selector(".drop")
    print(f"[{theme}] first paint {time.perf_counter() - t:.2f} s")
    page.screenshot(path=out / f"01-loading-{theme}.png")
    ready(page)
    print(f"[{theme}] ready {time.perf_counter() - t:.2f} s")
    page.screenshot(path=out / f"02-ready-{theme}.png")

    # Compare: each example
    for i, (name, first) in enumerate([("same", "aspirin_form_I_300K"), ("partial", "aspirin_form_II"), ("different", "paracetamol_form_II")]):
        page.locator("#examples .chip").nth(i).click()
        page.wait_for_function("(f) => document.querySelector('[data-slot=b] .name')?.textContent.includes(f)", arg=first, timeout=60000)
        result_done(page)
        want = {"same": "| 15 / 15 |", "partial": "| 11 / 15 |", "different": "| 1 / 15 |"}[name]
        deadline = time.perf_counter() + 60          # the previous example's result is replaced in place
        while want not in headline(page) and time.perf_counter() < deadline:
            page.wait_for_timeout(100)
        print(f"[{theme}] compare {name}: {headline(page)}")
        assert want in headline(page), f"example {name!r}: expected {want}"
        if name == "same":
            page.get_by_role("button", name="Unit cells").click()
        page.wait_for_timeout(150)
        full(page, out / f"03-compare-{name}-{theme}.png")
    if theme == "light":
        canvas = page.locator("#compare-result .viewer canvas")
        original = canvas.evaluate("(c) => c.toDataURL()")
        bounds = canvas.bounding_box()
        assert bounds and bounds["width"] > 100 and bounds["height"] > 100
        page.get_by_role("button", name="Zoom in").click()
        assert canvas.evaluate("(c) => c.toDataURL()") != original, "zoom control did not redraw the overlay"
        page.get_by_role("button", name="Reset view").click()
        canvas.press("ArrowLeft")
        assert canvas.evaluate("(c) => c.toDataURL()") != original, "keyboard rotation did not redraw the overlay"
        coverage = page.locator("#compare-result .coverage")
        assert not coverage.evaluate("(d) => d.open")
        coverage.locator("summary").click()
        coverage.locator("tbody tr").nth(2).wait_for()
        with page.expect_download() as d:
            page.get_by_role("button", name="Everything .json").click()
        data = json.loads(Path(d.value.path()).read_text())
        for role in ("A", "B"):
            molecules = [m for m in data["overlay"]["molecules"] if m["role"] == role and m["matched"]]
            assert len(molecules) == data["result"]["n_matched"]
            assert sorted(m["rmsd"] for m in molecules) == [round(x, 4) for x in data["result"]["per_molecule_rmsd"]]
        with page.expect_download() as d:
            page.get_by_role("button", name="Viewer .html").click()
        html = Path(d.value.path()).read_text()
        assert "__OVERLAY_JSON__" in html and '"molecules"' in html, "exported viewer is empty"
        with page.expect_download() as d:
            page.get_by_role("button", name="Overlay .pdb").click()
        pdb = Path(d.value.path()).read_text()
        assert pdb.startswith("REMARK") and "HETATM" in pdb, "exported PDB is empty"
        with page.expect_download() as d:
            page.get_by_role("button", name="Numbers .csv").click()
        head = Path(d.value.path()).read_text().splitlines()[0]
        assert "rmsd_capped" in head and "graphs_differ" in head, "pair CSV lacks the 0.2.0 columns"
        print(f"[{theme}] exports ok: html {len(html)} B, pdb {len(pdb)} B, csv columns {head}")

        # PDB and XYZ input: chain A of that export (a 15-molecule cluster), pasted once as PDB and
        # once converted to XYZ, must read as the same structure
        atoms = [ln for ln in pdb.splitlines() if ln.startswith(("ATOM", "HETATM")) and ln[21] == "A"]
        xyz = f"{len(atoms)}\nchain A of the exported overlay\n" + "\n".join(
            f"{(ln[76:78].strip() or ln[12:14].strip()).capitalize()} {ln[30:38]} {ln[38:46]} {ln[46:54]}" for ln in atoms) + "\n"
        for slot, text in (("a", "\n".join(atoms) + "\nEND\n"), ("b", xyz)):
            page.locator(f'[data-slot="{slot}"] .clear').click()
            page.locator(f'[data-slot="{slot}"]').get_by_role("button", name="paste text").click()
            page.locator(f'[data-slot="{slot}"] textarea').fill(text)
            page.locator(f'[data-slot="{slot}"]').get_by_role("button", name="Use this").click()
        result_done(page)
        got = headline(page)
        print(f"[{theme}] pasted PDB vs pasted XYZ of the same cluster: {got} | "
              f"{page.locator('[data-slot=a] .meta').inner_text()} | {page.locator('[data-slot=b] .meta').inner_text()}")
        assert "15 / 15" in got and "0.000" in got, "PDB and XYZ input of one cluster should match exactly"

        # the file picker, on a pair whose answer depends on the direction
        page.locator('[data-slot="a"] input[type=file]').set_input_files(str(EX / "CAPRYL_seed0_sample_0.cif"))
        page.locator('[data-slot="b"] input[type=file]').set_input_files(str(EX / "CAPRYL_seed13_sample_0.cif"))
        page.wait_for_function("() => document.querySelector('[data-slot=b] .name')?.textContent.includes('seed13')")
        result_done(page)
        print(f"[{theme}] file picker, one direction: {headline(page)}")
        # options: thorough
        page.locator("#compare-options summary").click()
        assert page.locator("#tab-compare").get_by_label("Both directions").count() == 0
        page.locator("#tab-compare").get_by_label("Thorough search").check()
        page.wait_for_selector("#compare-result .badge:has-text('thorough search')", timeout=300000)
        result_done(page)
        print(f"[{theme}] thorough: {headline(page)} | computed in {page.locator('#compare-result .kv dd').last.inner_text()}")
        page.locator("#tab-compare").get_by_label("Thorough search").uncheck()
        page.wait_for_function("() => document.querySelector('#compare-result .viewer canvas')"
                               " && !document.querySelector('#compare-result').textContent.includes('thorough search')", timeout=120000)
        # change n
        page.locator("#opt-compare-n").fill("6")
        page.locator("#opt-compare-n").press("Enter")
        page.wait_for_function("() => document.querySelector('#compare-result .stat .of')?.textContent.includes('/ 6')", timeout=60000)
        full(page, out / f"04-compare-options-{theme}.png")
        # paste path + an unreadable input
        page.locator('[data-slot="b"] .clear').click()
        page.get_by_role("button", name="paste text").click()
        page.locator('[data-slot="b"] textarea').fill("this is not a structure")
        page.get_by_role("button", name="Use this").click()
        page.wait_for_selector('[data-slot="b"] .meta.err')
        print(f"[{theme}] bad input message:", page.locator('[data-slot="b"] .meta.err').inner_text())
        full(page, out / f"05-compare-error-{theme}.png")

    # two files dropped on one Compare slot fill both: Chromium only, a real OS-level drag through DevTools
    if theme == "light" and engine == "chromium":
        page.goto(base + "/#compare")
        slot = page.locator('[data-slot="a"] .drop').bounding_box()
        x, y = slot["x"] + slot["width"] / 2, slot["y"] + slot["height"] / 2
        data = {"items": [], "files": [str(EX / "CAPRYL_seed10_sample_0.cif"), str(EX / "CAPRYL_seed13_sample_0.cif")], "dragOperationsMask": 1}
        cdp = ctx.new_cdp_session(page)
        for kind in ("dragEnter", "dragOver", "drop"):
            cdp.send("Input.dispatchDragEvent", {"type": kind, "x": x, "y": y, "data": data})
        result_done(page)
        print(f"[{theme}] two files dropped on one slot: {headline(page)}")

    # Batch (scoring predictions against references)
    page.goto(base + "/#batch")
    page.locator("#score-root .chip").click()
    page.wait_for_selector("#score-root table.data", timeout=300000)
    print(f"[{theme}] score:", page.locator("#score-root .summary-line .big").inner_text())
    full(page, out / f"10-score-{theme}.png")

    page.goto(base + "/#about")
    page.wait_for_timeout(300)
    full(page, out / f"11-about-{theme}.png")
    page.locator("#runtime").click()
    page.wait_for_timeout(100)
    page.screenshot(path=out / f"11-runtime-popover-{theme}.png")

    if theme == "light":
        service_worker(ctx, page, base, engine)
    ctx.close()


def service_worker(ctx, page, base, engine):
    """A repeat visit must not download the runtime again, and the site must open offline."""
    try:
        page.wait_for_function("() => window.oxtalign.kept() === true", timeout=60000)
    except Exception:  # noqa: BLE001
        problems.append("service worker: the runtime was not stored after the first visit")
        return
    again = ctx.new_page()
    watch(again, base)
    if engine == "chromium":                           # HTTP cache off: only Cache Storage can answer
        ctx.new_cdp_session(again).send("Network.setCacheDisabled", {"cacheDisabled": True})
    Quiet.transferred = 0
    t = time.perf_counter()
    again.goto(base + "/")
    ready(again)
    took = time.perf_counter() - t
    sent = Quiet.transferred
    print(f"[sw] repeat visit{' with the HTTP cache disabled' if engine == 'chromium' else ''}: ready in {took:.2f} s, "
          f"{sent / 1e6:.2f} MB sent by the server")
    if sent > 2e6:
        problems.append(f"service worker: a repeat visit still downloaded {sent / 1e6:.1f} MB")
    ctx.set_offline(True)
    try:
        again.reload()
        ready(again)
        again.locator("#examples .chip").first.click()
        result_done(again)
        print(f"[sw] offline reload works: {headline(again)}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"service worker: offline reload failed: {str(e).splitlines()[0]}")
    finally:
        ctx.set_offline(False)
    again.close()


def phone(browser, base, out, engine):
    kw = {"viewport": {"width": 390, "height": 844}, "device_scale_factor": 3}
    if engine != "firefox":                            # Firefox has no mobile emulation; the narrow viewport still applies
        kw.update(is_mobile=True, has_touch=True)
    ctx = browser.new_context(**kw)
    page = ctx.new_page()
    watch(page, base)
    page.goto(base + "/")
    page.screenshot(path=out / "12-phone-loading.png")
    ready(page)
    page.locator("#examples .chip").nth(1).click()
    result_done(page)
    full(page, out / "13-phone-compare.png")
    page.goto(base + "/#about")
    page.wait_for_timeout(200)
    full(page, out / "15-phone-about.png")
    for tab in ("compare", "batch", "about"):
        page.goto(base + f"/#{tab}")
        page.wait_for_timeout(150)
        overflow = page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")
        if overflow > 1:
            problems.append(f"phone layout scrolls horizontally by {overflow}px on {tab}")
    ctx.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="shots")
    ap.add_argument("--browser", default="chromium", choices=("chromium", "firefox", "webkit"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with serve(WEB) as base, sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        browser = getattr(p, args.browser).launch()
        print(f"browser: {args.browser} {browser.version}")
        for theme in ("light", "dark"):
            desktop(browser, base, out, theme, args.browser, Path(tmp) / theme)
        phone(browser, base, out, args.browser)
        browser.close()

    if problems:
        print("\nPROBLEMS:")
        for x in dict.fromkeys(problems):
            print("  ", x)
        sys.exit(1)
    for text, count in tolerated.items():
        print(f"\ntolerated browser warning, {count}x: {text}")
    print("\nno console errors, no off-origin requests")


if __name__ == "__main__":
    main()
