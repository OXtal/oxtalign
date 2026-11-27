#!/usr/bin/env python3
"""Assemble the runtime the web app needs into ``web/vendor/`` (git-ignored). Standard library only.

    python web/build.py            # fetch pinned Pyodide files, build the oxtalign wheel, write the lock
    python -m http.server -d web   # then serve

What lands in ``web/vendor/pyodide/``:

* the Pyodide runtime and its numpy / scipy wheels, downloaded from the pinned jsDelivr release and
  checked against the SHA-256 digests below (the runtime) or in the upstream lock file (the wheels);
* the gemmi WebAssembly wheel from ``web/wheels/`` (gemmi publishes none; see tools/build_gemmi.sh);
* the oxtalign wheel, built from this checkout;
* a trimmed ``pyodide-lock.json`` naming exactly those packages with their digests, so the browser
  verifies every wheel it loads and the site makes no request to any third party.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

PYODIDE_VERSION = "314.0.8"
CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/"
# SHA-256 of the runtime files of that release. The wheels are pinned by the lock file, whose own
# digest is pinned here.
RUNTIME = {
    "pyodide.mjs": "1bb8cc14f9405aaa7cd4e00c12edd0a8539de9cc026618d6ee5a9663f367dc70",
    "pyodide.asm.mjs": "22514b8be6980e28a02c8b1d6387ce8dfe666fc4edf8d547cff5dce29ff4d972",
    "pyodide.asm.wasm": "e14d49ceca9b4a0e274ea918f3a898de2d3880b6e5573a6cfe1a2267ecc70329",
    "python_stdlib.zip": "2bd3394a145bfbbe5bbc9d9d6ab9136abbb986c6fef6c142b3a2962227aa5c28",
    "pyodide-lock.json": "5dc2fc119108bc148c7457dc86e7675b5c87e1cafd420b9c34c1eaef7b36c010",
}
PACKAGES = ("numpy", "scipy")          # plus whatever they depend on in the lock
# What the deployed site consists of besides vendor/ (everything else in web/ is for developers).
SHELL_DIRS = {"css", "js", "py", "fonts", "examples"}
SHELL_FILES = {"index.html", "worker.js", "sw.js"}

WEB = Path(__file__).resolve().parent
REPO = WEB.parent
OUT = WEB / "vendor" / "pyodide"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, digest: str, dest: Path) -> None:
    if dest.exists() and sha256(dest) == digest:
        return
    print(f"  fetch {name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(CDN + name, headers={"User-Agent": "oxtalign-web-build"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as fh:
        shutil.copyfileobj(r, fh)
    got = sha256(tmp)
    if digest and got != digest:
        tmp.unlink()
        raise SystemExit(f"{name}: SHA-256 mismatch\n  expected {digest}\n  got      {got}")
    tmp.replace(dest)


def build_oxtalign_wheel(dest: Path) -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        for cmd in (["uv", "build", "--wheel", "-o", tmp, str(REPO)],
                    [sys.executable, "-m", "build", "--wheel", "-o", tmp, str(REPO)],
                    [sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", tmp, str(REPO)]):
            try:
                subprocess.run(cmd, check=True, capture_output=True)
                break
            except (OSError, subprocess.CalledProcessError):
                continue
        else:
            raise SystemExit("could not build the oxtalign wheel (need uv, `build`, or pip)")
        wheel = next(Path(tmp).glob("oxtalign-*.whl"))
        for old in dest.glob("oxtalign-*.whl"):
            old.unlink()
        return Path(shutil.copy(wheel, dest / wheel.name))


def wheel_entry(path: Path, name: str, depends: list[str]) -> dict:
    version = path.name.split("-")[1]
    with zipfile.ZipFile(path) as z:
        tops = sorted({n.split("/")[0] for n in z.namelist() if "/" in n and ".dist-info" not in n})
    return {"name": name, "version": version, "file_name": path.name, "install_dir": "site",
            "sha256": sha256(path), "package_type": "package", "imports": tops or [name],
            "depends": depends, "unvendored_tests": False}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--print-digests", action="store_true",
                    help="download the runtime unverified and print its digests (when bumping the pin)")
    ap.add_argument("--dist", metavar="DIR",
                    help="also copy the deployable site (the page, its assets and the runtime; nothing "
                         "for developers) into DIR, replacing it")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    print(f"Pyodide {PYODIDE_VERSION} -> {OUT.relative_to(REPO)}")
    for name, digest in RUNTIME.items():
        dest = OUT / (name if name != "pyodide-lock.json" else "pyodide-lock.upstream.json")
        if not digest and not args.print_digests:
            raise SystemExit(f"{name}: no pinned digest; run with --print-digests and fill RUNTIME in")
        fetch(name, "" if args.print_digests else digest, dest)
        if args.print_digests:
            print(f'    "{name}": "{sha256(dest)}",')
    if args.print_digests:
        return

    upstream = json.loads((OUT / "pyodide-lock.upstream.json").read_text())
    wanted: dict[str, dict] = {}
    stack = list(PACKAGES)
    while stack:
        key = stack.pop()
        if key not in wanted:
            wanted[key] = upstream["packages"][key]
            stack.extend(wanted[key]["depends"])
    for entry in wanted.values():
        fetch(entry["file_name"], entry["sha256"], OUT / entry["file_name"])

    gemmi = sorted((WEB / "wheels").glob("gemmi-*wasm32.whl"))
    if not gemmi:
        raise SystemExit("web/wheels/ has no gemmi wasm wheel; build one with web/tools/build_gemmi.sh")
    for old in OUT.glob("gemmi-*.whl"):
        old.unlink()
    shutil.copy(gemmi[-1], OUT / gemmi[-1].name)
    wanted["gemmi"] = wheel_entry(OUT / gemmi[-1].name, "gemmi", [])

    ox = build_oxtalign_wheel(OUT)
    wanted["oxtalign"] = wheel_entry(ox, "oxtalign", ["numpy", "scipy", "gemmi"])
    print(f"  built {ox.name}")

    # Example data: the repository's own predicted clusters (tracked, redistributable).
    examples = WEB / "examples" / "predicted"
    examples.mkdir(parents=True, exist_ok=True)
    for i in range(16):
        shutil.copy(REPO / "tests" / "data" / "predicted" / f"CAPRYL_seed{i}_sample_0.cif", examples)

    lock = {"info": upstream["info"], "packages": dict(sorted(wanted.items()))}
    (OUT / "pyodide-lock.json").write_text(json.dumps(lock, indent=1))

    # What the page shows and what the report quotes: versions and download size.
    files = [OUT / n for n in RUNTIME if n != "pyodide-lock.json"] + [OUT / e["file_name"] for e in wanted.values()]
    # For the service worker (sw.js): `build` names this exact set of runtime files, so a rebuilt
    # wheel or a new pin gives a new id and visitors' cached runtime is replaced; `files` is what it
    # keeps under that id and `shell` the site's own files it keeps for offline use.
    cached = sorted([*files, OUT / "pyodide-lock.json"])
    build = hashlib.sha256("".join(f"{f.name}:{sha256(f)}\n" for f in cached).encode()).hexdigest()[:16]
    shell = sorted(str(f.relative_to(WEB)) for f in WEB.rglob("*") if f.is_file()
                   and f.relative_to(WEB).parts[0] in SHELL_DIRS | SHELL_FILES and "__pycache__" not in f.parts)
    manifest = {"pyodide": PYODIDE_VERSION, "python": upstream["info"]["python"],
                "packages": {k: v["version"] for k, v in sorted(wanted.items())},
                "bytes": sum(f.stat().st_size for f in files),
                "build": build, "files": [str(f.relative_to(WEB)) for f in cached], "shell": shell}
    (WEB / "vendor" / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"  runtime total {manifest['bytes'] / 1e6:.1f} MB uncompressed in {len(files)} files, build {build}")
    if args.dist:
        dist = Path(args.dist).resolve()
        if dist == WEB or WEB in dist.parents and dist.relative_to(WEB).parts[0] != "vendor":
            raise SystemExit("--dist must be outside web/")
        shutil.rmtree(dist, ignore_errors=True)
        for rel in [*manifest["shell"], *manifest["files"], "vendor/manifest.json"]:
            (dist / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(WEB / rel, dist / rel)
        (dist / ".nojekyll").write_text("")
        size = sum(f.stat().st_size for f in dist.rglob("*") if f.is_file())
        print(f"  site copied to {dist} ({size / 1e6:.1f} MB)")
    print("done. Serve with:  python web/serve.py")


if __name__ == "__main__":
    main()
