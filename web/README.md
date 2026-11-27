# OXtalign in the browser

A static site that runs the `oxtalign` package itself, client-side, under [Pyodide](https://pyodide.org)
(CPython compiled to WebAssembly). No server: structures are parsed and compared in Web Workers of
the visitor's tab and never leave the machine.

```bash
python web/serve.py        # builds what is missing, then serves http://127.0.0.1:8000 (this machine only)
```

That one command is all a local test needs. The first run downloads the pinned runtime (32 MB) and
builds the oxtalign wheel from the checkout; it needs Python 3.10+ and one of `uv`, `build` or `pip`,
nothing else. `python web/build.py` does the build step alone. It writes `web/vendor/` and
`web/examples/predicted/`, both git-ignored; everything else is plain source with no build step.

## Layout

| Path | What |
|---|---|
| `index.html`, `css/app.css` | the page; light and dark themes, no framework |
| `js/app.js` | tabs, theme, runtime status, service-worker registration |
| `js/pool.js` | worker pool: task queue, structure hand-off between workers, chunked cancellable maps |
| `js/compare.js`, `js/score.js` | the Compare and Batch tabs (Batch scores predictions against references) |
| `js/pairview.js`, `js/viewer.js` | one pair's result and the canvas overlay viewer (adapted from `viewer_template.html`) |
| `worker.js`, `py/bridge.py` | a Pyodide interpreter and its JSON bridge over oxtalign's public API |
| `sw.js` | service worker: keeps the runtime in Cache Storage, keyed by the build |
| `build.py` | pins and verifies the runtime (SHA-256), builds the wheel, writes a trimmed `pyodide-lock.json` and `vendor/manifest.json`; `--dist DIR` copies the deployable site |
| `serve.py` | build, then serve on localhost |
| `wheels/` | the gemmi WebAssembly wheel (gemmi ships none); `tools/build_gemmi.sh` reproduces it |
| `fonts/` | Inter, Newsreader, JetBrains Mono (latin subsets, SIL OFL 1.1, from Fontsource) |
| `examples/` | `cod/`: five experimental crystals from the Crystallography Open Database (public domain; see its README) for the Compare examples; `build.py` adds 16 predicted clusters from `tests/data/predicted` for the Batch example |
| `dev/` | headless tools: `shots.py` (every flow, with screenshots), `bench.py` (browser against native) |

## How it fits together

* `worker.js` loads Pyodide from `vendor/pyodide/`, then `loadPackage("oxtalign")`. The trimmed lock
  file names numpy, scipy, gemmi and oxtalign with their digests, so Pyodide verifies each wheel.
* `py/bridge.py` uses the package's comparison, loading, overlay, and scoring APIs. The Compare
  headline, viewer and exports share one alignment. Coverage reruns the fit at each tolerance
  when requested.
* Options. The page exposes shell size, tolerance, mirror image, hydrogens, partial compounds,
  and "Thorough search" (`search="exhaustive"`). `topology`, `bonds`, `reassemble` and `symmetric`
  stay at the library defaults; A's shell is always the reference.
* Scoring: files are parsed once across the pool, each `Structure` is pickled and handed to the
  other workers, and predictions go out in chunks, so progress is smooth and Cancel takes effect
  within a chunk. `oxtalign.batch`'s own process pool is not used (no `multiprocessing` in the
  browser); the scoring rule and CSV shape follow `oxtalign score`. All-pairs matrices and
  de-duplication are left to the command line (`oxtalign matrix`, `oxtalign dedup`).
* Repeat visits: `build.py` gives every build an id (a hash over the digests of all runtime files,
  the wheel included) in `vendor/manifest.json`. `sw.js` caches the runtime under that id,
  cache-first, and asks the network for the manifest first on every visit; a new release has a new
  id, so the old runtime is dropped and the new one fetched. The page's own files are network-first
  and come from the cache only when offline. `?nosw` in the URL skips the service worker.
* The page's content-security policy allows only same-origin requests. `dev/shots.py` fails if any
  request leaves the origin.

## Checking a change

```bash
python web/build.py
uv run --with playwright python web/dev/shots.py /tmp/shots                    # Chromium
uv run --with playwright python web/dev/shots.py /tmp/shots-ff --browser firefox
uv run --with playwright python web/dev/bench.py DIR_OF_CIFS --native          # numbers against native
```

`playwright install chromium firefox` once beforehand. `shots.py` drives every flow in light, dark
and phone layouts and exits non-zero on a console error, an off-origin request or a failed flow.
Structures given to `bench.py` are read from disk and handed to the page; nothing is copied into
`web/`.

## Measured

Headless Chromium 159 against native CPython 3.14 on the same x86-64 Linux server (a shared
machine; expect a few percent of noise), oxtalign 0.2.0, Pyodide 314.0.8, `n = 15`. Reproduce with
`dev/bench.py --native`.

| | Browser | Native |
|---|---|---|
| Runtime size | 32.0 MB in 9 files (24.9 MB if the host gzips `.wasm`/`.mjs`) | |
| Cold start to ready, local server | 6.2 s (runtime 1.6, packages 2.5, imports 2.1) | |
| Repeat visit (service worker, HTTP cache off) | 5.6–6.3 s, 0.01 MB from the server | |
| Load one file, median per set | 3.0–15.7 ms | 1.3–11.3 ms |
| Compare, crystals, median of each of 4 sets | 3.6–15.1 ms | 1.5–6.2 ms |
| Compare, predicted 30-molecule clusters, median | 28.9 ms | 15.4 ms |
| The same with "Thorough search" (ROY / clusters) | 18.6 / 69.1 ms | 7.4 / 35.4 ms |
| All pairs, 120 crystals, 1 / 2 / 4 / 8 workers | 242 / 478 / 942 / 1809 pairs/s | 493 (1 process), 3060 (8) |
| All pairs, 30 clusters, 1 / 2 / 4 / 8 workers | 35 / 70 / 135 / 248 pairs/s | 68 (1 process), 345 (8) |
| Memory of the tab | 0.45 GB with one worker, 2.4 GB with eight (about 0.3 GB each) | |

Ratio of mean comparison times, browser to native: 1.9 to 2.8 across the five sets. Firefox 159
starts in about the same time (6.1 s) and passes every flow.

Agreement with native: identical match counts and RMSD to six decimals on 271 of 271 pairs with
the standard search (five sets: ROY, ritonavir and galunisertib determinations, a ferrocene
family, predicted clusters), and on 169 of 169 with the thorough search.
The ROY pair that differed under 0.1.0 by a tie-break (QAXMEH90_O22 against Y04) now gives 4/15,
0.655729 Å in both.

| 800 | 319,600 | 3 min 3 s | 225 MB | 149 ms |
| 1,200 | 719,400 | 6 min 41 s | 573 MB | 183 ms |
| 2,000 | 1,999,000 | 18 min 17 s | 1,083 MB | 416 ms |

2,000 is the largest run made, not a wall: it finished, the matrix stayed responsive (a redraw
takes about 0.1 s), and the renderer process was at 4.6 GB four fifths of the way through. Memory
is what grows: the page keeps a row per pair for the CSV, about 0.5 kB each. Around a thousand
structures is comfortable; several thousand would need the rows stored more compactly.

Not measured: any laptop or phone, Safari, and download time over a real network.

## Testing privately

Nothing in this directory is deployed anywhere until someone runs the Pages workflow with
"deploy" ticked or publishes a release. Three ways to try the app before that, most private first:

1. **On your own machine.** `python web/serve.py` and open <http://127.0.0.1:8000>. The server
   listens on the loopback interface, so no other machine can reach it; the page loads nothing from
   the internet. If the checkout is on a remote machine, forward the port instead of opening it:
   `ssh -L 8000:127.0.0.1:8000 that-machine`, then open the same address locally. To let a
   colleague on the same network try it, `python web/serve.py --host 0.0.0.0` exposes the page (not
   your structures: those stay in each visitor's browser) to everyone who can reach the machine,
   over plain HTTP; on any address other than `localhost` browsers then switch the service worker
   off, so the runtime is re-validated on every visit, and nothing else changes.
2. **The built site as a workflow artifact.** Run the workflow by hand (Actions > "Web app (GitHub
   Pages)" > Run workflow) with "deploy" left off. It builds the site from the chosen branch or
   tag, runs the browser check, and stores the result as the `github-pages` artifact, which only
   people with access to the repository can download. Unpack it and serve it:
   `python -m http.server -d the-unpacked-folder 8000 --bind 127.0.0.1`. This is exactly the set of
   files a deploy would publish, and nothing is published.
3. **GitHub Pages of a private repository.** Only private if the organisation is on GitHub
   Enterprise Cloud and the site's visibility is set to "Private" (Settings > Pages); then only
   people with read access to the repository can open it. On Free, Pro and Team plans a Pages
   site is **public to the whole internet even when the repository is private** (and a private
   repository on the Free plan cannot enable Pages at all), so there a deploy is a public launch:
   the page, the bundled example clusters and the oxtalign wheel become downloadable by anyone.
   That is the hosting policy as we understand it at the time of writing; confirm the plan and the
   visibility setting in Settings > Pages before the first deploy.

In every case the structures a tester drops stay in that tester's browser; what differs is who can
load the app itself.

## Deploying to GitHub Pages

`.github/workflows/pages.yml` builds the wheel from the checked-out source, runs
`web/build.py --dist _site` and the browser check, and publishes `_site`. It is not triggered by
pushes. It runs when a release is published (builds that tag and deploys) and when started by hand
(deploys only if "deploy" is ticked). One-time setup: Settings > Pages > Source: "GitHub Actions".

All paths in the site are relative, so it works under `https://<org>.github.io/oxtalign/`. The
gemmi wheel is committed (1.4 MB); a stricter setup builds it in CI with `tools/build_gemmi.sh`
behind an `actions/cache` keyed on the gemmi and Pyodide versions.

## Updating pins

* **oxtalign**: nothing to do; the wheel is rebuilt from the checkout on every `build.py`.
* **Pyodide**: change `PYODIDE_VERSION` in `build.py`, run `python web/build.py --print-digests`,
  paste the digests into `RUNTIME`, and rebuild the gemmi wheel for the new ABI
  (`web/tools/build_gemmi.sh`, same version numbers at its top).
