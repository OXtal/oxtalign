#!/usr/bin/env python3
"""Build if needed and serve the web app on this machine only. Standard library only.

    python web/serve.py              # http://127.0.0.1:8000, reachable from this machine only
    python web/serve.py --port 9000
    python web/serve.py --host 0.0.0.0   # the whole network can reach it: only on a network you trust

The first run downloads the pinned runtime (32 MB) and builds the oxtalign wheel from this checkout
(see build.py); later runs only rebuild the wheel. Nothing is uploaded anywhere: this is a static
file server, and the page itself makes same-origin requests only.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".wasm": "application/wasm", ".whl": "application/zip"}

    def end_headers(self):
        # Always revalidate: an edited file shows up on reload, an unchanged one is a 304.
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        if not str(args[1] if len(args) > 1 else "").startswith(("2", "3")):
            super().log_message(fmt, *args)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="interface to listen on (default: this machine only)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-build", action="store_true", help="serve web/ as it is, without running build.py")
    args = ap.parse_args()

    if not args.no_build:
        sys.path.insert(0, str(WEB))
        import build
        sys.argv = [sys.argv[0]]
        build.main()

    handler = functools.partial(Handler, directory=str(WEB))
    with http.server.ThreadingHTTPServer((args.host, args.port), handler) as httpd:
        where = "this machine only" if args.host in ("127.0.0.1", "localhost", "::1") else "ANY machine that can reach this one"
        print(f"\nOXtalign web app: http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}/   ({where}; Ctrl-C to stop)", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print()


if __name__ == "__main__":
    main()
