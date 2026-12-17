#!/usr/bin/env python3
"""Open the exported affordability notebook in a real browser and check that it runs.

The notebook's tests run it in ordinary Python. The page readers get runs in
Pyodide, which reads files and installs packages differently, so this script
loads the exported WebAssembly page in headless Chromium and waits for the
first answer to appear. It fails if a cell shows an error, or if no answer
appears in time. It needs network access to the Pyodide and PyPI hosts.

Run `just notebook-check`. Chromium comes from `uv run playwright install chromium`.
"""

import functools
import gzip
import http.server
import re
import sys
import threading
from pathlib import Path

from playwright.sync_api import Error, TimeoutError, sync_playwright

PAGE = Path(__file__).resolve().parent.parent / "docs" / "notebooks" / "affordability"
"""Folder holding the exported notebook (see `just _write_notebook`)."""

ANSWER = r"\d+(\.\d+)?% of households earn that much"
"""Pattern of the first answer the notebook shows, as a regular expression.

It needs a computed percentage, so the code that produces the sentence does not match.
"""

ERRORS = ("Something went wrong", "Traceback", "WasmInitializationError")
"""Text a failed cell or a failed start-up leaves on the page."""

TIMEOUT_MS = 420_000
"""How long to wait for the first answer: Pyodide and every package download first."""


class GzipHandler(http.server.SimpleHTTPRequestHandler):
    """Serve files the way GitHub Pages does: gzipped, with `Content-Encoding: gzip`.

    A plain local server sends bare files, so a notebook that mishandles the
    `Content-Encoding` header on its data files would pass here and fail for readers.
    """

    def do_GET(self) -> None:  # noqa: N802
        """Send the requested file gzipped when the browser accepts it."""
        path = Path(self.translate_path(self.path))
        if "gzip" not in self.headers.get("Accept-Encoding", "") or not path.is_file():
            super().do_GET()
            return
        body = gzip.compress(path.read_bytes())
        self.send_response(200)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve() -> http.server.ThreadingHTTPServer:
    """Serve the exported notebook on a free local port, in a background thread."""
    handler = functools.partial(GzipHandler, directory=str(PAGE))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> int:
    """Load the page and return 0 when the answer appears, 1 otherwise."""
    server = serve()
    url = f"http://127.0.0.1:{server.server_address[1]}/index.html"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        failed = []
        page.on("requestfailed", lambda request: failed.append(request.url))
        page.goto(url)
        try:
            page.wait_for_function(
                "([ok, bad]) => { const t = document.body.innerText;"
                " return new RegExp(ok).test(t) || bad.some(b => t.includes(b)); }",
                arg=[ANSWER, list(ERRORS)],
                timeout=TIMEOUT_MS,
            )
        except TimeoutError:
            print("No answer appeared before the timeout.")
        text = page.inner_text("body")
        browser.close()
    server.shutdown()
    if re.search(ANSWER, text) and not any(error in text for error in ERRORS):
        print("The notebook ran in the browser.")
        return 0
    print(text[:2000])
    print("Failed requests:", *failed[:10], sep="\n  ")
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Error as error:
        sys.exit(f"Browser error: {error}")
