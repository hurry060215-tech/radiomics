"""Exercise the rendered search UI and validate README links against the same build."""

import argparse
import functools
import json
import re
import subprocess
import tempfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlencode, urlsplit

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
PAGES = (
    json.loads((ROOT / "website/project-links.json").read_text(encoding="utf-8"))["documentation"]
    + "latest/"
)


def check_readme_links(html):
    checked = set()
    for name in ("README.md", "README.zh-CN.md"):
        source = (ROOT / name).read_text(encoding="utf-8")
        for url in re.findall(r"\]\((https?://[^)\s]+)\)", source):
            if not url.startswith(PAGES) or url in checked:
                continue
            target = urlsplit(url[len(PAGES) :])
            path = html / (unquote(target.path) or "index.html")
            if not path.is_file():
                raise ValueError(f"{name} links to missing page {url}")
            if target.fragment:
                page = BeautifulSoup(path.read_bytes(), "html.parser")
                if not page.find(id=unquote(target.fragment)):
                    raise ValueError(f"{name} links to missing anchor {url}")
            checked.add(url)
    print(f"Validated {len(checked)} distinct README links against the built site.")


def check_atlas(html):
    name = "research-atlas.zh-CN.html"
    source = ROOT / "examples" / "real"
    if (html / name).read_bytes() != (source / name).read_bytes():
        raise ValueError("The published atlas differs from the repository page")
    page = BeautifulSoup((source / name).read_bytes(), "html.parser")
    figures = {tag["src"] for tag in page.select("img[src]")}
    figures.update(tag["href"] for tag in page.select('a[href^="atlas-figures/"]'))
    for figure in figures:
        if (html / figure).read_bytes() != (source / figure).read_bytes():
            raise ValueError(f"The published atlas figure differs from its source: {figure}")
    print(f"Validated the research atlas and its {len(figures)} distinct figures.")


def check_recipes(html):
    """Check the 16 linked pages and downloads as delivered to readers."""
    root = html / "recipes"
    page = BeautifulSoup((root / "index.html").read_bytes(), "html.parser")
    files = page.select("a[href$='.ipynb']")
    downloads = {(root / unquote(a["href"])).resolve() for a in files}
    sources = {p.name for p in (ROOT / "website" / "recipes").glob("*.ipynb")}
    if len(sources) != 16 or {p.name for p in downloads} != sources or len(downloads) != 16:
        raise ValueError("Incomplete set of notebook downloads.")
    for file in sorted(downloads):
        if not file.is_relative_to(html.resolve()) or not file.is_file():
            raise ValueError(f"Missing notebook download {file.name}")
        notebook = BeautifulSoup((root / (file.stem + ".html")).read_bytes(), "html.parser")
        if not notebook.select("article img") or "rad.recipes.predict" not in notebook.get_text():
            raise ValueError(f"Missing replay or figure for {file.name}")
    print("Checked 16 study pages and their notebook downloads.")


def check_search(html, chrome):
    queries = {
        "患者": "reference/user-guide/training.html",
        "影像组学": "tutorials/radiomics.html",
        "NIfTI": "tutorials/01_extract.html",
    }
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(html))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for query, expected in queries.items():
                base = f"http://127.0.0.1:{server.server_port}/search.html"
                url = base + "?" + urlencode({"q": query})
                with tempfile.TemporaryDirectory() as profile:
                    result = subprocess.run(
                        [
                            chrome,
                            "--headless",
                            "--disable-gpu",
                            "--no-first-run",
                            f"--user-data-dir={profile}",
                            "--virtual-time-budget=20000",
                            "--dump-dom",
                            url,
                        ],
                        check=True,
                        capture_output=True,
                        timeout=90,
                    )
                page = BeautifulSoup(result.stdout, "html.parser")
                matches = {
                    urlsplit(a["href"]).path
                    for a in page.select("#search-results ul.search li > a[href]")
                }
                if expected not in matches:
                    raise ValueError(f"Search {query!r} missed {expected} ({len(matches)} results)")
                print(f"Search {query!r} found {expected} among {len(matches)} documents.")
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path, help="Maintained HTML output directory")
    parser.add_argument("--chrome", default="google-chrome", help="Chrome executable")
    args = parser.parse_args()
    check_readme_links(args.html)
    check_atlas(args.html)
    check_recipes(args.html)
    check_search(args.html, args.chrome)
