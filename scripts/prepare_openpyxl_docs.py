"""Download the official published openpyxl 3.1.5 documentation for offline agent use.

No package installation, container changes or model requests. HTML is archived unchanged;
text is derived from its main content, with code whitespace retained. Presentation assets
(CSS/JS/images) are not mirrored; use index.md and text/ from a shell.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile
import time
import urllib.request

VERSION = "3.1.5"
BASE = "https://openpyxl.pages.heptapod.net/openpyxl/"
SDIST = "https://files.pythonhosted.org/packages/3d/f9/88d94a75de065ea32619465d2f77b29a0469500e99012523b91cc4141cd1/openpyxl-3.1.5.tar.gz"
SDIST_SHA256 = "cf0e3cf56142039133628b5acffe8ef0c12bc902d2aadd3e0fe5878dc08d1050"


def fetch(url):
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "agent-harness-research-docs-snapshot/1.0"})
            with urllib.request.urlopen(request, timeout=40) as response:
                data = response.read()
            if not data:
                raise ValueError(f"Empty response: {url}")
            return data
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


class MainText(HTMLParser):
    """Extract Sphinx main content while excluding global navigation and scripts."""
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    BLOCK = {"p", "div", "section", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "li", "dt", "dd", "tr", "table", "ul", "ol"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []; self.main_depth = None; self.parts = []; self.hidden = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag not in self.VOID:
            self.stack.append(tag)
        if self.main_depth is None and (tag == "main" or attrs.get("role") == "main"):
            self.main_depth = len(self.stack)
        if self.main_depth is not None:
            if tag in {"script", "style"}: self.hidden += 1
            if tag in self.BLOCK or tag in {"br", "hr"}: self.parts.append("\n")
            if tag in {"td", "th"}: self.parts.append("\t")

    def handle_endtag(self, tag):
        if self.main_depth is not None:
            if tag in {"script", "style"}: self.hidden = max(0, self.hidden - 1)
            if tag in self.BLOCK: self.parts.append("\n")
        if tag in self.stack:
            depth = len(self.stack) - self.stack[::-1].index(tag)
            if self.main_depth is not None and depth <= self.main_depth:
                self.main_depth = None
            del self.stack[depth - 1:]

    def handle_data(self, data):
        if self.main_depth is not None and not self.hidden:
            self.parts.append(data)

    def text(self):
        return re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", "".join(self.parts)).strip() + "\n"


def download(output, workers):
    output = output.expanduser().resolve()
    if output.exists(): raise ValueError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".openpyxl-docs-", dir=output.parent))
    try:
        search = fetch(BASE + "searchindex.js")
        index = json.loads(search.decode().removeprefix("Search.setIndex(").removesuffix(")"))
        names = sorted(set(index["docnames"]))
        if "index" not in names or "tutorial" not in names or "api/openpyxl" not in names:
            raise ValueError("Official search index is missing expected manual/API pages")
        if any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts for n in names):
            raise ValueError("Invalid documentation path")
        (staging / "searchindex.js").write_bytes(search)
        def page(name):
            data = fetch(BASE + name + ".html")
            html = data.decode("utf-8")
            if "openpyxl 3.1.5 documentation" not in html:
                raise ValueError(f"Unexpected documentation version or response for {name}")
            parser = MainText(); parser.feed(html); text = parser.text()
            if len(text.strip()) < 20:
                raise ValueError(f"No main content extracted: {name}")
            for directory, suffix, content in (("html", ".html", data), ("text", ".txt", text.encode())):
                dest = staging / directory / (name + suffix)
                dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(content)
            return {"page": name, "url": BASE + name + ".html", "sha256": hashlib.sha256(data).hexdigest()}
        pages = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for count, item in enumerate(pool.map(page, names), 1):
                pages.append(item)
                if count % 25 == 0 or count == len(names): print(f"Downloaded {count}/{len(names)} pages", flush=True)
        archive = fetch(SDIST)
        if hashlib.sha256(archive).hexdigest() != SDIST_SHA256: raise ValueError("Official sdist checksum mismatch")
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            licenses = [m for m in tar.getmembers() if m.isfile() and PurePosixPath(m.name).name.lower() in {"licence.rst", "license", "license.rst", "licence"}]
            if len(licenses) != 1: raise ValueError("Expected one upstream license")
            (staging / "LICENSE.openpyxl").write_bytes(tar.extractfile(licenses[0]).read())
        intro = ("# openpyxl 3.1.5 offline development documentation\n\n"
                 "Snapshot of the official published documentation, covering every page in its search index.\n"
                 "Read text/*.txt with cat/sed and search with grep; original HTML bytes are archived in html/.\n"
                 "Browser presentation assets are not included. Text conversion removes site navigation and preserves code whitespace.\n"
                 "Generated index and text files are local derivatives; see provenance.json and LICENSE.openpyxl.\n\n"
                 "## Starting points\n\n"
                 "- text/tutorial.txt\n- text/usage.txt\n- text/styles.txt\n- text/api/openpyxl.txt\n\n"
                 "## All documentation pages\n\n")
        (staging / "index.md").write_text(intro + "".join(f"- text/{name}.txt\n" for name in names))
        metadata = {"package_version": VERSION, "documentation_declared_version": VERSION,
                    "downloaded_at_utc": datetime.now(timezone.utc).isoformat(), "official_base_url": BASE,
                    "page_count": len(pages), "pages": pages, "searchindex_sha256": hashlib.sha256(search).hexdigest(),
                    "license_source": SDIST, "sdist_sha256": SDIST_SHA256,
                    "scope": "all pages in official searchindex; no browser assets or linked module source pages",
                    "transformation": "unchanged HTML plus main-content plain text; generated index.md"}
        metadata["files_sha256"] = {p.relative_to(staging).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted(staging.rglob("*")) if p.is_file()}
        (staging / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staging.rename(output)
        print(json.dumps({"output": str(output), "pages": len(pages), "files": len(metadata["files_sha256"]) + 1}))
    except BaseException:
        shutil.rmtree(staging)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args(); download(args.output_dir, args.workers)


if __name__ == "__main__": main()
