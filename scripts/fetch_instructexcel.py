"""Explicitly populate the candidate-only URL cache before offline conversion."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

from agent_research.benchmarks.adapters.workbook_tasks import common
from agent_research.benchmarks.adapters.workbook_tasks.instructexcel import cache_name, candidate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--workbook-cache", type=Path, required=True)
    p.add_argument("--include-formulas", action="store_true")
    args = p.parse_args()
    cache = args.workbook_cache
    cache.mkdir(parents=True, exist_ok=True)
    urls = set()
    for row in json.loads((args.dataset_root / "instruct_excel_benchmark.json").read_text()):
        try:
            candidate(row)
        except ValueError:
            if not args.include_formulas:
                continue
            from agent_research.benchmarks.adapters.workbook_tasks.formula_tasks import formula_candidate
            try:
                formula_candidate(row)
            except ValueError:
                continue
        url = row["metadata"]["filename"]
        if urlsplit(url).scheme in ("https", "http"):
            urls.add(url)

    def fetch(url):
        path = cache / cache_name(url)
        result = {"url": url, "filename": path.name}
        try:
            if not path.exists():
                with NamedTemporaryFile(dir=cache) as tmp:
                    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=12) as src:
                        while block := src.read(65536):
                            tmp.write(block)
                            if tmp.tell() > 64 * 1024**2:
                                raise ValueError("Workbook exceeds 64 MiB acquisition limit")
                    tmp.flush()
                    with ZipFile(tmp.name) as workbook:
                        if "xl/workbook.xml" not in workbook.namelist():
                            raise ValueError("Missing workbook part")
                    import os
                    os.link(tmp.name, path)
            result["sha256"] = common.digest(path)
        except Exception as exc:
            result["error"] = str(exc)
        return result

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(fetch, sorted(urls)))
    common.dump(cache / "acquisition.json", rows)
    print(f"Available {sum('sha256' in r for r in rows)}/{len(rows)} candidate URLs")


if __name__ == "__main__":
    main()
