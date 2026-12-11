"""Build the generated dataset's common image once; no Harbor dependency."""

import argparse
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.tasks_dir.resolve()
    manifest = json.loads((root / "conversion_manifest.json").read_text())
    shared = manifest["shared_environment"]
    context = (root / shared["directory"]).resolve()
    if (manifest["adapter"] not in {"spreadsheetbench-v2", "spreadsheetbench-v1", "instructexcel-workbook-atomic", "instructexcel-derived-formulas"} or not context.is_relative_to(root)
            or context == root or not (context / "Dockerfile").is_file()):
        raise ValueError("Not a generated workbook task environment")
    subprocess.run(["docker", "build", "-t", shared["docker_image"], str(context)], check=True)


if __name__ == "__main__":
    main()
