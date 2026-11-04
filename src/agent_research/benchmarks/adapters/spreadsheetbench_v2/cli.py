"""One-shot local conversion. No network or third-party Python imports."""

import argparse
import shlex
from pathlib import Path

from .adapter import SpreadsheetBenchV2Adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Local dataset directory containing category folders")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--task-ids", nargs="+", help="Category/id, e.g. Debugging/09_02")
    parser.add_argument("--docker-image", help="Shared image reference; defaults to a tag derived from the environment files")
    args = parser.parse_args()
    manifest = SpreadsheetBenchV2Adapter(**vars(args)).run()
    print(f"Generated {manifest['generated_count']} tasks; excluded {manifest['excluded_count']} Visualization tasks. Manifest: {args.output_dir / 'conversion_manifest.json'}")
    command = ["docker", "build", "-t", manifest["shared_environment"]["docker_image"], str(args.output_dir / "_shared_environment")]
    print("Build the shared image once: " + shlex.join(command))


if __name__ == "__main__":
    main()
