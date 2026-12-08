"""Local-only v2 variant of Harbor's SpreadsheetBench adapter pattern.

Source: harbor-framework/adapters@7b4df9deb2381ae32f26e6cebec06aaa2975dc56.
No dataset downloads, model calls, or runtime Harbor dependency.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path


ASSETS = Path(__file__).resolve().parents[3] / "resources" / "spreadsheetbench_v2"
TEMPLATE = ASSETS / "task-template"
RESOURCES = ASSETS / "resources"
CATEGORIES = ("Debugging", "Financial_Model", "Template")
UPSTREAM = "7b4df9deb2381ae32f26e6cebec06aaa2975dc56"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def source_file(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing file or path outside category: {relative}")
    return path


def write_shared_environment(root: Path):
    shared = root / "_shared_environment"
    shutil.copytree(TEMPLATE / "environment", shared)
    dockerfile = (RESOURCES / "spreadsheet.Dockerfile").read_text()
    dockerfile += (shared / "Dockerfile").read_text() + "\nWORKDIR /workspace\n"
    (shared / "Dockerfile").write_text(dockerfile)


class SpreadsheetBenchV2Adapter:
    def __init__(self, output_dir: Path, dataset_root: Path, limit: int | None = None,
                 overwrite: bool = False, task_ids: list[str] | None = None,
                 docker_image: str | None = None):
        self.output_dir = output_dir.resolve()
        self.dataset_root = dataset_root.resolve()
        self.limit, self.overwrite, self.task_ids = limit, overwrite, task_ids
        if docker_image is not None and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/:@-]*", docker_image):
            raise ValueError("Invalid --docker-image reference")
        self.docker_image = docker_image or self.default_image()

    @staticmethod
    def default_image() -> str:
        # Task inputs do not affect this tag. Environment changes get a new tag.
        content = hashlib.sha256((RESOURCES / "spreadsheet.Dockerfile").read_bytes())
        for path in sorted((TEMPLATE / "environment").rglob("*")):
            if path.is_file():
                content.update(path.relative_to(TEMPLATE).as_posix().encode())
                content.update(path.read_bytes())
        return "spreadsheetbench-v2-harbor:env-" + content.hexdigest()[:16]

    def run(self) -> dict:
        data = self.dataset_root
        if data.is_relative_to(self.output_dir) or self.output_dir.is_relative_to(data):
            raise ValueError("Output and source dataset must not overlap")
        package = Path(__file__).resolve().parent
        if any(base.is_relative_to(self.output_dir) or self.output_dir.is_relative_to(base)
               for base in (package, ASSETS)):
            raise ValueError("Output must not overwrite the adapter package")
        if self.limit is not None and self.limit < 1:
            raise ValueError("--limit must be positive")
        tasks, excluded, sources, names = [], [], {}, set()
        for category in (*CATEGORIES, "Visualization"):
            dataset_json = data / category / "dataset.json"
            if category == "Visualization" and not dataset_json.is_file():
                continue
            sources[str(dataset_json.relative_to(data))] = digest(dataset_json)
            for record in json.loads(dataset_json.read_text(encoding="utf-8")):
                key = f"{category}/{record['id']}"
                if category == "Visualization":
                    excluded.append({"id": key, "reason": "Original scorer requires Windows Excel/WPS COM and a VLM API; excluded from offline Linux tasks."})
                    continue
                if not record.get("answer_position") or not record.get("instruction"):
                    raise ValueError(f"Missing instruction/answer_position: {key}")
                inputs = source_file(data / category, record["spreadsheet_path"])
                golden = source_file(data / category, record["golden_response_path"])
                name = slug(key)
                if not name or name in names:
                    raise ValueError(f"Duplicate task name: {key}")
                names.add(name)
                tasks.append((category, record, name, inputs, golden))
        if self.task_ids:
            known = {f"{c}/{r['id']}" for c, r, *_ in tasks}
            if unknown := set(self.task_ids) - known:
                raise ValueError(f"Unknown/unsupported --task-ids: {sorted(unknown)}; use Category/id")
            tasks = [t for t in tasks if f"{t[0]}/{t[1]['id']}" in self.task_ids]
        if self.limit is not None:
            tasks = tasks[:self.limit]
        resources = {p.name: digest(p) for p in sorted(RESOURCES.iterdir()) if p.is_file()}
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            manifest = self.output_dir / "conversion_manifest.json"
            if not self.overwrite or not manifest.is_file() or json.loads(manifest.read_text()).get("adapter") != "spreadsheetbench-v2":
                raise FileExistsError(f"Refusing to replace non-empty output: {self.output_dir}")
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".spreadsheetbench-v2-", dir=self.output_dir.parent))
        try:
            write_shared_environment(staging)
            generated = [self.generate_task(staging, *task) for task in tasks]
            manifest = {"adapter": "spreadsheetbench-v2", "upstream_url": "https://github.com/harbor-framework/adapters",
                        "upstream_commit": UPSTREAM, "source_sha256": sources, "adapter_resources_sha256": resources,
                        "generated_count": len(generated), "excluded_count": len(excluded),
                        "shared_environment": {"directory": "_shared_environment", "docker_image": self.docker_image},
                        "tasks": generated, "excluded": excluded,
                        "oracle": "Copies golden output; validates packaging/scoring, not agent problem-solving.",
                        "parity": "Not measured; no model API calls."}
            (staging / "conversion_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            if self.output_dir.exists():
                shutil.rmtree(self.output_dir)
            staging.rename(self.output_dir)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return manifest

    def generate_task(self, root: Path, category: str, record: dict, name: str,
                      inputs: Path, golden: Path) -> dict:
        task = root / name
        shutil.copytree(TEMPLATE, task, ignore=lambda path, names: ["environment"] if Path(path) == TEMPLATE else [])
        (task / "environment").mkdir()
        output_file = f"{record['id']}_output.xlsx"
        replacements = {"@NAME@": name, "@CATEGORY@": category, "@ID@": str(record["id"]),
                        "@INPUT_NAME@": inputs.name, "@OUTPUT_FILE@": output_file,
                        "@INSTRUCTION@": record["instruction"], "@DOCKER_IMAGE@": self.docker_image}
        for relative in ("instruction.md", "task.toml", "solution/solve.sh"):
            path = task / relative
            # One pass: task instructions must never become template syntax.
            content = re.sub(r"@[A-Z_]+@", lambda m: replacements[m[0]], path.read_text())
            path.write_text(content, encoding="utf-8")
        # Harbor starts a fresh container using the prebuilt shared image.
        # The only host data exposed is this task's input, mounted read-only.
        compose = {"services": {"main": {"pull_policy": "never", "volumes": [{
            "type": "bind", "source": "./input.xlsx",
            "target": f"/mnt/spreadsheet_data/{inputs.name}", "read_only": True,
            "bind": {"create_host_path": False},
        }]}}}
        (task / "environment/docker-compose.yaml").write_text(json.dumps(compose, indent=2) + "\n")
        shutil.copyfile(inputs, task / "environment/input.xlsx")
        # Keep the basename: the unmodified evaluator detects Embedded/Color here.
        reference = task / "tests/reference"
        reference.mkdir()
        shutil.copyfile(inputs, reference / inputs.name)
        shutil.copyfile(golden, reference / "golden.xlsx")
        shutil.copyfile(golden, task / "solution/golden.xlsx")
        for script in ("evaluation.py", "open_spreadsheet.py"):
            shutil.copyfile(RESOURCES / script, task / "tests" / script)
        config = {"category": category, "record": record, "input_name": inputs.name}
        (task / "tests/config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
        for relative in ("tests/test.sh", "solution/solve.sh"):
            (task / relative).chmod(0o755)
        return {"source_id": f"{category}/{record['id']}", "directory": name,
                "name": f"spreadsheetbench-v2/{name}",
                "input_sha256": digest(inputs), "golden_sha256": digest(golden),
                "comparison": "formula" if category == "Debugging" and "Embedded" in inputs.name else "value_and_color" if category == "Debugging" and "Color" in inputs.name else "value"}
