"""Project-owned setup actions, executed by the shared Harbor agent before inference."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import time


def validate_setup(value, base: Path) -> dict:
    if not isinstance(value, dict) or set(value) - {"documentation"}:
        raise ValueError("setup accepts only a documentation mapping")
    result = deepcopy(value)
    if "documentation" not in result:
        return result
    doc = result["documentation"]
    allowed = {"enabled", "source", "target", "entrypoint"}
    if not isinstance(doc, dict) or set(doc) - allowed:
        raise ValueError("setup.documentation accepts enabled/source/target/entrypoint")
    if type(doc.get("enabled", False)) is not bool:
        raise ValueError("setup.documentation.enabled must be a boolean")
    doc.setdefault("enabled", False)
    doc.setdefault("target", "/opt/agent-docs/openpyxl")
    doc.setdefault("entrypoint", "index.md")
    for key in ("target", "entrypoint"):
        if not isinstance(doc[key], str) or not doc[key].strip() or any(c in doc[key] for c in "\n\r\x00"):
            raise ValueError(f"setup.documentation.{key} must be a nonempty single-line path")
    target, entry = PurePosixPath(doc["target"]), PurePosixPath(doc["entrypoint"])
    if not target.is_absolute() or target == PurePosixPath("/") or ".." in target.parts:
        raise ValueError("setup.documentation.target must be an absolute non-root path without '..'")
    if entry.is_absolute() or ".." in entry.parts or str(entry) == ".":
        raise ValueError("setup.documentation.entrypoint must be a relative file path without '..'")
    doc["target"], doc["entrypoint"] = str(target), str(entry)
    if "source" in doc:
        if not isinstance(doc["source"], str) or not doc["source"].strip():
            raise ValueError("setup.documentation.source must be a directory path")
        source = Path(doc["source"]).expanduser()
        doc["source"] = str((base / source).resolve() if not source.is_absolute() else source.resolve())
    if doc["enabled"]:
        if "source" not in doc:
            raise ValueError("enabled setup.documentation requires source")
        documentation_files(doc)
    return result


def documentation_files(doc) -> list[Path]:
    source = Path(doc["source"])
    if not source.is_dir():
        raise ValueError(f"Documentation source is not a directory: {source}")
    paths = sorted(source.rglob("*"))
    if any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in paths):
        raise ValueError("Documentation source must contain only regular files and directories (no symlinks)")
    if not (source / doc["entrypoint"]).is_file():
        raise ValueError(f"Documentation entrypoint not found: {source / doc['entrypoint']}")
    return [p for p in paths if p.is_file()]


async def inject_documentation(environment, setup, logs_dir: Path) -> tuple[str, dict]:
    doc = setup.get("documentation", {})
    if not doc.get("enabled", False):
        return "", {}
    started = time.monotonic()
    source, target = Path(doc["source"]), doc["target"]
    files = documentation_files(doc)
    hashes = {p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    quoted = shlex.quote(target)
    # Never merge with pre-existing image content or silently overwrite a directory.
    result = await environment.exec(f"test ! -e {quoted} && mkdir -p -- {quoted}", timeout_sec=30)
    if result.return_code != 0:
        raise RuntimeError(f"Cannot create documentation target (must not already exist): {target}")
    await environment.upload_dir(source_dir=source, target_dir=target)
    entrypoint = str(PurePosixPath(target) / doc["entrypoint"])
    result = await environment.exec(f"test -r {shlex.quote(entrypoint)}", timeout_sec=10)
    if result.return_code != 0:
        raise RuntimeError(f"Injected documentation entrypoint is not readable: {entrypoint}")
    metadata = {"enabled": True, "source": str(source), "target": target, "entrypoint": entrypoint,
                "files_sha256": hashes, "setup_seconds": time.monotonic() - started}
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "documentation_setup.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Paths are data even when a custom path contains Jinja syntax; don't reinterpret them.
    hint = ("\n\nOffline development documentation is available in " + target + ".\n"
            "Start with " + entrypoint + ". You may read and search these files using the bash tool.")
    hint = hint.replace("{", "{{ '{' }}")
    return hint, metadata
