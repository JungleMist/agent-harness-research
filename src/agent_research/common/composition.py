"""Config-time harness/extension compatibility checks; failures are config errors."""
from agent_research.agents.registry import extension_manifest, harness_manifest
from agent_research.optimizations.base import LAYERS


def check_composition(config: dict) -> dict:
    """Return the composition report or raise ValueError listing missing capabilities."""
    harness = harness_manifest(config["harness"]["name"])
    extensions = [extension_manifest(item["name"]) for item in config.get("extensions", [])]
    problems = []
    for options, module in zip(config.get("extensions", []), extensions, strict=True):
        if module.validate_options is not None:
            module.validate_options(options)
        missing = sorted(module.requires - harness.provides)
        if missing:
            problems.append(f"extension {module.name!r} requires {', '.join(missing)}")
    layers = [LAYERS.index(module.layer) for module in extensions]
    if layers != sorted(layers):
        problems.append("extensions must be listed outermost first: " + " > ".join(LAYERS))
    if problems:
        raise ValueError(f"Harness {harness.name!r} cannot run this composition: " + "; ".join(problems)
                         + f" (harness provides: {', '.join(sorted(harness.provides))})")
    return {"harness": harness.name, "harness_version": harness.version,
            "provides": sorted(harness.provides),
            "extensions": [{"name": m.name, "layer": m.layer, "requires": sorted(m.requires)} for m in extensions]}


def composition_sources(config: dict) -> tuple[str, ...]:
    harness = harness_manifest(config["harness"]["name"])
    sources = list(harness.sources)
    for item in config.get("extensions", []):
        sources += [path for path in extension_manifest(item["name"]).sources if path not in sources]
    return tuple(sources)
