"""Run GEPA audit, search, held-out evaluation and the paired timing experiment."""

import argparse
import json
import os
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import yaml
from dotenv import load_dotenv

from agent_research.agents.registry import load_adapter
from agent_research.common.config import compose_config, extension_options
from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.analysis import interaction, paired
from agent_research.optimizations.gepa_context.audit import baseline_admission, run_canary_check
from agent_research.optimizations.gepa_context.manifest import (
    GepaContextConfig,
    preset_for_prompt_path,
    seed_prompt_path,
)
from agent_research.optimizations.gepa_context.runner import (
    HarborGepaEvaluator,
    ReflectorTransport,
)
from agent_research.optimizations.gepa_context.splits import split_dataset
from agent_research.optimizations.gepa_context.tools import (
    build_tool_slot_specs,
    catalog_to_openai_tools,
    filter_tool_catalog,
    normalize_tool_catalog,
)
from gepa import Candidate, EvalScore, GepaEngine, ReflectiveMutator
from gepa.engine import read, save
from gepa.types import digest, parse_tool_slot


def run(args):
    from agent_research.common.llm import resolve_model_config

    from agent_research.benchmarks.harbor_environment import (
        load_environment_config,
        save_environment_snapshot,
    )

    load_dotenv(ROOT / ".env")
    dataset, output = args.dataset.resolve(), args.output
    protocol_path = output / "run_protocol.json"
    previous = read(protocol_path) if protocol_path.is_file() else None
    if previous and (str(dataset) != previous["dataset"] or args.smoke != previous["engineering_smoke"]):
        raise ValueError("Choose the dataset and smoke mode belonging to this output")
    cfg = dict(previous["configuration"] if previous else yaml.safe_load(args.experiment_config.read_text()))
    cli_seed = getattr(args, "seed_preset", None)
    if previous:
        recorded_seed = previous.get("seed_preset") or cfg.get("seed_preset", "weak")
        if cli_seed is not None and cli_seed != recorded_seed:
            raise ValueError("Choose the seed_preset belonging to this output")
        prompt_override = None
    else:
        prompt_override = None
        if cli_seed is not None:
            cfg["seed_preset"] = cli_seed
            cfg.pop("prompt_config", None)
            prompt_override = seed_prompt_path(cli_seed)
        elif cfg.get("prompt_config"):
            prompt_override = ROOT / cfg["prompt_config"]
            inferred = preset_for_prompt_path(prompt_override)
            if cfg.get("seed_preset") and inferred != cfg["seed_preset"]:
                raise ValueError("Experiment config prompt_config conflicts with seed_preset")
            cfg.setdefault("seed_preset", inferred or "custom")
        elif cfg.get("seed_preset"):
            prompt_override = seed_prompt_path(cfg["seed_preset"])
    policy = ["reward", "mean(modification_accuracy,regression_accuracy)"]
    if previous and previous.get("score_order") != policy and any(output.glob("seed_*/**/search/*")):
        raise ValueError("Existing search used an earlier scoring protocol; use a new output directory")
    split_source = getattr(args, "split_file", None) or (ROOT / cfg["split_file"] if cfg.get("split_file") else None)
    if previous:
        split = read(output / "split_manifest.json")
    elif split_source is not None:
        split = read(Path(split_source).expanduser().resolve())
        for split_key in ("train", "val_active", "test"):
            missing_tasks = [t for t in split.get(split_key, []) if not (dataset / t / "task.toml").is_file()]
            if missing_tasks:
                raise FileNotFoundError(f"Frozen split {split_key} missing tasks in {dataset}: {missing_tasks}")
    else:
        split = split_dataset(
            dataset,
            smoke=args.smoke,
            **{k: cfg[k] for k in ("ratios", "shuffle_seed", "val_eval_limit", "h3_panel_size")},
        )
    if cfg.get("timing_b_config"):
        profiles = {k: ROOT / cfg[key] for k, key in (("A", "agent_config"), ("B", "timing_b_config"))}
    else:
        if args.phase in {"h3", "all", "search-both"}:
            raise ValueError(f"timing_b_config is required for phase {args.phase}")
        profiles = {"A": ROOT / cfg["agent_config"]}
    model = ROOT / cfg["model_config"]
    reflector_path = ROOT / (cfg["reflector"]["model_config"] or cfg["model_config"])
    snapshots = output / "config_snapshot"
    environment_path = (
        snapshots / "environment.yaml"
        if previous
        else ROOT / cfg.get("environment_config", "configs/environments/harbor_docker.yaml")
    )
    environment, environment_source = load_environment_config(environment_path)
    if previous:
        profiles = {k: snapshots / f"{k}.yaml" for k in profiles}
    resolved = {
        k: compose_config(p, None if previous else model, None if previous else prompt_override)
        for k, p in profiles.items()
    }
    mechanisms = {
        k: GepaContextConfig.model_validate(extension_options(c, "gepa_context"))
        for k, (c, _) in resolved.items()
    }
    if len(profiles) == 2:
        comparable = []
        for c, _ in resolved.values():
            c = deepcopy(c)
            for ext in c["extensions"]:
                if ext["name"] == "gepa_context":
                    ext.pop("trigger", None)
            comparable.append(c)
        if comparable[0] != comparable[1] or mechanisms["A"].trigger == mechanisms["B"].trigger:
            raise ValueError("The A and B profiles must differ only in reminder timing")
    raw_catalog = None
    tool_catalog = None
    tool_specs = []
    tool_seeds = {}
    catalog_snapshot = snapshots / "tool_catalog.json"
    if mechanisms["A"].tool_descriptions_enabled:
        tool_cfg = mechanisms["A"].tool_descriptions
        assert tool_cfg is not None
        if previous and catalog_snapshot.is_file():
            raw_catalog = read(catalog_snapshot)
        else:
            probe_adapter = load_adapter(
                profiles["A"],
                model_config=None if previous else model,
                prompt_config=None if previous else prompt_override,
            )
            raw_catalog = normalize_tool_catalog(probe_adapter.discover_tools(smoke=args.smoke))
        tool_catalog = filter_tool_catalog(raw_catalog, include=tool_cfg.include, exclude=tool_cfg.exclude)
        tool_specs, tool_seeds = build_tool_slot_specs(tool_catalog, tool_cfg)
        resolved_tool_caps = {parse_tool_slot(spec.name): spec.max_chars for spec in tool_specs}
        merged_slots = tool_seeds | dict(mechanisms["A"].slots)
        for arm in profiles:
            ext = next(item for item in resolved[arm][0]["extensions"] if item["name"] == "gepa_context")
            ext["slots"] = dict(merged_slots)
            ext["tool_descriptions"]["slot_max_chars"] = dict(resolved_tool_caps)
            mechanisms[arm] = GepaContextConfig.model_validate(ext)
    initial = Candidate("c0", mechanisms["A"].slots)
    effective_seed = (
        previous.get("seed_preset") or cfg.get("seed_preset", "weak")
        if previous
        else cfg.setdefault("seed_preset", mechanisms["A"].seed_preset or "weak")
    )
    protocol = previous or dict(
        dataset=str(dataset),
        engineering_smoke=args.smoke,
        seed_preset=effective_seed,
        configuration=cfg,
        score_order=policy,
        evaluation_seed=cfg.get("evaluation_seed"),
        environment_source=environment_source,
        sources={k: s for k, (_, s) in resolved.items()},
        split_sha256=digest(split),
        reflector_source=dict(
            path=str(reflector_path), sha256=sha256(reflector_path.read_bytes()).hexdigest()
        ),
        **(dict(tool_catalog_sha256=digest(tool_catalog)) if tool_catalog is not None else {}),
    )
    if args.dry_run:
        return dict(
            protocol=protocol,
            counts={k: len(split[k]) for k in ("train", "val_active", "val", "test", "h3_panel")},
            clusters=len({r["cluster_id"] for r in split["tasks"].values()}),
            per_search_task_limit=len(split["val_active"]) + cfg["search"]["max_eval_calls"],
            held_out_max=3 * len(split["test"]) + 2 * len(split["h3_panel"]),
        )
    seeds = getattr(args, "seeds", None) or cfg["search_seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or args.workers < 1:
        raise ValueError("Expected distinct search seeds and positive workers")
    for seed in seeds:
        root = output / f"seed_{seed}"
        if args.phase == "h3" and not (root / "paired_report.json").is_file():
            raise ValueError("Run evaluate before standalone h3 to reuse A outcomes")
        if args.phase == "evaluate" and not (root / "A/search/locked_candidate.json").is_file():
            raise ValueError("Run search before evaluate")
    if not previous:
        output.mkdir(parents=True, exist_ok=False)
        snapshots.mkdir()
        save_environment_snapshot(environment, output)
        save(output / "split_manifest.json", split)
        if raw_catalog is not None:
            save(catalog_snapshot, raw_catalog)
    # Keep credentials outside persisted profiles, including on subsequent phase invocations.
    for label, source in (("subject", model), ("reflector", reflector_path)):
        profile = yaml.safe_load(source.read_text())["model"]
        concrete = resolve_model_config(profile)
        key_var = "GEPA_" + label.upper() + "_API_KEY"
        if concrete["api_key"]:
            os.environ[key_var] = concrete["api_key"]
        if not previous:
            protected = (
                profile
                | concrete
                | {"resolved": True, "api_key": "${" + key_var + "}" if concrete["api_key"] else None}
            )
            (snapshots / f"{label}.yaml").write_text(yaml.safe_dump({"model": protected}))
    if not previous:
        for arm, (config, _) in resolved.items():
            config = deepcopy(config)
            if raw_catalog is not None:
                ext = next(item for item in config["extensions"] if item["name"] == "gepa_context")
                ext["tool_descriptions"]["catalog_path"] = str(catalog_snapshot.resolve())
            config["model"] = yaml.safe_load((snapshots / "subject.yaml").read_text())["model"]
            (snapshots / f"{arm}.yaml").write_text(yaml.safe_dump(config))
        save(protocol_path, protocol)
    profiles = {arm: snapshots / f"{arm}.yaml" for arm in profiles}
    model = snapshots / "subject.yaml"
    reflector_path = snapshots / "reflector.yaml"

    def evaluator(arm, path):
        return HarborGepaEvaluator(
            dataset,
            path,
            split,
            profiles[arm],
            model,
            args.workers,
            args.smoke,
            snapshots / "environment.yaml",
            evaluation_seed=cfg.get("evaluation_seed"),
        )

    audit = output / "audit.json"
    audit_arms = ("A", "B") if args.phase in {"h3", "all", "search-both"} else ("A",)
    skip_audit = args.phase == "search" and cfg.get("audit_tasks") == 0
    reset_audit = previous and previous.get("score_order") != policy
    report = read(audit) if audit.exists() and not reset_audit else {}
    discovered_tools = catalog_to_openai_tools(tool_catalog) if tool_catalog is not None else None
    required_slots = {"system_role", "task_framing"} | set(tool_seeds)
    for arm in audit_arms:
        if skip_audit:
            report[arm] = {"admitted": True, "skipped_by_protocol": True, "audit_tasks": 0}
            continue
        if arm not in report:
            config = resolved[arm][0]
            gepa_ext = extension_options(config, "gepa_context") or {}
            report[arm] = run_canary_check(
                config["prompts"],
                mechanisms[arm].trigger,
                initial.slots,
                tools=discovered_tools,
                tool_descriptions=gepa_ext.get("tool_descriptions"),
                optimize_context_slots=mechanisms[arm].optimize_context_slots,
            )
            sample = evaluator(arm, output / "audit" / arm).evaluate(
                initial, split["train"][: cfg.get("audit_tasks", 4)], stage="baseline", seed=seeds[0]
            )
            # Each native log retains the per-call hash of the exact post-compaction messages.
            real_calls = []
            for trace in sorted((output / "audit" / arm).glob("**/agent/*.trajectory.json")):
                log = read(trace).get("info", {}).get("gepa_context", {}).get("exposure_log", [])
                real_calls.append({"trajectory": str(trace.relative_to(output)), "calls": log})
            report[arm]["harbor_outbound"] = real_calls
            report[arm]["training_baseline"] = [asdict(r.score) for r in sample]
            report[arm]["observed_slots"] = sorted({k for r in sample for k in r.score.exposed_slots})
            report[arm]["baseline_pass_and_fail"] = {0.0, 1.0} <= {r.score.reward for r in sample}
    for arm in audit_arms:
        if skip_audit:
            continue
        rows = [EvalScore(**row) for row in report[arm]["training_baseline"]]
        report[arm].update(baseline_admission(rows, smoke=args.smoke, required_slots=required_slots))
    save(audit, report)
    if previous and previous.get("score_order") != policy:
        protocol["score_order"] = policy
        save(protocol_path, protocol)
    if args.phase == "audit":
        return {"audit": str(audit)}
    for arm in audit_arms:
        if not report[arm]["admitted"]:
            raise ValueError(f"Insufficient real baseline evidence for {arm}; see {audit}")

    def search(arm, root, seed):
        directory = root / arm / "search"
        if (directory / "search_cost.json").exists():
            return
        options = dict(cfg["search"])
        gate_mode = options.pop("gate_mode", "strict")
        second_batch = options.pop("second_batch", None)
        budget_checkpoints = options.pop("budget_checkpoints", None)
        sample_by_cluster = options.pop("sample_by_cluster", False)
        min_paired_tasks = options.pop("min_paired_tasks", 1)
        require_full_validation_panel = options.pop("require_full_validation_panel", False)
        max_physical_dispatches = options.pop("max_physical_dispatches", None)
        max_wall_seconds = options.pop("max_wall_seconds", None)
        reflector = ReflectorTransport(
            reflector_path, profiles[arm], root / arm / "reflection_cost.json", args.smoke,
            max_calls=cfg["reflector"].get("max_calls"),
        )
        mutator = ReflectiveMutator(
            reflector,
            update_mode=options.pop("update_mode"),
            feedback_mode=options.pop("feedback_mode"),
            output_retries=cfg["reflector"]["output_retries"],
            specs=mechanisms[arm].build_slot_specs(tool_catalog),
        )
        ev = evaluator(arm, root / arm / "trials")
        GepaEngine(
            ev,
            mutator,
            directory,
            seed=seed,
            config_sha256=digest([protocol, arm]),
            gate_mode=gate_mode,
            second_batch=second_batch,
            budget_checkpoints=budget_checkpoints,
            sample_by_cluster=sample_by_cluster,
            min_paired_tasks=min_paired_tasks,
            require_full_validation_panel=require_full_validation_panel,
            max_physical_dispatches=max_physical_dispatches,
            max_wall_seconds=max_wall_seconds,
            **options,
        ).run(
            initial,
            split["train"],
            split["val_active"],
            resume=args.resume,
            train_clusters={t: split["tasks"][t]["cluster_id"] for t in split["train"]},
        )
        rows = read(directory / "eval_cache.json").values()
        costs = [r["score"]["cost"] for r in rows] + reflector.costs
        save(
            directory / "search_cost.json",
            dict(
                task_evaluations=len(rows),
                physical_dispatches=ev.physical_dispatches,
                task_usage={
                    k: {
                        "known_sum": sum(r["score"][k] for r in rows if r["score"][k] is not None),
                        "measured_tasks": sum(r["score"][k] is not None for r in rows),
                    }
                    for k in ("input_tokens", "output_tokens", "wall_seconds")
                },
                reflection_usage=[r.get("usage") for r in reflector.calls],
                attempts=sum(r["score"]["attempt_count"] for r in rows),
                reflection_calls=len(reflector.calls),
                reflection_call_limit=reflector.max_calls,
                known_cost_usd=sum(c for c in costs if c is not None),
                cost_coverage=sum(c is not None for c in costs) / len(costs),
            ),
        )

    def measure(arm, root, seed, dose, tasks):
        c = Candidate.load(read(root / arm / "search/checkpoints" / f"dose_{dose}.json"))
        path = root / arm / "held_out" / (c.sha256 + ".json")
        if not path.exists():
            records = evaluator(arm, root / arm / "trials").evaluate(c, tasks, stage="held_out", seed=seed)
            save(path, {r.score.task_id: asdict(r.score) for r in records})
        return {t: EvalScore(**r) for t, r in read(path).items()}

    effects = {}
    accuracy_effects = {}
    for seed in seeds:
        root = output / f"seed_{seed}"
        for arm in audit_arms:
            search(arm, root, seed)
    for seed in seeds:
        root = output / f"seed_{seed}"
        if args.phase in {"search", "search-both"}:
            continue
        test = split["test"]
        panel = split["h3_panel"]
        clusters = {t: split["tasks"][t]["cluster_id"] for t in test}
        a0, half, a1 = [measure("A", root, seed, d, test) for d in ("0", "half", "full")]
        report = {d: paired(a0, arm, clusters, seed=seed) for d, arm in (("half", half), ("full", a1))}
        save(root / "paired_report.json", report)
        effects[seed] = report["full"]["delta_pp"]
        accuracy_effects[seed] = report["full"]["accuracy_mean"]["delta_pp"]
        if args.phase in {"all", "h3"}:
            b0, b1 = [measure("B", root, seed, d, panel) for d in ("0", "full")]
            save(
                root / "interaction_report.json",
                interaction(
                    a0,
                    a1,
                    b0,
                    b1,
                    {t: clusters[t] for t in panel},
                    seed=seed,
                ),
            )
    if effects:
        valid = [e for e in effects.values() if e is not None]
        save(
            output / "seed_effects.json",
            dict(
                delta_pp=effects,
                accuracy_mean_delta_pp=accuracy_effects,
                range_pp=[min(valid), max(valid)] if valid else None,
            ),
        )
    return dict(output=str(output), phase=args.phase, engineering_smoke=args.smoke)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-config", type=Path, default=ROOT / "configs/experiments/gepa_v1.yaml")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--phase", choices=("audit", "search", "search-both", "evaluate", "h3", "all"),
                   default="all")
    p.add_argument("--split-file", type=Path, default=None)
    p.add_argument("--seed-preset", choices=("weak", "standard", "strong"), default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seeds", type=int, nargs="+", help="runtime subset of search seeds")
    for option in ("dry-run", "smoke", "resume"):
        p.add_argument("--" + option, action="store_true")
    args = p.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
