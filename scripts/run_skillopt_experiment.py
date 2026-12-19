"""Run SkillOpt exposure audit, fast/slow training, and held-out paired evaluation."""

import argparse
import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import yaml
from dotenv import load_dotenv

from agent_research.common.config import compose_config, extension_options
from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.splits import split_dataset
from agent_research.optimizations.skillopt_context.analysis import paired
from agent_research.optimizations.skillopt_context.audit import (
    baseline_admission,
    run_skill_canary_check,
)
from agent_research.optimizations.skillopt_context.manifest import (
    SkillOptContextConfig,
    preset_for_prompt_path,
    seed_prompt_path,
)
from agent_research.optimizations.skillopt_context.runner import (
    HarborSkillOptEvaluator,
    OptimizerTransport,
    load_skill_artifact,
)
from skillopt import (
    EvalScore,
    SkillCandidate,
    SkillOptTrainer,
    SkillReflector,
    SkillSpec,
    SlowUpdater,
    digest,
)
from skillopt.trainer import read, save


def run(args):
    from agent_research.benchmarks.harbor_environment import (
        load_environment_config,
        save_environment_snapshot,
    )
    from agent_research.common.llm import resolve_model_config

    load_dotenv(ROOT / ".env")
    dataset, output = args.dataset.resolve(), args.output
    protocol_path = output / "run_protocol.json"
    previous = read(protocol_path) if protocol_path.is_file() else None
    if previous and (str(dataset) != previous["dataset"] or args.smoke != previous["engineering_smoke"]):
        raise ValueError("Choose the dataset and smoke mode belonging to this output")

    cfg = dict(previous["configuration"] if previous else yaml.safe_load(args.experiment_config.read_text()))
    cli_seed = getattr(args, "seed_preset", None)
    cli_initial_skill = getattr(args, "initial_skill", None)
    if cli_seed is not None and cli_initial_skill is not None:
        raise ValueError("Choose either --seed-preset or --initial-skill, not both")

    if previous:
        recorded_seed = previous.get("seed_preset") or cfg.get("seed_preset", "weak")
        if cli_seed is not None and cli_seed != recorded_seed:
            raise ValueError("Choose the seed_preset belonging to this output")
        if cli_initial_skill is not None:
            prev_custom = previous.get("initial_skill_source")
            if not prev_custom or Path(cli_initial_skill).expanduser().resolve() != Path(prev_custom):
                raise ValueError("Choose the initial_skill belonging to this output")
        prompt_override = None
    else:
        prompt_override = None
        if cli_initial_skill is not None:
            cfg["seed_preset"] = "custom"
        elif cli_seed is not None:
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
    if previous and previous.get("score_order") != policy and any(output.glob("seed_*/**/train/*")):
        raise ValueError("Existing training used an earlier scoring protocol; use a new output directory")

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
            ratios=cfg["ratios"],
            shuffle_seed=cfg["shuffle_seed"],
            val_eval_limit=cfg["val_eval_limit"],
            h3_panel_size=cfg.get("h3_panel_size", 24),
        )

    snapshots = output / "config_snapshot"
    agent_profile = snapshots / "agent.yaml" if previous else ROOT / cfg["agent_config"]
    model_path = ROOT / cfg["model_config"]
    optimizer_path = ROOT / (cfg["optimizer"]["model_config"] or cfg["model_config"])
    environment_path = (
        snapshots / "environment.yaml"
        if previous
        else ROOT / cfg.get("environment_config", "configs/environments/harbor_docker.yaml")
    )
    environment, environment_source = load_environment_config(environment_path)

    resolved_agent, resolved_sources = compose_config(
        agent_profile,
        None if previous else model_path,
        None if previous else prompt_override,
    )
    skill_cfg = SkillOptContextConfig.model_validate(extension_options(resolved_agent, "skillopt_context"))
    initial_skill_source = None
    if not previous and cli_initial_skill is not None:
        loaded = load_skill_artifact(cli_initial_skill, max_chars=skill_cfg.max_chars)
        for ext in resolved_agent["extensions"]:
            if ext["name"] == "skillopt_context":
                ext["skill_markdown"] = loaded.markdown
                ext.pop("seed_preset", None)
        skill_cfg = SkillOptContextConfig.model_validate(extension_options(resolved_agent, "skillopt_context"))
        initial_skill_source = str(Path(cli_initial_skill).expanduser().resolve())
    elif previous:
        initial_skill_source = previous.get("initial_skill_source")

    initial = SkillCandidate("s0", skill_cfg.skill_markdown or "")
    effective_seed = (
        previous.get("seed_preset") or cfg.get("seed_preset", "weak")
        if previous
        else cfg.setdefault("seed_preset", skill_cfg.seed_preset or "weak")
    )
    protocol = previous or {
        "method": "skillopt",
        "dataset": str(dataset),
        "engineering_smoke": args.smoke,
        "seed_preset": effective_seed,
        "initial_skill_source": initial_skill_source,
        "configuration": cfg,
        "score_order": policy,
        "environment_source": environment_source,
        "sources": resolved_sources,
        "split_sha256": digest(split),
        "optimizer_source": {
            "path": str(optimizer_path),
            "sha256": sha256(optimizer_path.read_bytes()).hexdigest(),
        },
    }

    if args.dry_run:
        return {
            "protocol": protocol,
            "counts": {k: len(split[k]) for k in ("train", "val_active", "val", "test")},
            "clusters": len({r["cluster_id"] for r in split["tasks"].values()}),
            "per_search_task_limit": len(split["val_active"]) + cfg["train"]["max_eval_calls"],
            "held_out_max": 3 * len(split["test"]),
            "initial_skill_chars": len(initial.markdown),
        }

    seeds = cfg["search_seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or args.workers < 1:
        raise ValueError("Expected distinct search seeds and positive workers")
    for seed in seeds:
        root = output / f"seed_{seed}"
        if args.phase == "evaluate" and not (root / "train/locked_candidate.json").is_file():
            raise ValueError("Run train before evaluate")

    if not previous:
        output.mkdir(parents=True, exist_ok=False)
        snapshots.mkdir()
        save_environment_snapshot(environment, output)
        save(output / "split_manifest.json", split)

    # Keep credentials outside persisted snapshots, including on subsequent --phase runs.
    for label, source in (("subject", model_path), ("optimizer", optimizer_path)):
        profile = yaml.safe_load(source.read_text())["model"]
        concrete = resolve_model_config(profile)
        key_var = "SKILLOPT_" + label.upper() + "_API_KEY"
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
        snapshot_agent = dict(resolved_agent)
        snapshot_agent["model"] = yaml.safe_load((snapshots / "subject.yaml").read_text())["model"]
        (snapshots / "agent.yaml").write_text(yaml.safe_dump(snapshot_agent))
        save(protocol_path, protocol)

    agent_snapshot_path = snapshots / "agent.yaml"
    subject_model_path = snapshots / "subject.yaml"
    optimizer_model_path = snapshots / "optimizer.yaml"

    def evaluator(path: Path) -> HarborSkillOptEvaluator:
        return HarborSkillOptEvaluator(
            dataset,
            path,
            split,
            agent_snapshot_path,
            subject_model_path,
            args.workers,
            args.smoke,
            snapshots / "environment.yaml",
        )

    audit_path = output / "audit.json"
    if not audit_path.exists():
        report = run_skill_canary_check(resolved_agent["prompts"], skill_cfg.placement, initial.markdown)
        sample = evaluator(output / "audit").evaluate(
            initial,
            split["train"][: cfg.get("audit_tasks", 4)],
            stage="baseline",
            seed=seeds[0],
        )
        real_calls = []
        for trace in sorted((output / "audit").glob("**/agent/*.trajectory.json")):
            log = read(trace).get("info", {}).get("skillopt_context", {}).get("exposure_log", [])
            real_calls.append({"trajectory": str(trace.relative_to(output)), "calls": log})
        report["harbor_outbound"] = real_calls
        report["training_baseline"] = [asdict(r.score) for r in sample]
        report["baseline_pass_and_fail"] = {0.0, 1.0} <= {r.score.reward for r in sample}
        rows = [EvalScore(**row) for row in report["training_baseline"]]
        report.update(baseline_admission(rows, smoke=args.smoke))
        save(audit_path, report)

    report = read(audit_path)
    if args.phase == "audit":
        return {"audit": str(audit_path)}
    if not report["admitted"]:
        raise ValueError(f"Insufficient real baseline evidence; see {audit_path}")

    def train_seed(root: Path, seed: int) -> None:
        directory = root / "train"
        if (directory / "search_cost.json").exists():
            return
        train_cfg = dict(cfg["train"])
        spec = SkillSpec(max_chars=skill_cfg.max_chars)
        optimizer = OptimizerTransport(
            optimizer_model_path, agent_snapshot_path, root / "optimizer_cost.json", args.smoke
        )
        reflector = SkillReflector(
            optimizer,
            minibatch_size=train_cfg.pop("reflect_minibatch_size", 4),
            failure_only=train_cfg.pop("failure_only", False),
            positive_criterion=train_cfg.pop("positive_criterion", "binary_pass"),
            use_rejected_buffer=train_cfg.pop("use_rejected_buffer", True),
            max_rejected_history=train_cfg.pop("max_rejected_history", 6),
            use_meta_skill=train_cfg.get("use_meta_skill", True),
            use_protected_appendix=train_cfg.pop("use_protected_appendix", False),
            output_retries=cfg["optimizer"]["output_retries"],
            spec=spec,
        )
        use_slow_update = train_cfg.pop("use_slow_update", True)
        use_meta_skill = train_cfg.pop("use_meta_skill", True)
        slow_updater = SlowUpdater(
            optimizer,
            use_slow_update=use_slow_update,
            use_meta_skill=use_meta_skill,
            output_retries=cfg["optimizer"]["output_retries"],
            spec=spec,
        )
        trainer = SkillOptTrainer(
            evaluator(root / "trials"),
            reflector,
            slow_updater,
            directory,
            config_sha256=digest([protocol, "skillopt"]),
            seed=seed,
            spec=spec,
            **train_cfg,
        )
        trainer.run(initial, split["train"], split["val_active"], resume=args.resume)
        (root / "best_skill.md").write_text((directory / "best_skill.md").read_text())

        rows = list(read(directory / "eval_cache.json").values())
        costs = [r["score"]["cost"] for r in rows] + optimizer.costs
        save(
            directory / "search_cost.json",
            {
                "task_evaluations": len(rows),
                "task_usage": {
                    k: {
                        "known_sum": sum(r["score"][k] for r in rows if r["score"][k] is not None),
                        "measured_tasks": sum(r["score"][k] is not None for r in rows),
                    }
                    for k in ("input_tokens", "output_tokens", "wall_seconds")
                },
                "optimizer_usage": [r.get("usage") for r in optimizer.calls],
                "attempts": sum(r["score"]["attempt_count"] for r in rows),
                "optimizer_calls": len(optimizer.calls),
                "known_cost_usd": sum(c for c in costs if c is not None),
                "cost_coverage": (sum(c is not None for c in costs) / len(costs)) if costs else 1.0,
            },
        )

    def measure(root: Path, seed: int, dose: str, tasks: list[str]) -> dict[str, EvalScore]:
        cand = SkillCandidate.load(read(root / "train/checkpoints" / f"dose_{dose}.json"))
        path = root / "held_out" / (cand.sha256 + ".json")
        if not path.exists():
            records = evaluator(root / "trials").evaluate(cand, tasks, stage="held_out", seed=seed)
            save(path, {r.score.task_id: asdict(r.score) for r in records})
        return {t: EvalScore(**r) for t, r in read(path).items()}

    if args.phase in {"train", "search", "all"}:
        for seed in seeds:
            train_seed(output / f"seed_{seed}", seed)

    effects = {}
    accuracy_effects = {}
    if args.phase in {"evaluate", "all"}:
        test = split["test"]
        clusters = {t: split["tasks"][t]["cluster_id"] for t in test}
        for seed in seeds:
            root = output / f"seed_{seed}"
            s0, half, s1 = [measure(root, seed, d, test) for d in ("0", "half", "full")]
            paired_report = {
                d: paired(s0, arm, clusters, seed=seed) for d, arm in (("half", half), ("full", s1))
            }
            save(root / "paired_report.json", paired_report)
            effects[seed] = paired_report["full"]["delta_pp"]
            accuracy_effects[seed] = paired_report["full"]["accuracy_mean"]["delta_pp"]

    if effects:
        valid = [e for e in effects.values() if e is not None]
        save(
            output / "seed_effects.json",
            {
                "delta_pp": effects,
                "accuracy_mean_delta_pp": accuracy_effects,
                "range_pp": [min(valid), max(valid)] if valid else None,
            },
        )
    return {"output": str(output), "phase": args.phase, "engineering_smoke": args.smoke}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-config", type=Path, default=ROOT / "configs/experiments/skillopt_v1.yaml")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--phase", choices=("audit", "train", "search", "evaluate", "all"), default="all")
    p.add_argument("--seed-preset", choices=("weak", "standard", "strong"), default=None)
    p.add_argument("--split-file", type=Path, default=None)
    p.add_argument("--initial-skill", type=Path, default=None, help="Optional initial Markdown skill file")
    p.add_argument("--workers", type=int, default=1)
    for option in ("dry-run", "smoke", "resume"):
        p.add_argument("--" + option, action="store_true")
    args = p.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
