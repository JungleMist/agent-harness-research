"""Run RSI with an offline or online schedule and a selected evolution strategy."""
import argparse
import asyncio
from pathlib import Path

from agent_research.agents.registry import load_adapter
from agent_research.benchmarks.harbor_dataset import run_dataset
from agent_research.common.config import add_config_arguments, DEFAULT_HARBOR_AGENT_CONFIG
from agent_research.common.paths import ROOT
from agent_research.optimizations.self_improvement.protocol import load_protocol
from agent_research.optimizations.self_improvement.schedule import (
    Evolution, offline_splits, run_offline, run_online)

DEFAULT_CONFIG = ROOT / "configs/experiments/rsi_v1.yaml"


async def run(args):
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    config = load_protocol(args.experiment_config)
    resume = getattr(args, "resume", False)
    if resume and config["mechanism"] != "online":
        raise ValueError("--resume currently supports online RSI only")
    adapter = load_adapter(args.agent_config, model_config=args.model_config, prompt_config=args.prompt_config)
    # An explicit RSI profile makes an external model the observer and coach; the subject keeps its own.
    rsi_model = (load_adapter(args.agent_config, model_config=args.rsi_model_config, prompt_config=args.prompt_config)
                 if args.rsi_model_config is not None else None)
    # RSI validates its LLM settings and probes endpoint capabilities before any subject task runs.
    evolve = Evolution(config, adapter, smoke=args.smoke, resume=resume, rsi_model=rsi_model)
    options = dict(agent_config=args.agent_config, model_config=args.model_config,
                   prompt_config=args.prompt_config, environment_config=args.environment_config,
                   workers=args.workers, smoke=args.smoke, steps=args.steps, wall=args.wall_time)

    async def dispatch(task_root, destination, names, state):
        return await run_dataset(task_root, destination, task_names=names, rsi_state=state, **options)

    if config["mechanism"] == "online":
        if any(value is not None for value in (args.train, args.dev, args.test, args.train_ratio)):
            raise ValueError("Online RSI consumes the dataset sequence without split overrides")
        await run_online(dataset, output, config, dispatch=dispatch, evolve=evolve, smoke=args.smoke,
                         environment_config=args.environment_config, resume=resume, rsi_model=evolve.provenance)
        return
    splits, method = offline_splits(dataset, config, train=args.train, dev=args.dev, test=args.test,
                                    train_ratio=args.train_ratio)
    await run_offline(dataset, output, config, dispatch=dispatch, evolve=evolve, smoke=args.smoke,
                      splits=splits, split_method=method, rsi_model=evolve.provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train-ratio", type=float, help="Override the train share in the experiment config")
    parser.add_argument("--train", nargs="+", help="Explicit train IDs; use with --dev")
    parser.add_argument("--dev", nargs="+", help="Explicit dev IDs; use with --train")
    parser.add_argument("--test", nargs="+", help="Explicit test IDs; defaults to remaining tasks in explicit mode")
    parser.add_argument("--resume", action="store_true", help="Resume saved online stages; do not rerun completed streams")
    parser.add_argument("--steps", type=int, help="Override the subject agent's step limit")
    parser.add_argument("--wall-time", type=int, help="Override the subject agent's wall-time budget in seconds")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--environment-config", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Scripted subject, observer and coach; engineering check only")
    parser.add_argument("--rsi-model-config", type=Path,
                        help="Model YAML for the L1 observer and L2 coach; default: the subject's own model (self-coach)")
    add_config_arguments(parser, default_agent_config=DEFAULT_HARBOR_AGENT_CONFIG)
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
