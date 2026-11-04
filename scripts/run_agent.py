"""Single local task with the harness selected by the agent config. --smoke uses deterministic model responses."""
import argparse
import json
from pathlib import Path

from agent_research.common.config import add_config_arguments
from agent_research.common.output import create_output_directory, agent_label, OUTPUT_PATTERN, SMOKE_MODEL
from agent_research.common.paths import ROOT
from agent_research.common.smoke import SMOKE_TASK
from agent_research.common.task_metrics import chat_trajectory_metrics
from agent_research.agents.registry import load_adapter
from dotenv import load_dotenv


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--task")
    parser.add_argument("--model")
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--output", type=Path, help="Explicit trajectory FILE; default: " + OUTPUT_PATTERN + "trajectory.json")
    add_config_arguments(parser)
    args = parser.parse_args()
    if not args.smoke and (not args.task or args.workdir is None):
        parser.error("real inference requires --task and an explicitly selected workspace")
    adapter = load_adapter(args.agent_config, model_config=args.model_config, prompt_config=args.prompt_config)
    model = SMOKE_MODEL if args.smoke else adapter.resolve_model_config(args.model)["name"]
    if args.output is None:
        try:
            directory = create_output_directory(None, dataset="local-smoke" if args.smoke else "local",
                                                agent=agent_label(adapter.config_sources), model=model)
        except FileExistsError as error:
            parser.error(str(error))
        trajectory = directory / "trajectory.json"
    else:
        trajectory = args.output.expanduser().resolve()
    args.workdir = args.workdir or trajectory.parent / "workspace"
    args.workdir.mkdir(parents=True, exist_ok=True)
    data = None
    previous_trace = trajectory.stat().st_mtime_ns if trajectory.exists() else None
    try:
        result, data = adapter.run(args.task or SMOKE_TASK, workdir=args.workdir.resolve(),
                                  output=trajectory, smoke=args.smoke, model_name=args.model)
    finally:
        # Upstream saves even when the model/tool raises; keep those partial metrics.
        # Ignore a stale explicit trajectory if initialization failed before this run.
        if data is None and trajectory.is_file() and trajectory.stat().st_mtime_ns != previous_trace:
            try:
                data = json.loads(trajectory.read_text())
            except (OSError, ValueError):
                pass
        if data is not None:
            metrics = chat_trajectory_metrics(data)
            metrics["elapsed_seconds"] = metrics["agent_elapsed_seconds"]
            (trajectory.parent / "summary.json").write_text(json.dumps({"trajectory": str(trajectory),
                "exit_status": data.get("info", {}).get("exit_status"), "engineering_smoke": args.smoke,
                "metrics": metrics}, indent=2) + "\n")
    print(json.dumps({**result, "output": str(trajectory)}))
    return 0 if result.get("exit_status") == "Submitted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
