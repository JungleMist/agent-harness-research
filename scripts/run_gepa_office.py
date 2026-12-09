"""Search Office prompt slots with GEPA and score paired holdout tasks with WorkBuddy."""
import argparse
import fcntl
import json
import os
import random
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

import yaml
from dotenv import load_dotenv
from gepa import Candidate, EvalScore, GepaEngine, ReflectiveMutator
from gepa.engine import read, save
from gepa.types import TaskRollout, digest
from agent_research.common.paths import ROOT
from agent_research.optimizations.gepa_context.analysis import interval
from agent_research.optimizations.gepa_context.audit import run_canary_check
from agent_research.optimizations.gepa_context.runner import ReflectorTransport, _action

NAME = "wb-bench-office-v1.0"
DATA = ROOT / "datasets" / NAME
PROFILE = ROOT / "configs/agents/gepa_office.yaml"
PROMPT = ROOT / "configs/prompts/gepa_office.yaml"
SUBJECT = ROOT / "configs/models/local_qwen35-4b.yaml"
SUBJECT_SLUG = "local/qwen35-4b"
SUBJECT_URL_ENV = "WB_QWEN35_4B_BASE_URL"
SUBJECT_KEY_ENV = "WB_QWEN35_4B_API_KEY"
BASE_JOB = "office-rsi-full-mini-swe-qwen35-9b"
SEED = 42


def subject_params(subject, evaluation_seed):
    params = {key: subject[key] for key in ("temperature", "max_output_tokens")}
    if evaluation_seed is not None:
        params["seed"] = evaluation_seed
    return params


def fingerprint(files, base):
    return digest([(str(p.relative_to(base)), sha256(p.read_bytes()).hexdigest())
                   for p in sorted(files) if p.is_file() and "__pycache__" not in p.parts])


def split_office():
    rows, clusters = {}, defaultdict(list)
    for task in sorted((DATA / "tasks").iterdir()):
        meta = tomllib.loads((task / "task.toml").read_text())["metadata"]
        archive = task / "environment/workspace.tar.gz"
        with tarfile.open(archive) as tar:
            inputs = sorted((m.name, sha256(tar.extractfile(m).read()).hexdigest())
                            for m in tar if m.isfile())
        rows[task.name] = dict(category=meta["category"], source=meta["source_case"],
                               workspace=digest(inputs) if inputs else None)
    # Keep identical nonempty input bundles and repeated source cases together.
    for task, row in rows.items():
        matches = {key for key, group in clusters.items() if any(
            rows[t]["source"] == row["source"] or
            (row["workspace"] and rows[t]["workspace"] == row["workspace"]) for t in group)}
        group = [task]
        for key in sorted(matches):
            group.extend(clusters.pop(key))
        clusters[min(group)] = sorted(group)
    rng = random.Random(SEED)
    groups = list(clusters.values())
    rng.shuffle(groups)
    arms = {k: [] for k in ("train", "validation", "test")}
    counts = {k: Counter() for k in arms}
    totals = Counter(r["category"] for r in rows.values())
    ratios = dict(train=.4, validation=.2, test=.4)
    for group in sorted(groups, key=len, reverse=True):
        cats = Counter(rows[t]["category"] for t in group)
        def penalty(k):
            return sum((2*(counts[k][c]-ratios[k]*totals[c])*n+n*n)/totals[c]
                       for c, n in cats.items())
        arm = min(arms, key=penalty)
        counts[arm].update(cats)
        arms[arm].extend(group)
        for t in group:
            rows[t]["cluster"] = min(group)
    if len(rows) != tomllib.loads((DATA/"dataset.toml").read_text())["dataset"]["task_count"] or not all(arms.values()):
        raise ValueError("Incomplete Office dataset or split")
    return dict(**arms, tasks=rows)


def trial_record(result, task, row):
    data = read(result)
    if data["task_name"].split("/")[-1] != task:
        raise ValueError(f"Failed Office trial: {result}")
    agent = result.parent / "agent"
    native_path, metrics_path = agent / "mini-swe-agent.trajectory.json", agent / "metrics.json"
    instruction = (DATA/"tasks"/task/"instruction.md").read_text()
    exception = data.get("exception_info")
    if not native_path.is_file():
        if exception:
            # Infrastructure failure before the agent produced a trajectory: no score.
            return TaskRollout(EvalScore(task, "infra_failed", None, exit_status=str(
                exception.get("exception_type", ""))), row["category"], instruction, (), (), "infra_failed")
        raise ValueError(f"Failed Office trial: {result}")
    native = read(native_path)
    info = native["info"]
    log = info.get("gepa_context", {}).get("exposure_log", [])
    exposed = sorted({k for call in log for k, s in call["slots"].items() if s["exposed"]})
    if exception and info.get("exit_status") not in {"RepeatedFormatError", "AgentTimeoutError"}:
        return TaskRollout(EvalScore(task, "infra_failed", None, exit_status=str(
            info.get("exit_status") or exception.get("exception_type", ""))),
            row["category"], instruction, (), (), "infra_failed")
    if not {"system_role", "task_framing"} <= set(exposed):
        raise ValueError(f"Missing outbound GEPA evidence: {agent}")
    if exception:
        # The model failed to produce a gradable submission; no verifier ran.
        reward = 0.0
    else:
        reward = (data.get("verifier_result") or {}).get("rewards", {}).get("reward")
        if not isinstance(reward, (float, int)) or not 0 <= reward <= 1:
            raise ValueError(f"Missing or invalid Office reward: {result}")
        verdict = read(result.parent / "verifier/score.json")
        if verdict.get("test_status") not in {"full_pass", "partial_pass", "no_pass"} or verdict.get("reward") != reward:
            raise ValueError(f"Unscored or inconsistent Office verifier result: {result}")
    metrics = read(metrics_path) if metrics_path.is_file() else {}
    steps = tuple(_action(c["function"]["name"], c["function"].get("arguments", {}))
                  for m in native["messages"] for c in m.get("tool_calls") or [])
    errors = tuple({"returncode": m["extra"]["returncode"]} for m in native["messages"]
                   if m.get("role") == "tool" and m.get("extra", {}).get("returncode") not in (None, 0))
    score = EvalScore(task, "completed", reward, reward_only=True, steps=metrics.get("rounds"),
                      input_tokens=metrics.get("input_tokens"), output_tokens=metrics.get("output_tokens"),
                      wall_seconds=metrics.get("agent_elapsed_seconds"), exposed_slots=tuple(exposed),
                      exit_status=str(info.get("exit_status", "")), model_responded=bool(steps))
    return TaskRollout(score, row["category"], instruction, steps, errors, score.exit_status)


class OfficeEvaluator:
    def __init__(self, wb, output, split, workers, execution_id=None, evaluation_seed=None):
        self.wb, self.output, self.split, self.workers = wb, output, split, workers
        # A physical dispatch is identified by execution_id; repeats must not reuse
        # the same trial directory merely because the candidate text matches.
        self.execution_id, self.evaluation_seed = execution_id, evaluation_seed

    def launch(self, candidate, tasks, target, dry=False):
        # A private WorkBuddy checkout layout lets its native staging and plugin
        # discovery run unchanged without writing configs into the source checkout.
        with tempfile.TemporaryDirectory(prefix="wb-gepa-") as directory:
            root = Path(directory)
            ignore = shutil.ignore_patterns("__pycache__", "logs")
            for part in ("src", "configs", "scripts"):
                shutil.copytree(self.wb/part, root/part, ignore=ignore)
            if (self.wb/".env").is_file():
                (root/".env").symlink_to(self.wb/".env")
            (root/".venv").symlink_to(self.wb/".venv")
            subset = root/"datasets"/NAME
            subset.mkdir(parents=True)
            shutil.copy2(DATA/"dataset.toml", subset/"dataset.toml")
            shutil.copytree(DATA/"shared", subset/"shared")
            for task in tasks:
                shutil.copytree(DATA/"tasks"/task, subset/"tasks"/task)
            profile = yaml.safe_load(PROFILE.read_text())
            profile["prompt_config"] = str(PROMPT)
            profile["extensions"][0]["slots"] = dict(candidate.slots)
            agent_path = target/"agent.yaml"
            target.mkdir(parents=True, exist_ok=True)
            agent_path.write_text(yaml.safe_dump(profile))
            subject = yaml.safe_load(SUBJECT.read_text())["model"]
            model_path = root/"configs/models"/(SUBJECT_SLUG+".yaml")
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model_path.write_text(yaml.safe_dump({"model": {
                "name": subject["name"].split("/",1)[-1], "protocols": ["openai"],
                "backend_url_env": SUBJECT_URL_ENV, "backend_key_env": SUBJECT_KEY_ENV,
                "context_window": subject["max_input_tokens"],
                "params": subject_params(subject, self.evaluation_seed)}}))
            shutil.copy2(model_path, target/"model.yaml")
            jobs = root/"configs/jobs"
            job = yaml.safe_load((jobs/(BASE_JOB+".yaml")).read_text())
            job.update(model=SUBJECT_SLUG, jobs_dir=str(target/"jobs"), harness_params_override={
                "research_root":str(ROOT), "agent_config":str(agent_path), "prompt_config":str(PROMPT)},
                orchestrator_override={"n_concurrent_trials": self.workers})
            job_path = jobs/"gepa-office.yaml"
            job_path.write_text(yaml.safe_dump(job))
            shutil.copy2(job_path, target/"job.yaml")
            env = dict(os.environ, PATH=str(self.wb/".venv/bin")+":"+os.environ["PATH"],
                       PYTHONPATH=str(root/"src"), SHARDS="1", SHARED_PROXY="0",
                       DISABLE_VERIFICATION="0", DRY_RUN="1" if dry else "0")
            env.setdefault(SUBJECT_URL_ENV, subject["base_url"])
            env.setdefault(SUBJECT_KEY_ENV, subject["api_key"])
            with (target/"workbuddy.log").open("w") as log:
                subprocess.run(["bash","scripts/run.sh","--job","gepa-office"], cwd=root,
                               env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            manifest, = (root/"scripts/logs/instances").glob("*/manifest.json")
            m = read(manifest)
            save(target/"resolved.json", {k:m.get(k) for k in
                 ("model_slug","harness_slug","dataset_runtime","selected_tasks")})
            if dry:
                from subprocess import DEVNULL
                subprocess.run([str(self.wb/".venv/bin/python"), "-m","workbuddy_bench.runner.prepare_job",
                                str(job_path),"--output-dir",str(target/"runtime"),"--manifest",str(manifest)],
                               cwd=root, env=env, stdout=DEVNULL, check=True)
                runtime, = (target/"runtime").glob("*.yaml")
                cfg = yaml.safe_load(runtime.read_text())
                assert cfg["agents"][0]["kwargs"]["agent_config"] == str(agent_path)
                assert cfg["verifier"]["import_path"].endswith(":CompositeVerifier")

    def evaluate(self, candidate, task_ids, *, stage, seed):
        suffix = candidate.sha256 + ("-" + self.execution_id if self.execution_id else "")
        dest = self.output/"trials"/suffix
        records = {}
        for folder in sorted(dest.glob("batch-*/jobs/*/*/result.json")):
            try:
                task = read(folder)["task_name"].split("/")[-1]
                if task in task_ids and task not in records:
                    record = trial_record(folder, task, self.split["tasks"][task])
                    if record.score.status == "completed":
                        records[task] = record
            except (ValueError, FileNotFoundError, KeyError):
                continue  # Keep earlier attempts on disk for diagnosis.
        missing = [t for t in task_ids if t not in records]
        if missing:
            dest.mkdir(parents=True, exist_ok=True)
            batch = Path(tempfile.mkdtemp(prefix="batch-",dir=dest))
            save(batch/"selection.json", dict(stage=stage, seed=seed, tasks=missing,
                 evaluation_seed=self.evaluation_seed, candidate=candidate.record()))
            print(f"{stage}: {candidate.id}, {len(missing)} tasks. Log: {batch / 'workbuddy.log'}", flush=True)
            self.launch(candidate, missing, batch)
            for result in (batch/"jobs").glob("*/*/result.json"):
                task = read(result)["task_name"].split("/")[-1]
                if task not in missing or task in records:
                    raise ValueError(f"Unexpected or duplicate trial: {result}")
                records[task] = trial_record(result, task, self.split["tasks"][task])
        return [records[t] for t in task_ids]


def run(args):
    wb, out = args.workbuddy.resolve(), args.output.resolve()
    split = split_office()
    profile = yaml.safe_load(PROFILE.read_text())
    initial = Candidate("c0",profile["extensions"][0]["slots"])
    evaluator = OfficeEvaluator(wb, out, split, args.workers,
                                evaluation_seed=args.evaluation_seed)
    run_canary_check(yaml.safe_load(PROMPT.read_text())["prompts"], "after_first_bash", initial.slots)
    if args.dry_run:
        with tempfile.TemporaryDirectory() as temp:
            evaluator.launch(initial, split["train"][:1], Path(temp), dry=True)
        print(json.dumps({k:len(split[k]) for k in ("train","validation","test")}))
        return
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = dict(seed=args.search_seed, split_seed=SEED, candidates=args.candidates,
                    eval_budget=args.budget, evaluation_seed=args.evaluation_seed,
                    sampling="unseeded" if args.evaluation_seed is None else "request_seed",
                    update_mode=args.update_mode, budget_checkpoints=sorted(set(args.budget_checkpoints or [])),
                    gate_mode=args.gate_mode, second_batch=args.second_batch,
                    minibatch=3, workers=args.workers, enable_merge=False,
                    split_sha256=digest(split),
                    dataset_sha256=fingerprint(DATA.rglob("*"), DATA),
                    reflector=str(args.reflector.resolve()), reflector_sha256=sha256(args.reflector.read_bytes()).hexdigest(),
                    workbuddy=str(wb), subject=SUBJECT_SLUG, subject_sha256=sha256(SUBJECT.read_bytes()).hexdigest(),
                    research_sha256=fingerprint((ROOT/"src").rglob("*.py"),ROOT),
                    subject_endpoint_sha256=digest(os.environ.get(SUBJECT_URL_ENV) or
                        yaml.safe_load(SUBJECT.read_text())["model"]["base_url"]),
                    configs_sha256=fingerprint([PROFILE,PROMPT,Path(__file__).resolve()],ROOT),
                    workbuddy_sha256=fingerprint((p for part in ("src","configs","scripts") for p in
                        (wb/part).rglob("*") if "logs" not in p.parts),wb))
    if (out/"protocol.json").exists() and read(out/"protocol.json") != protocol:
        raise ValueError("Run protocol changed. Choose a fresh --output.")
    save(out/"protocol.json",protocol)
    save(out/"split.json",split)
    audit = evaluator.evaluate(initial,split["train"][:1],stage="audit",seed=args.search_seed)
    save(out/"audit.json",asdict(audit[0].score))
    print(f"Office audit reward={audit[0].score.reward}; {out / 'audit.json'}", flush=True)
    if args.phase == "audit":
        return
    if args.phase == "search":
        load_dotenv(ROOT/".env")
        reflector = ReflectorTransport(args.reflector,PROFILE,out/"reflection.json",False)
        GepaEngine(evaluator,ReflectiveMutator(reflector,update_mode=args.update_mode),out/"search",seed=args.search_seed,
                   config_sha256=digest(protocol),max_candidates=args.candidates,
                   max_eval_calls=args.budget,minibatch_size=3,gate_mode=args.gate_mode,
                   second_batch=args.second_batch,budget_checkpoints=args.budget_checkpoints,
                   enable_merge=False).run(
            initial,split["train"],split["validation"],resume=True,
            train_clusters={t:split["tasks"][t]["cluster"] for t in split["train"]})
        return
    load_dotenv(ROOT/".env")
    reflector = ReflectorTransport(args.reflector,PROFILE,out/"reflection.json",False)
    engine = GepaEngine(evaluator,ReflectiveMutator(reflector,update_mode=args.update_mode),out/"search",seed=args.search_seed,
                        config_sha256=digest(protocol),max_candidates=args.candidates,
                        max_eval_calls=args.budget,minibatch_size=3,gate_mode=args.gate_mode,
                        second_batch=args.second_batch,budget_checkpoints=args.budget_checkpoints,
                        enable_merge=False)
    best = engine.run(initial,split["train"],split["validation"],resume=True,
                      train_clusters={t:split["tasks"][t]["cluster"] for t in split["train"]})
    baseline, optimized = [evaluator.evaluate(c,split["test"],stage="held_out",seed=args.search_seed)
                           for c in (initial,best)]
    paired = [(a,b) for a,b in zip(baseline,optimized,strict=True)
              if a.score.reward is not None and b.score.reward is not None]
    if not paired:
        raise ValueError("No jointly scoreable held-out Office tasks")
    pairs = [{"task":a.score.task_id,"initial":a.score.reward,"optimized":b.score.reward,
              "delta":b.score.reward-a.score.reward} for a,b in paired]
    deltas = {p["task"]:p["delta"] for p in pairs}
    clusters = {t:split["tasks"][t]["cluster"] for t in deltas}
    excluded = [a.score.task_id for a,b in zip(baseline,optimized,strict=True)
                if a.score.reward is None or b.score.reward is None]
    save(out/"paired_report.json", dict(metric="workbuddy_reward", pairs=pairs,
         initial_mean=mean(p["initial"] for p in pairs), optimized_mean=mean(p["optimized"] for p in pairs),
         mean_delta=mean(p["delta"] for p in pairs), cluster_bootstrap_95=interval(deltas,clusters,2000,SEED),
         test_tasks=len(pairs), excluded_tasks=excluded,
         identical_candidate=best.sha256==initial.sha256))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workbuddy",type=Path,default=ROOT.parent/"workbuddy-bench")
    p.add_argument("--output",type=Path,default=ROOT/"results/gepa-office-qwen4b-featherless")
    p.add_argument("--reflector",type=Path,default=ROOT/"configs/models/featherless_deepseek_v41_flash.yaml")
    p.add_argument("--phase",choices=["audit","search","all"],default="all")
    p.add_argument("--search-seed",type=int,default=SEED)
    sampling = p.add_mutually_exclusive_group()
    sampling.add_argument("--evaluation-seed",type=int,default=SEED)
    sampling.add_argument("--unseeded", dest="evaluation_seed", action="store_const", const=None)
    p.add_argument("--gate-mode",choices=["strict","second_batch"],default="strict")
    p.add_argument("--second-batch",type=json.loads,default=None,
                   help="JSON object with trigger_valid_fraction, required_coverage and noise_band")
    p.add_argument("--update-mode",choices=["targeted","whole_pack"],default="targeted")
    p.add_argument("--budget-checkpoints",type=json.loads,default=None,
                   help="JSON list of billed task-evaluation checkpoints")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--budget",type=int,default=64)
    p.add_argument("--candidates",type=int,default=6)
    args = p.parse_args()
    if min(args.budget,args.workers,args.candidates)<1:
        p.error("workers, candidates and budget must be positive")
    run(args)
