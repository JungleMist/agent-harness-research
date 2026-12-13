"""Tool-error guidance and repair: paired control-vs-RSI significance analysis.

Guidance endpoints: tool errors per task and per 100 model calls (execution, call_format, timeout),
and the incidence of tasks with at least one error of each kind.
Repair endpoints: after a call_format error, did a later step produce a tool call at all (format
recovery); after an execution/timeout error, did a later step produce an error-free tool result
(execution recovery); and the share of repeated error signatures.

Reads only run artifacts. Writes JSON next to the run's analysis/ directory and prints a summary.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rsi.atif import tool_errors  # noqa: E402

BOOTSTRAP = 10_000
SEED = 20261212
ENDPOINTS = ("errors_total", "errors_execution", "errors_call_format", "errors_timeout",
             "errors_per_100_calls", "call_format_recovery", "execution_recovery", "repeat_signature_rate")


def read_json(path):
    return json.loads(Path(path).read_text())


def family(task):
    return task.rsplit("-", 1)[0] if task.count("-") >= 2 else task


def last_line(text):
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    return lines[-1][:160] if lines else "?"


def task_stats(atif_path):
    """Per-attempt counters: errors by kind, recovery after errors, repeats, calls."""
    stats = {"calls": 0, "execution": 0, "call_format": 0, "timeout": 0,
             "recovered_execution": 0, "recovered_call_format": 0, "unattached": 0,
             "signatures": Counter()}
    path = Path(atif_path)
    if not path.is_file():
        return None
    try:
        atif = read_json(path)
    except (ValueError, OSError):
        return None
    steps = atif.get("steps") or []
    events = list(tool_errors(atif, str(path)))
    stats["calls"] = sum(len(step.get("tool_calls") or []) for step in steps)
    error_steps = {event["step_index"] for event in events if event.get("step_index") is not None}
    call_steps = [i for i, step in enumerate(steps) if step.get("tool_calls")]
    clean_call_steps = [i for i in call_steps if i not in error_steps]
    for event in events:
        kind = event["kind"]
        stats[kind] = stats.get(kind, 0) + 1
        stats["signatures"][last_line(event.get("diagnostic"))] += 1
        index = event.get("step_index")
        if index is None:
            stats["unattached"] += 1
        if kind == "call_format":
            recovered = any(j > index for j in call_steps) if index is not None else bool(call_steps)
            stats["recovered_call_format"] += bool(recovered)
        elif kind in ("execution", "timeout"):
            recovered = any(j > index for j in clean_call_steps) if index is not None else bool(clean_call_steps)
            stats["recovered_execution"] += bool(recovered)
    return stats


def paired_rows(run):
    """(batch, task, control_stats, rsi_stats) for paired completed tasks from batch 2 on."""
    protocol = read_json(run / "run_protocol.json")
    rows = []
    for entry in protocol["batches"]:
        if entry["batch"] < 2:
            continue
        folder = run / "batches" / f"{entry['batch']:04d}"
        streams = {}
        for stream in ("control", "rsi"):
            tasks = {}
            result_file = folder / f"{stream}_result.json"
            if not result_file.is_file():
                result_file = folder / stream / "summary.json"
            completed = {row["task"] for row in read_json(result_file).get("tasks") or []
                         if row.get("status") == "completed"} if result_file.is_file() else set()
            for task in entry["task_ids"]:
                if task not in completed:
                    continue
                atif = sorted((folder / stream / "tasks" / task).glob("jobs/*/*/agent/trajectory.json"))
                if len(atif) != 1:
                    continue
                stats = task_stats(atif[0])
                if stats is not None:
                    tasks[task] = stats
            streams[stream] = tasks
        for task in sorted(streams["control"].keys() & streams["rsi"].keys()):
            rows.append((entry["batch"], task, streams["control"][task], streams["rsi"][task]))
    return rows, protocol


def value(stats, endpoint):
    if endpoint == "errors_total":
        return float(stats["execution"] + stats["call_format"] + stats["timeout"])
    if endpoint in ("errors_execution", "errors_call_format", "errors_timeout"):
        return float(stats[endpoint[len("errors_"):]])
    if endpoint == "errors_per_100_calls":
        return 100.0 * (stats["execution"] + stats["call_format"] + stats["timeout"]) / stats["calls"] if stats["calls"] else None
    if endpoint == "call_format_recovery":
        total = stats["call_format"]
        return stats["recovered_call_format"] / total if total else None
    if endpoint == "execution_recovery":
        total = stats["execution"] + stats["timeout"]
        return stats["recovered_execution"] / total if total else None
    if endpoint == "repeat_signature_rate":
        total = stats["execution"] + stats["call_format"] + stats["timeout"]
        return 1 - len(stats["signatures"]) / total if total else None
    raise ValueError(endpoint)


def mean_interval(deltas):
    if not deltas:
        return None
    groups = defaultdict(list)
    for task, delta in deltas:
        groups[family(task)].append(delta)
    units = [(sum(group), len(group)) for group in groups.values()]
    rng = random.Random(SEED)
    means = []
    for _ in range(BOOTSTRAP):
        picked = rng.choices(units, k=len(units))
        means.append(sum(total for total, _ in picked) / sum(size for _, size in picked))
    means.sort()
    return [round(means[int(0.025 * BOOTSTRAP)], 4), round(means[int(0.975 * BOOTSTRAP) - 1], 4)]


def sign_test(wins, losses):
    n = wins + losses
    if not n:
        return 1.0
    low = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(low + 1)) / 2 ** n)


def effect(rows, endpoint):
    deltas = []
    for _, task, control, rsi in rows:
        a, b = value(control, endpoint), value(rsi, endpoint)
        if a is None or b is None:
            continue
        deltas.append((task, b - a))
    if not deltas:
        return {"n": 0}
    values = [delta for _, delta in deltas]
    return {"n": len(values), "control_mean": None, "rsi_mean": None,
            "delta": round(statistics.mean(values), 4),
            "median": round(statistics.median(values), 4),
            "ci95_family": mean_interval(deltas),
            "wins": sum(d > 0 for d in values), "losses": sum(d < 0 for d in values),
            "ties": sum(d == 0 for d in values),
            "p": round(sign_test(sum(d > 0 for d in values), sum(d < 0 for d in values)), 4)}


def incidence(rows, kind):
    """Share of tasks with at least one error of the kind; McNemar-style discordant counts."""
    pairs = []
    for _, task, control, rsi in rows:
        co = (control[kind] > 0) if kind != "total" else (
            control["execution"] + control["call_format"] + control["timeout"] > 0)
        ro = (rsi[kind] > 0) if kind != "total" else (
            rsi["execution"] + rsi["call_format"] + rsi["timeout"] > 0)
        pairs.append((task, 1.0 if co else 0.0, 1.0 if ro else 0.0))
    delta = statistics.mean(ro - co for _, co, ro in pairs)
    rsi_only = sum(1 for _, co, ro in pairs if ro and not co)
    control_only = sum(1 for _, co, ro in pairs if co and not ro)
    return {"n": len(pairs), "control_rate": round(statistics.mean(co for _, co, _ in pairs), 4),
            "rsi_rate": round(statistics.mean(ro for _, _, ro in pairs), 4),
            "delta": round(delta, 4),
            "ci95_family": mean_interval([(task, ro - co) for task, co, ro in pairs]),
            "rsi_only": rsi_only, "control_only": control_only,
            "p": round(sign_test(rsi_only, control_only), 4)}


def analyze(run):
    run = Path(run).resolve()
    rows, protocol = paired_rows(run)
    doses = {}
    applied = 0
    for entry in protocol["batches"]:
        doses[entry["batch"]] = applied
        if (entry.get("evolution") or {}).get("status") == "completed":
            applied += 1
    result = {"run": str(run), "paired_tasks": len(rows),
              "coverage": {"with_errors_control": sum(1 for _, _, c, _ in rows if c["execution"] + c["call_format"] + c["timeout"]),
                           "with_errors_rsi": sum(1 for _, _, _, r in rows if r["execution"] + r["call_format"] + r["timeout"]),
                           "call_format_both": sum(1 for _, _, c, r in rows if c["call_format"] and r["call_format"])},
              "endpoints": {}, "incidence": {}, "by_dose": {}}
    for endpoint in ENDPOINTS:
        item = effect(rows, endpoint)
        if item.get("n"):
            # descriptive means over the paired subset
            pairs = [(task, value(c, endpoint), value(r, endpoint)) for _, task, c, r in rows]
            pairs = [(t, a, b) for t, a, b in pairs if a is not None and b is not None]
            item["control_mean"] = round(statistics.mean(a for _, a, _ in pairs), 4)
            item["rsi_mean"] = round(statistics.mean(b for _, _, b in pairs), 4)
        result["endpoints"][endpoint] = item
    for kind in ("total", "execution", "call_format"):
        result["incidence"][kind] = incidence(rows, kind)
    buckets = defaultdict(list)
    for batch, task, control, rsi in rows:
        applied = doses.get(batch, 0)
        bucket = next((name for limit, name in ((5, "1-5"), (10, "6-10"), (15, "11-15")) if applied <= limit), "16+")
        buckets[bucket].append((batch, task, control, rsi))
    for bucket, subset in sorted(buckets.items()):
        result["by_dose"][bucket] = {"n": len(subset),
                                     "errors_total": effect(subset, "errors_total"),
                                     "errors_per_100_calls": effect(subset, "errors_per_100_calls"),
                                     "call_format_recovery": effect(subset, "call_format_recovery")}
    output = run / "analysis" / "tool_errors.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    args = parser.parse_args()
    for run in args.run:
        result = analyze(run)
        print(f"===== {Path(result['run']).name}: paired={result['paired_tasks']} coverage={result['coverage']}")
        for name, item in result["endpoints"].items():
            print(f"  {name:26s} n={item['n']:3d} control={item['control_mean']:+.4f} rsi={item['rsi_mean']:+.4f} "
                  f"delta={item['delta']:+.4f} ci={item['ci95_family']} w/l/t={item['wins']}/{item['losses']}/{item['ties']} p={item['p']}")
        for name, item in result["incidence"].items():
            print(f"  incidence[{name:11s}] control={item['control_rate']:.4f} rsi={item['rsi_rate']:.4f} "
                  f"delta={item['delta']:+.4f} ci={item['ci95_family']} rsi/control only={item['rsi_only']}/{item['control_only']} p={item['p']}")
        for bucket, item in result["by_dose"].items():
            e = item["errors_per_100_calls"]
            print(f"  dose {bucket}: n={item['n']} errors/100calls delta={e.get('delta')} ci={e.get('ci95_family')} p={e.get('p')}")


if __name__ == "__main__":
    main()
