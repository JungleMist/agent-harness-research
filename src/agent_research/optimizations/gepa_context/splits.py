"""Group task-visible workbooks before allocating any evaluation panels."""

import tomllib
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from math import isclose
from random import Random
from xml.etree import ElementTree
from zipfile import ZipFile


def describe(task):
    metadata_path = task / "task.toml"
    if task.is_symlink() or any(
        (task / path).is_symlink() for path in ("task.toml", "environment", "environment/input.xlsx")
    ):
        raise ValueError(f"Expected task-visible inputs inside {task}")
    meta = tomllib.loads(metadata_path.read_text())["metadata"]
    workbook = task / "environment/input.xlsx"
    with ZipFile(workbook) as archive:
        xml = ElementTree.fromstring(archive.read("xl/workbook.xml"))
    names = [node.attrib["name"].strip().casefold() for node in xml.findall("./{*}sheets/{*}sheet")]
    return dict(
        category=meta["category"],
        source_id=meta["source_id"],
        sheet_names=names,
        workbook_sha256=sha256(workbook.read_bytes()).hexdigest(),
    )


def split_dataset(
    dataset, *, ratios=(0.35, 0.20, 0.45), shuffle_seed=42, val_eval_limit=16, h3_panel_size=24, smoke=False
):
    if (
        len(ratios) != 3
        or min(ratios) <= 0
        or not isclose(sum(ratios), 1)
        or min(val_eval_limit, h3_panel_size) < 1
    ):
        raise ValueError("Invalid split proportions or panel size")
    rows = {p.name: describe(p) for p in sorted(dataset.iterdir()) if (p / "task.toml").is_file()}
    parent = {k: k for k in rows}

    def root(k):
        while k != parent[k]:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    near = []
    evidence = []
    for a, b in combinations(rows, 2):
        left, right = rows[a], rows[b]
        x, y = (set(r["sheet_names"]) for r in (left, right))
        j = len(x & y) / max(1, len(x | y))
        same_family = (
            left["category"] == right["category"]
            and left["category"].casefold() in {"debugging", "financial_model"}
            and left["source_id"].split("_")[0] == right["source_id"].split("_")[0]
        )
        reason = None
        if left["workbook_sha256"] == right["workbook_sha256"]:
            reason = "identical_bytes"
        elif len(x) >= 2 and x == y:
            reason = "sheet_names"
        elif same_family and j >= 0.8:
            reason = "source_family"
        if reason:
            parent[root(b)] = root(a)
            evidence.append([a, b, reason])
        elif 0.5 <= j < 0.8:
            near.append([a, b, j])
    groups = defaultdict(list)
    for k, row in rows.items():
        row["cluster_id"] = root(k)
        groups[root(k)].append(k)
    fallback = len(groups) < 3
    if fallback:
        if not smoke or len(rows) < 3:
            raise ValueError("Three independent clusters required")
        groups = {k: [k] for k in rows}
    rng = Random(shuffle_seed)
    totals = Counter(r["category"] for r in rows.values())
    arms = ("train", "val", "test")
    assigned = {k: [] for k in arms}
    counts = {k: Counter() for k in arms}
    ordered = list(groups.values())
    rng.shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    for i, group in enumerate(ordered):
        additions = Counter(rows[t]["category"] for t in group)

        def penalty(j):
            arm = arms[j]
            total = len(rows)
            target = total * ratios[j]
            previous = len(assigned[arm]) - target
            size_penalty = ((previous + len(group)) ** 2 - previous**2) / total
            return size_penalty + sum(
                (
                    (counts[arm][c] + n - totals[c] * ratios[j]) ** 2
                    - (counts[arm][c] - totals[c] * ratios[j]) ** 2
                )
                / totals[c]
                for c, n in additions.items()
            )

        empty = [j for j, k in enumerate(arms) if not assigned[k]]
        choices = empty if len(ordered) - i == len(empty) else range(3)
        arm = arms[min(choices, key=penalty)]
        assigned[arm].extend(group)
        counts[arm].update(additions)

    def panel(tasks, limit):
        pool = list(tasks)
        rng.shuffle(pool)
        target = Counter(rows[t]["category"] for t in tasks)
        chosen, current = [], Counter()
        while pool and len(chosen) < limit:
            t = max(
                pool,
                key=lambda t: (
                    target[rows[t]["category"]] * (len(chosen) + 1) / len(tasks)
                    - current[rows[t]["category"]]
                ),
            )
            chosen.append(t)
            pool.remove(t)
            current[rows[t]["category"]] += 1
        return chosen

    return dict(
        **assigned,
        tasks=rows,
        group_evidence=evidence,
        smoke_task_fallback=fallback,
        ambiguous_near_duplicates=[p for p in near if root(p[0]) != root(p[1])],
        val_active=panel(assigned["val"], val_eval_limit),
        h3_panel=panel(assigned["test"], h3_panel_size),
        shuffle_seed=shuffle_seed,
        target_ratios=ratios,
    )
