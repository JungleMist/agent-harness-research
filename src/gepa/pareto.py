from statistics import mean


def aggregate(scores):
    return tuple(map(mean, zip(*(s.search_key for s in scores), strict=True)))


class ParetoArchive:
    def __init__(self, *, require_full_panel: bool = False, expected_tasks=None):
        self.pool = {}
        self.rows = {}
        self.require_full_panel = require_full_panel
        self.expected_tasks = set(expected_tasks) if expected_tasks is not None else None

    def add(self, candidate, scores):
        row = {s.task_id: s for s in scores}
        common = {t for t, s in row.items() if s.search_key is not None}
        if self.require_full_panel:
            required = (
                self.expected_tasks
                if self.expected_tasks is not None
                else (set(next(iter(self.rows.values())).keys()) if self.rows else set(row.keys()))
            )
            if not required or common != required:
                return False
        elif self.rows:
            common &= next(iter(self.rows.values())).keys()
        if not common:
            return False
        for existing in self.rows.values():
            for task in existing.keys() - common:
                del existing[task]
        self.pool[candidate.id] = candidate
        self.rows[candidate.id] = {t: s for t, s in row.items() if t in common}
        return True

    def dominates(self, a, b):
        comparisons = [(s.search_key, self.rows[b][t].search_key) for t, s in self.rows[a].items()]
        return all(x >= y for x, y in comparisons) and any(x > y for x, y in comparisons)

    def frontier(self):
        return [a for a in self.pool if not any(self.dominates(b, a) for b in self.pool)]

    def sample(self, rng):
        front = self.frontier()
        weights = dict.fromkeys(front, 0.0)
        for task in self.rows[front[0]]:
            best = max(self.rows[c][task].search_key for c in front)
            winners = [c for c in front if self.rows[c][task].search_key == best]
            for c in winners:
                weights[c] += 1 / len(winners)
        return self.pool[rng.choices(front, weights=list(weights.values()))[0]]

    def best(self):
        def rank(c):
            return (*aggregate(self.rows[c.id].values()), -sum(map(len, c.slots.values())), -c.generation)

        return max(self.pool.values(), key=rank)
