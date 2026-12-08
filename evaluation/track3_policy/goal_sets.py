"""Episode-specific target sets, shared by task adapters and offline metrics.

The feasible set is constant for an episode. Ordered sets describe the choices
allowed now, including objects reused by later stages. A task must publish its
sets; offline code must never guess task progress from the last grasp.
"""
from dataclasses import dataclass, field


@dataclass
class GoalSequence:
    feasible: frozenset
    stages: tuple
    scores: tuple
    strict: bool = True
    completed: int = 0
    violation: dict | None = None
    history: list = field(default_factory=list)

    def __post_init__(self):
        self.feasible = frozenset(self.feasible)
        self.stages = tuple(frozenset(stage) for stage in self.stages)
        self.scores = tuple(self.scores)
        if not self.feasible or not self.stages or len(self.stages) != len(self.scores):
            raise ValueError("nonempty feasible/stage sets and one score per stage required")
        if any(not stage or not stage <= self.feasible for stage in self.stages):
            raise ValueError("each stage must be a nonempty subset of feasible targets")
        if any(b < a for a, b in zip(self.scores, self.scores[1:])):
            raise ValueError("stage scores must be nondecreasing")

    @property
    def current_targets(self):
        if self.violation is not None or self.completed == len(self.stages):
            return frozenset()
        return self.stages[self.completed]

    @property
    def score(self):
        return self.scores[self.completed - 1] if self.completed else 0

    def reject(self, reason, sim_time_s, **details):
        if self.violation is None:
            self.violation = dict(reason=reason, sim_time_s=sim_time_s, **details)

    def observe(self, stage_events, sim_time_s):
        """Accept newly completed stage events, never static future states.

        The adapter supplies only real completion edges (e.g. uncovering a
        previously covered block). Multiple stage events in one sample are
        ambiguous, so a strict sequence rejects them rather than inventing an
        order. The earned prefix score is retained after a violation.
        """
        events = set(stage_events)
        if any(not isinstance(i, int) or i < 0 or i >= len(self.stages) for i in events):
            raise ValueError("invalid stage index")
        if self.violation is not None or self.completed == len(self.stages):
            return None
        future = events - set(range(self.completed))
        if self.strict and future - {self.completed}:
            self.reject("out_of_order", sim_time_s,
                        expected_stage=self.completed, observed_stages=sorted(future))
            return None
        if self.completed not in events:
            return None
        previous = self.completed
        self.completed += 1
        result = {
            "kind": "goal_transition", "sim_time_s": sim_time_s,
            "stage_index": previous + 1, "score": self.score,
            "completed_target_objects": sorted(self.stages[previous]),
            "next_target_objects": sorted(self.current_targets),
            "terminal": self.completed == len(self.stages),
        }
        self.history.append(result)
        return result

    def catalog(self):
        return {
            "schema": "task_goal_sets.v1", "feasible_target_objects": sorted(self.feasible),
            "initial_target_objects": sorted(self.stages[0]),
            "ordered_target_sets": [sorted(stage) for stage in self.stages],
            "strict_order": self.strict,
        }


def read_goal_sets(meta):
    """Validate explicitly recorded episode goals; absent goals stay unknown."""
    goals = meta.get("goal_sets")
    if goals is None:
        return None
    if goals.get("schema") != "task_goal_sets.v1":
        raise ValueError("unsupported goal-set schema")
    feasible = goals.get("feasible_target_objects")
    initial = goals.get("initial_target_objects")
    if not isinstance(feasible, list) or not feasible or not all(isinstance(x, str) for x in feasible):
        raise ValueError("invalid feasible targets")
    if not isinstance(initial, list) or not initial or not set(initial) <= set(feasible):
        raise ValueError("invalid initial targets")
    return goals


def merge_goal_catalog(rows, meta):
    catalogs = [row["goal_sets"] for row in rows if row.get("kind") == "goal_catalog"]
    if catalogs:
        if any(item != catalogs[0] for item in catalogs[1:]):
            raise ValueError("conflicting goal catalogs in one episode")
        if meta.get("goal_sets") is not None and meta["goal_sets"] != catalogs[0]:
            raise ValueError("metadata and goal catalog disagree")
        meta = dict(meta, goal_sets=catalogs[0])
    read_goal_sets(meta)
    return meta
