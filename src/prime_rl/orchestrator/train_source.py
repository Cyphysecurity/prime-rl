"""TrainSource: weighted round-robin across train envs, infinite pull.

Weights are each env's configured ``ratio`` (default 1, i.e. equal weight
per env). A v1 env serves the tasks the orchestrator loaded client-side: a
finite one as a shuffled table (reshuffled on cursor exhaustion), an
infinite one (``num_tasks is None``) straight off its generator — every
pull is a fresh task and there are no epochs to shuffle. A legacy env's
dataset lives on its server, so it serves shuffled task *indices*."""

from __future__ import annotations

import random
from collections.abc import Iterator

import verifiers.v1 as vf

from prime_rl.orchestrator.envs import TrainEnvs

TRAIN_SOURCE_STATE_VERSION = 2


class TrainSource:
    """``next_example(available_permits)`` picks a weighted-RR env and
    returns its next example (or ``None`` when the env's per-call permit
    cost doesn't fit — the dispatch loop retries when permits free up).
    Returned dicts carry ``env_name`` + ``task_idx`` (+ ``task`` for v1 envs,
    whose data is shipped to the env server at dispatch)."""

    def __init__(self, train_envs: TrainEnvs, *, seed: int | None) -> None:
        self.rng = random.Random(seed)
        self.envs = list(train_envs)
        if not self.envs:
            raise ValueError("TrainSource needs at least one train env")

        # A finite env's shuffled example table; ``None`` for an infinite env,
        # whose generator (``self.iters``) is pulled per example.
        self.examples: dict[str, list[dict] | None] = {}
        self.iters: dict[str, Iterator[vf.Task]] = {}
        self.cursors: dict[str, int] = {}
        # Group-scoring envs reserve ``group_size`` permits up front;
        # per-rollout envs need 1
        self.env_costs: dict[str, int] = {}
        self.shuffle_tasks: dict[str, bool] = {}
        for env in self.envs:
            if env.tasks is None:  # legacy: sample over the index range from info()
                rows: list[dict] = [{"task_idx": i, "env_name": env.name} for i in range(env.num_tasks)]
                if env.config.shuffle_tasks:
                    self.rng.shuffle(rows)
                self.examples[env.name] = rows
            elif env.num_tasks is None:  # infinite: pull the generator per example
                self.examples[env.name] = None
                self.iters[env.name] = env.tasks
            else:
                rows = [{"task_idx": task.data.idx, "task": task, "env_name": env.name} for task in env.tasks]
                if env.config.shuffle_tasks:
                    self.rng.shuffle(rows)
                self.examples[env.name] = rows
            self.cursors[env.name] = 0
            self.env_costs[env.name] = env.config.group_size if env.requires_group_scoring else 1
            self.shuffle_tasks[env.name] = bool(env.config.shuffle_tasks)

        self.env_names = [e.name for e in self.envs]
        self.weights: list[float] = [float(e.config.ratio) for e in self.envs]
        self.num_examples_yielded = 0

    def next_example(self, available_permits: int) -> dict | None:
        env_name = self.rng.choices(self.env_names, weights=self.weights, k=1)[0]
        if self.env_costs[env_name] > available_permits:
            return None
        rows = self.examples[env_name]
        cursor = self.cursors[env_name]
        if rows is None:  # infinite env: pull the next generated task
            task = next(self.iters[env_name])
            self.cursors[env_name] = cursor + 1
            self.num_examples_yielded += 1
            return {"task_idx": task.data.idx, "task": task, "env_name": env_name}
        if cursor >= len(rows):
            if self.shuffle_tasks[env_name]:
                self.rng.shuffle(rows)
            cursor = 0
        example = rows[cursor]
        self.cursors[env_name] = cursor + 1
        self.num_examples_yielded += 1
        return example

    def state_dict(self) -> dict[str, object]:
        """Return a detached, checkpoint-safe snapshot of the task schedule.

        Persisting only :class:`~prime_rl.orchestrator.types.Progress` is not
        enough: reconstructing ``TrainSource`` on resume would replay the same
        seed-42 permutation from its beginning. The order, cursor, and RNG state
        together identify the exact next task, including across reshuffles and
        weighted multi-environment sampling.
        """
        orders = {
            env_name: None if rows is None else [int(row["task_idx"]) for row in rows]
            for env_name, rows in self.examples.items()
        }
        return {
            "version": TRAIN_SOURCE_STATE_VERSION,
            "env_names": list(self.env_names),
            "weights": list(self.weights),
            "env_costs": dict(self.env_costs),
            "shuffle_tasks": dict(self.shuffle_tasks),
            "orders": orders,
            "cursors": dict(self.cursors),
            "rng_state": self.rng.getstate(),
            "num_examples_yielded": self.num_examples_yielded,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore a task schedule, rejecting config or task-pool drift.

        A changed environment list, ratio, group permit cost, or finite task
        universe would make the saved cursor ambiguous. Failing loudly is safer
        than silently repeating or skipping tasks in an RL run.
        """
        if not isinstance(state, dict):
            raise ValueError("TrainSource checkpoint state must be a dictionary")
        if state.get("version") != TRAIN_SOURCE_STATE_VERSION:
            raise ValueError(
                "Unsupported TrainSource checkpoint version: "
                f"{state.get('version')!r} (expected {TRAIN_SOURCE_STATE_VERSION})"
            )

        env_names = state.get("env_names")
        if env_names != self.env_names:
            raise ValueError(
                f"TrainSource environment list changed: checkpoint={env_names!r}, current={self.env_names!r}"
            )

        weights = state.get("weights")
        if weights != self.weights:
            raise ValueError(
                f"TrainSource environment weights changed: checkpoint={weights!r}, current={self.weights!r}"
            )

        env_costs = state.get("env_costs")
        if env_costs != self.env_costs:
            raise ValueError(
                f"TrainSource environment permit costs changed: checkpoint={env_costs!r}, current={self.env_costs!r}"
            )

        shuffle_tasks = state.get("shuffle_tasks")
        if shuffle_tasks != self.shuffle_tasks:
            raise ValueError(
                "TrainSource task-shuffle policy changed: "
                f"checkpoint={shuffle_tasks!r}, current={self.shuffle_tasks!r}"
            )

        orders = state.get("orders")
        cursors = state.get("cursors")
        if not isinstance(orders, dict) or set(orders) != set(self.env_names):
            raise ValueError("TrainSource checkpoint orders do not match the current environments")
        if not isinstance(cursors, dict) or set(cursors) != set(self.env_names):
            raise ValueError("TrainSource checkpoint cursors do not match the current environments")

        restored_examples: dict[str, list[dict] | None] = {}
        restored_cursors: dict[str, int] = {}
        for env_name in self.env_names:
            current_rows = self.examples[env_name]
            saved_order = orders[env_name]
            cursor = cursors[env_name]
            if type(cursor) is not int or cursor < 0:
                raise ValueError(f"Invalid TrainSource cursor for {env_name!r}: {cursor!r}")

            if current_rows is None:
                if saved_order is not None:
                    raise ValueError(f"TrainSource environment {env_name!r} changed from finite to infinite")
                restored_examples[env_name] = None
            else:
                if not isinstance(saved_order, list) or any(type(task_idx) is not int for task_idx in saved_order):
                    raise ValueError(f"Invalid finite task order for TrainSource environment {env_name!r}")
                rows_by_task_idx = {int(row["task_idx"]): row for row in current_rows}
                if len(rows_by_task_idx) != len(current_rows):
                    raise ValueError(
                        f"TrainSource environment {env_name!r} has duplicate task indices"
                    )
                if sorted(saved_order) != sorted(rows_by_task_idx):
                    raise ValueError(
                        f"TrainSource task pool changed for environment {env_name!r}: "
                        f"checkpoint has {len(saved_order)} entries, current has {len(current_rows)}"
                    )
                if cursor > len(saved_order):
                    raise ValueError(
                        f"Invalid TrainSource cursor for {env_name!r}: {cursor} > {len(saved_order)} tasks"
                    )
                restored_examples[env_name] = [
                    rows_by_task_idx[task_idx] for task_idx in saved_order
                ]
            restored_cursors[env_name] = cursor

        num_examples_yielded = state.get("num_examples_yielded")
        if type(num_examples_yielded) is not int or num_examples_yielded < 0:
            raise ValueError(f"Invalid TrainSource yielded-example count: {num_examples_yielded!r}")

        restored_rng = random.Random()
        try:
            restored_rng.setstate(state.get("rng_state"))  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid TrainSource RNG state") from exc

        # Infinite v1 tasksets expose iterators rather than materialized rows.
        # Resume them by replaying exactly the number of admitted tasks. This
        # requires their load-time generator to be deterministic, the same
        # contract needed for reproducible fresh runs.
        for env_name, rows in restored_examples.items():
            if rows is None:
                for _ in range(restored_cursors[env_name]):
                    next(self.iters[env_name])

        # Mutate only after every field has validated, so a failed restore does
        # not leave a partially replaced schedule behind.
        self.examples = restored_examples
        self.cursors = restored_cursors
        self.rng = restored_rng
        self.num_examples_yielded = num_examples_yielded
