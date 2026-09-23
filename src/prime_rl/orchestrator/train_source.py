"""TrainSource: weighted round-robin across train envs, infinite pull.

Weights are each env's configured ``ratio`` (default 1, i.e. equal weight
per env). A v1 env serves the tasks the orchestrator loaded client-side: a
finite one as a shuffled table (reshuffled on cursor exhaustion), an
infinite one (``num_tasks is None``) straight off its generator — every
pull is a fresh task and there are no epochs to shuffle. A legacy env's
dataset lives on its server, so it serves shuffled task *indices*."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any

import verifiers.v1 as vf

from prime_rl.orchestrator.envs import TrainEnvs

TRAIN_SOURCE_STATE_VERSION = 3
_LEGACY_STATE_VERSION = 2


def _config_snapshot(config: Any) -> dict[str, Any] | None:
    if config is None:
        return None
    if hasattr(config, "model_dump"):
        return config.model_dump(mode="json")
    return dict(vars(config))


def _task_metadata(task: vf.Task) -> dict[str, str]:
    data = task.data.model_dump(mode="json")
    app = data.get("app") or data.get("app_name") or data.get("repo_name")
    difficulty = data.get("difficulty")
    if not app or not difficulty:
        raise ValueError(
            "Adaptive task sampling needs 'repo_name' (or 'app') and 'difficulty' in every native task's data"
        )
    return {
        "app": str(app),
        "difficulty": str(difficulty),
        "task_id": str(data.get("task_id") or ""),
    }


def _load_legacy_metadata(path: Path, task_indices: set[int]) -> dict[int, dict[str, str]]:
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read adaptive task metadata {path}: {exc}") from exc

    metadata: dict[int, dict[str, str]] = {}
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Adaptive task metadata row {position} in {path} is not an object")
        task_idx = row.get("task_idx", position)
        if type(task_idx) is not int or task_idx in metadata:
            raise ValueError(f"Invalid or duplicate task_idx {task_idx!r} in {path}")
        app = row.get("app") or row.get("app_name") or row.get("repo_name")
        difficulty = row.get("difficulty")
        if not app or not difficulty:
            raise ValueError(f"Adaptive task metadata row {position} in {path} needs app/repo_name and difficulty")
        metadata[task_idx] = {
            "app": str(app),
            "difficulty": str(difficulty),
            "task_id": str(row.get("task_id") or ""),
        }
    if set(metadata) != task_indices:
        raise ValueError(
            f"Adaptive task metadata {path} does not match the environment task indices: "
            f"metadata={len(metadata)}, environment={len(task_indices)}"
        )
    return metadata


def _empty_task_stats() -> dict[str, int | float]:
    return {
        "sampled": 0,
        "admitted": 0,
        "trainable": 0,
        "observed": 0,
        "reward_variance_sum": 0.0,
        "nonzero_rate_sum": 0.0,
        "approval_rate_sum": 0.0,
        "last_seen": -1,
    }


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
        self.adaptive_configs: dict[str, dict[str, Any] | None] = {}
        self.task_metadata: dict[str, dict[int, dict[str, str]]] = {}
        self.task_stats: dict[str, dict[int, dict[str, int | float]]] = {}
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
            adaptive_config = getattr(env.config, "adaptive_task_sampling", None)
            adaptive_snapshot = _config_snapshot(adaptive_config)
            self.adaptive_configs[env.name] = adaptive_snapshot

            finite_rows = self.examples[env.name]
            if finite_rows is None:
                if adaptive_config is not None:
                    raise ValueError(
                        f"Adaptive task sampling requires a finite taskset; environment {env.name!r} is infinite"
                    )
                continue
            task_indices = {int(row["task_idx"]) for row in finite_rows}
            if adaptive_config is None:
                metadata = {
                    task_idx: {"app": "unknown", "difficulty": "unknown", "task_id": ""} for task_idx in task_indices
                }
            elif env.tasks is None:
                metadata_path = getattr(adaptive_config, "metadata_path", None)
                if metadata_path is None:
                    raise ValueError(f"Legacy environment {env.name!r} needs adaptive_task_sampling.metadata_path")
                metadata = _load_legacy_metadata(Path(metadata_path), task_indices)
            else:
                metadata = {int(row["task_idx"]): _task_metadata(row["task"]) for row in finite_rows}
            self.task_metadata[env.name] = metadata
            self.task_stats[env.name] = {task_idx: _empty_task_stats() for task_idx in task_indices}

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
        if self.adaptive_configs[env_name] is not None:
            example = self._adaptive_example(env_name, rows)
            stats = self.task_stats[env_name][int(example["task_idx"])]
            stats["sampled"] = int(stats["sampled"]) + 1
            stats["last_seen"] = self.num_examples_yielded
            self.num_examples_yielded += 1
            return example
        if cursor >= len(rows):
            if self.shuffle_tasks[env_name]:
                self.rng.shuffle(rows)
            cursor = 0
        example = rows[cursor]
        self.cursors[env_name] = cursor + 1
        stats = self.task_stats[env_name][int(example["task_idx"])]
        stats["sampled"] = int(stats["sampled"]) + 1
        stats["last_seen"] = self.num_examples_yielded
        self.num_examples_yielded += 1
        return example

    def _adaptive_example(self, env_name: str, rows: list[dict]) -> dict:
        config = self.adaptive_configs[env_name]
        assert config is not None
        stats_by_task = self.task_stats[env_name]
        metadata = self.task_metadata[env_name]
        minimum = int(config["min_samples_per_task"])
        underexposed = [row for row in rows if int(stats_by_task[int(row["task_idx"])]["sampled"]) < minimum]
        if underexposed:
            fewest = min(int(stats_by_task[int(row["task_idx"])]["sampled"]) for row in underexposed)
            candidates = [row for row in underexposed if int(stats_by_task[int(row["task_idx"])]["sampled"]) == fewest]
            return self.rng.choice(candidates)

        if self.rng.random() < float(config["uniform_floor"]):
            return self.rng.choice(rows)

        rows_by_stratum: dict[tuple[str, str], list[dict]] = {}
        for row in rows:
            task_idx = int(row["task_idx"])
            meta = metadata[task_idx]
            stratum = (meta["app"], meta["difficulty"])
            rows_by_stratum.setdefault(stratum, []).append(row)

        task_weights: dict[int, float] = {}
        horizon = max(len(rows), 1)
        for row in rows:
            task_idx = int(row["task_idx"])
            stats = stats_by_task[task_idx]
            observed = int(stats["observed"])
            variance = float(stats["reward_variance_sum"]) / observed if observed else 0.0
            nonzero_rate = float(stats["nonzero_rate_sum"]) / observed if observed else 0.0
            approval_rate = float(stats["approval_rate_sum"]) / observed if observed else 0.0
            age = max(self.num_examples_yielded - int(stats["last_seen"]), 0)
            staleness = min(age / horizon, 1.0)
            priority = (
                float(config["reward_variance_weight"]) * variance / (1.0 + variance)
                + float(config["nonzero_rate_weight"]) * nonzero_rate
                + float(config["approval_rate_weight"]) * approval_rate
                + float(config["staleness_weight"]) * staleness
            )
            # Keep unseen/low-signal tasks eligible on the adaptive branch too.
            priority += 1.0 / math.sqrt(1.0 + observed)
            task_weights[task_idx] = priority

        strata = list(rows_by_stratum)
        stratum_weights = []
        for stratum in strata:
            stratum_rows = rows_by_stratum[stratum]
            mean_priority = sum(task_weights[int(row["task_idx"])] for row in stratum_rows) / len(stratum_rows)
            mean_exposure = sum(int(stats_by_task[int(row["task_idx"])]["sampled"]) for row in stratum_rows) / len(
                stratum_rows
            )
            stratum_weights.append(mean_priority / math.sqrt(1.0 + mean_exposure))
        chosen_stratum = self.rng.choices(strata, weights=stratum_weights, k=1)[0]
        candidates = rows_by_stratum[chosen_stratum]
        return self.rng.choices(
            candidates,
            weights=[task_weights[int(row["task_idx"])] for row in candidates],
            k=1,
        )[0]

    def observe_group(
        self,
        env_name: str,
        task_idx: int,
        *,
        rewards: list[float] | None,
        approval_rate: float | None,
        admitted: bool,
        trainable: bool,
    ) -> None:
        """Update task feedback after a finalized group.

        Infrastructure-only groups pass ``rewards=None`` and do not influence
        reward/approval estimates. Admission and trainability remain separate
        exposure counters so refill behavior is visible.
        """
        stats_by_task = self.task_stats.get(env_name)
        if stats_by_task is None or task_idx not in stats_by_task:
            return
        stats = stats_by_task[task_idx]
        if admitted:
            stats["admitted"] = int(stats["admitted"]) + 1
        if trainable:
            stats["trainable"] = int(stats["trainable"]) + 1
        if not rewards:
            return
        mean = sum(rewards) / len(rewards)
        variance = sum((reward - mean) ** 2 for reward in rewards) / len(rewards)
        stats["observed"] = int(stats["observed"]) + 1
        stats["reward_variance_sum"] = float(stats["reward_variance_sum"]) + variance
        stats["nonzero_rate_sum"] = float(stats["nonzero_rate_sum"]) + (
            sum(reward != 0.0 for reward in rewards) / len(rewards)
        )
        stats["approval_rate_sum"] = float(stats["approval_rate_sum"]) + float(approval_rate or 0.0)

    def exposure_metrics(self) -> dict[str, float]:
        """Cumulative sampled/admitted/trainable task exposure diagnostics."""
        metrics: dict[str, float] = {}
        for env_name, stats_by_task in self.task_stats.items():
            prefix = f"task_sampling/{env_name}"
            metadata = self.task_metadata[env_name]
            for stage in ("sampled", "admitted", "trainable"):
                counts = [int(stats[stage]) for stats in stats_by_task.values()]
                metrics[f"{prefix}/{stage}/groups"] = float(sum(counts))
                metrics[f"{prefix}/{stage}/unique_tasks"] = float(sum(count > 0 for count in counts))
                metrics[f"{prefix}/{stage}/min_per_task"] = float(min(counts, default=0))
                metrics[f"{prefix}/{stage}/max_per_task"] = float(max(counts, default=0))
                by_stratum: dict[tuple[str, str], int] = {}
                for task_idx, stats in stats_by_task.items():
                    meta = metadata[task_idx]
                    key = (meta["app"], meta["difficulty"])
                    by_stratum[key] = by_stratum.get(key, 0) + int(stats[stage])
                for (app, difficulty), count in by_stratum.items():
                    safe_app = app.replace("/", "_").replace(" ", "_")
                    safe_difficulty = difficulty.replace("/", "_").replace(" ", "_")
                    metrics[f"{prefix}/{stage}/stratum/{safe_app}/{safe_difficulty}"] = float(count)
        return metrics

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
            "adaptive_configs": deepcopy(self.adaptive_configs),
            "task_metadata": deepcopy(self.task_metadata),
            "task_stats": deepcopy(self.task_stats),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore a task schedule, rejecting config or task-pool drift.

        A changed environment list, ratio, group permit cost, or finite task
        universe would make the saved cursor ambiguous. Failing loudly is safer
        than silently repeating or skipping tasks in an RL run.
        """
        if not isinstance(state, dict):
            raise ValueError("TrainSource checkpoint state must be a dictionary")
        version = state.get("version")
        if version not in {_LEGACY_STATE_VERSION, TRAIN_SOURCE_STATE_VERSION}:
            raise ValueError(
                "Unsupported TrainSource checkpoint version: "
                f"{version!r} (expected {_LEGACY_STATE_VERSION} or {TRAIN_SOURCE_STATE_VERSION})"
            )
        if version == _LEGACY_STATE_VERSION and any(config is not None for config in self.adaptive_configs.values()):
            raise ValueError(
                "TrainSource checkpoint predates adaptive task feedback; start "
                "the adaptive pilot fresh from the model checkpoint"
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
                f"TrainSource task-shuffle policy changed: checkpoint={shuffle_tasks!r}, current={self.shuffle_tasks!r}"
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
                    raise ValueError(f"TrainSource environment {env_name!r} has duplicate task indices")
                if sorted(saved_order) != sorted(rows_by_task_idx):
                    raise ValueError(
                        f"TrainSource task pool changed for environment {env_name!r}: "
                        f"checkpoint has {len(saved_order)} entries, current has {len(current_rows)}"
                    )
                if cursor > len(saved_order):
                    raise ValueError(
                        f"Invalid TrainSource cursor for {env_name!r}: {cursor} > {len(saved_order)} tasks"
                    )
                restored_examples[env_name] = [rows_by_task_idx[task_idx] for task_idx in saved_order]
            restored_cursors[env_name] = cursor

        num_examples_yielded = state.get("num_examples_yielded")
        if type(num_examples_yielded) is not int or num_examples_yielded < 0:
            raise ValueError(f"Invalid TrainSource yielded-example count: {num_examples_yielded!r}")

        restored_rng = random.Random()
        try:
            restored_rng.setstate(state.get("rng_state"))  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid TrainSource RNG state") from exc

        restored_task_stats = self.task_stats
        if version == TRAIN_SOURCE_STATE_VERSION:
            if state.get("adaptive_configs") != self.adaptive_configs:
                raise ValueError("TrainSource adaptive task-sampling config changed")
            if state.get("task_metadata") != self.task_metadata:
                raise ValueError("TrainSource adaptive task metadata changed")
            saved_task_stats = state.get("task_stats")
            if not isinstance(saved_task_stats, dict) or set(saved_task_stats) != set(self.task_stats):
                raise ValueError("Invalid TrainSource task exposure state")
            for env_name, current_stats in self.task_stats.items():
                saved_env_stats = saved_task_stats[env_name]
                if not isinstance(saved_env_stats, dict) or set(saved_env_stats) != set(current_stats):
                    raise ValueError(f"Invalid TrainSource task exposure state for {env_name!r}")
            restored_task_stats = saved_task_stats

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
        self.task_stats = restored_task_stats
