import itertools
from collections import Counter
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf

from prime_rl.orchestrator.train_source import TrainSource


def _env(name: str, num_tasks: int | None, *, ratio: float = 1.0, group_size: int = 8):
    tasks = (
        (
            vf.Task(vf.TaskData(idx=idx, prompt=f"task {idx}"))
            for idx in itertools.count()
        )
        if num_tasks is None
        else None
    )
    return SimpleNamespace(
        name=name,
        num_tasks=num_tasks,
        tasks=tasks,
        requires_group_scoring=False,
        config=SimpleNamespace(ratio=ratio, group_size=group_size),
    )


def _take(source: TrainSource, count: int) -> list[dict]:
    examples = [source.next_example(available_permits=8) for _ in range(count)]
    assert all(example is not None for example in examples)
    return examples  # type: ignore[return-value]


def test_state_round_trip_continues_the_exact_schedule():
    envs = [_env("first", 11, ratio=2.0), _env("second", 7)]
    source = TrainSource(envs, seed=42)
    _take(source, 9)
    state = source.state_dict()

    expected = _take(source, 40)
    restored = TrainSource(envs, seed=999)
    restored.load_state_dict(state)

    assert _take(restored, 40) == expected
    assert restored.num_examples_yielded == 49


def test_gate_resume_check_and_full_resume_cover_two_clean_task_passes():
    envs = [_env("nova", 208)]
    source = TrainSource(envs, seed=42)

    gate = _take(source, 2)
    state_after_gate = source.state_dict()
    source = TrainSource(envs, seed=42)
    source.load_state_dict(state_after_gate)
    resume_check = _take(source, 2)

    state_after_resume_check = source.state_dict()
    source = TrainSource(envs, seed=42)
    source.load_state_dict(state_after_resume_check)
    remainder = _take(source, 412)

    task_indices = [example["task_idx"] for example in gate + resume_check + remainder]
    assert not ({example["task_idx"] for example in gate} & {example["task_idx"] for example in resume_check})
    assert Counter(task_indices) == Counter({task_idx: 2 for task_idx in range(208)})
    assert len(set(task_indices[:208])) == 208
    assert len(set(task_indices[208:])) == 208


def test_restore_rejects_task_pool_drift():
    source = TrainSource([_env("nova", 208)], seed=42)
    state = source.state_dict()
    changed = TrainSource([_env("nova", 207)], seed=42)

    with pytest.raises(ValueError, match="task pool changed"):
        changed.load_state_dict(state)


def test_infinite_task_cursor_survives_resume():
    envs = [_env("generated", None)]
    source = TrainSource(envs, seed=42)
    assert [example["task_idx"] for example in _take(source, 3)] == [0, 1, 2]

    restored = TrainSource([_env("generated", None)], seed=42)
    restored.load_state_dict(source.state_dict())

    assert [example["task_idx"] for example in _take(restored, 3)] == [3, 4, 5]
