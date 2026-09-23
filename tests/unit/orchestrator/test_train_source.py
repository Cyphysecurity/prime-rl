import itertools
import json
from collections import Counter
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf

from prime_rl.orchestrator.train_source import TrainSource


def _env(
    name: str,
    num_tasks: int | None,
    *,
    ratio: float = 1.0,
    group_size: int = 8,
    shuffle_tasks: bool = True,
    adaptive_task_sampling=None,
):
    tasks = (
        (vf.Task(vf.TaskData(idx=idx, prompt=f"task {idx}")) for idx in itertools.count())
        if num_tasks is None
        else None
    )
    return SimpleNamespace(
        name=name,
        num_tasks=num_tasks,
        tasks=tasks,
        requires_group_scoring=False,
        config=SimpleNamespace(
            ratio=ratio,
            group_size=group_size,
            shuffle_tasks=shuffle_tasks,
            adaptive_task_sampling=adaptive_task_sampling,
        ),
    )


def _v1_env(name: str, task_indices: list[int]):
    tasks = [vf.Task(vf.TaskData(idx=idx, prompt=f"task {idx}")) for idx in task_indices]
    return SimpleNamespace(
        name=name,
        num_tasks=len(tasks),
        tasks=tasks,
        requires_group_scoring=False,
        config=SimpleNamespace(
            ratio=1.0,
            group_size=8,
            shuffle_tasks=True,
            adaptive_task_sampling=None,
        ),
    )


def _adaptive_config(metadata_path, *, uniform_floor: float = 0.0):
    return SimpleNamespace(
        metadata_path=metadata_path,
        uniform_floor=uniform_floor,
        min_samples_per_task=1,
        reward_variance_weight=0.45,
        nonzero_rate_weight=0.30,
        approval_rate_weight=0.15,
        staleness_weight=0.10,
    )


def _metadata_file(tmp_path, count: int):
    path = tmp_path / "task_metadata.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "task_idx": idx,
                    "task_id": f"app-task-{idx}",
                    "app": "app",
                    "difficulty": "medium",
                }
            )
            for idx in range(count)
        )
        + "\n"
    )
    return path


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


def test_v1_task_objects_survive_schedule_restore():
    source = TrainSource([_v1_env("client-side", [10, 20, 30])], seed=42)
    _take(source, 1)
    state = source.state_dict()
    expected_indices = [example["task_idx"] for example in _take(source, 2)]

    restored = TrainSource(
        [_v1_env("client-side", [10, 20, 30])],
        seed=999,
    )
    restored.load_state_dict(state)
    actual = _take(restored, 2)

    assert [example["task_idx"] for example in actual] == expected_indices
    assert all(isinstance(example["task"], vf.Task) for example in actual)


def test_finite_taskset_can_preserve_a_curriculum_order_across_epochs():
    envs = [_env("curriculum", 192, shuffle_tasks=False)]
    source = TrainSource(envs, seed=42)

    assert [row["task_idx"] for row in _take(source, 384)] == list(range(192)) * 2

    source = TrainSource(envs, seed=42)
    _take(source, 197)
    state = source.state_dict()
    expected = _take(source, 20)
    restored = TrainSource(envs, seed=999)
    restored.load_state_dict(state)

    assert _take(restored, 20) == expected
    assert expected[0]["task_idx"] == 5


def test_restore_rejects_task_shuffle_policy_drift():
    source = TrainSource([_env("nova", 5, shuffle_tasks=False)], seed=42)
    state = source.state_dict()
    changed = TrainSource([_env("nova", 5, shuffle_tasks=True)], seed=42)

    with pytest.raises(ValueError, match="task-shuffle policy changed"):
        changed.load_state_dict(state)


def test_infinite_task_cursor_survives_resume():
    envs = [_env("generated", None)]
    source = TrainSource(envs, seed=42)
    assert [example["task_idx"] for example in _take(source, 3)] == [0, 1, 2]

    restored = TrainSource([_env("generated", None)], seed=42)
    restored.load_state_dict(source.state_dict())

    assert [example["task_idx"] for example in _take(restored, 3)] == [3, 4, 5]


def test_adaptive_sampling_covers_every_task_before_repeating(tmp_path):
    metadata_path = _metadata_file(tmp_path, 12)
    source = TrainSource(
        [
            _env(
                "nova",
                12,
                shuffle_tasks=False,
                adaptive_task_sampling=_adaptive_config(metadata_path),
            )
        ],
        seed=42,
    )

    first_pass = [example["task_idx"] for example in _take(source, 12)]

    assert sorted(first_pass) == list(range(12))
    assert source.exposure_metrics()["task_sampling/nova/sampled/min_per_task"] == 1
    assert source.exposure_metrics()["task_sampling/nova/sampled/max_per_task"] == 1


def test_adaptive_feedback_prioritizes_an_informative_task(tmp_path):
    metadata_path = _metadata_file(tmp_path, 4)
    source = TrainSource(
        [
            _env(
                "nova",
                4,
                shuffle_tasks=False,
                adaptive_task_sampling=_adaptive_config(metadata_path),
            )
        ],
        seed=7,
    )
    _take(source, 4)
    source.observe_group(
        "nova",
        0,
        rewards=[0.0, 4.0],
        approval_rate=0.5,
        admitted=True,
        trainable=True,
    )
    for task_idx in (1, 2, 3):
        source.observe_group(
            "nova",
            task_idx,
            rewards=[0.0, 0.0],
            approval_rate=0.0,
            admitted=False,
            trainable=False,
        )

    counts = Counter(example["task_idx"] for example in _take(source, 200))

    assert counts[0] > max(counts[1], counts[2], counts[3])


def test_adaptive_state_round_trip_restores_feedback_and_next_draw(tmp_path):
    metadata_path = _metadata_file(tmp_path, 6)
    config = _adaptive_config(metadata_path, uniform_floor=0.2)
    envs = [_env("nova", 6, adaptive_task_sampling=config)]
    source = TrainSource(envs, seed=42)
    _take(source, 8)
    source.observe_group(
        "nova",
        3,
        rewards=[0.0, 2.0],
        approval_rate=0.5,
        admitted=True,
        trainable=True,
    )
    state = source.state_dict()
    expected = [example["task_idx"] for example in _take(source, 50)]

    restored = TrainSource(
        [_env("nova", 6, adaptive_task_sampling=_adaptive_config(metadata_path, uniform_floor=0.2))],
        seed=999,
    )
    restored.load_state_dict(state)

    assert [example["task_idx"] for example in _take(restored, 50)] == expected
    assert restored.exposure_metrics() == source.exposure_metrics()


def test_adaptive_exposure_tracks_sampled_admitted_and_trainable_separately(tmp_path):
    metadata_path = _metadata_file(tmp_path, 2)
    source = TrainSource(
        [_env("nova", 2, adaptive_task_sampling=_adaptive_config(metadata_path))],
        seed=42,
    )
    selected = _take(source, 1)[0]["task_idx"]
    source.observe_group(
        "nova",
        selected,
        rewards=[0.0, 1.0],
        approval_rate=0.5,
        admitted=True,
        trainable=False,
    )

    metrics = source.exposure_metrics()
    assert metrics["task_sampling/nova/sampled/groups"] == 1
    assert metrics["task_sampling/nova/admitted/groups"] == 1
    assert metrics["task_sampling/nova/trainable/groups"] == 0


def test_legacy_adaptive_sampling_requires_exact_metadata(tmp_path):
    with pytest.raises(ValueError, match="metadata_path"):
        TrainSource(
            [_env("nova", 2, adaptive_task_sampling=_adaptive_config(None))],
            seed=42,
        )

    metadata_path = _metadata_file(tmp_path, 1)
    with pytest.raises(ValueError, match="does not match"):
        TrainSource(
            [_env("nova", 2, adaptive_task_sampling=_adaptive_config(metadata_path))],
            seed=42,
        )
