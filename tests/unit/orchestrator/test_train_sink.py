import asyncio
import uuid
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf

from prime_rl.orchestrator.filters import CensoredRolloutFilter, ZeroAdvantageFilter
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.types import Rollout


class _TrainEnvs:
    def __init__(self, env) -> None:
        self.env = env

    def get(self, name: str):
        assert name == "test"
        return self.env


class _GroupRelativeAlgorithm:
    async def finalize_rollout(self, rollout: Rollout) -> None:
        pass

    async def finalize_group(self, rollouts: list[Rollout]) -> None:
        baseline = sum(r.reward for r in rollouts) / len(rollouts)
        for rollout in rollouts:
            rollout.assign_advantages(rollout.reward - baseline)
            offset = 0
            for sample in rollout.samples:
                end = offset + len(sample.token_ids)
                sample.advantages = rollout.advantages[offset:end]
                offset = end


def _rollout(
    *,
    reward: float,
    group_id: uuid.UUID,
    task_idx: int,
    trainable: bool = True,
) -> Rollout:
    agent = None
    if not trainable:
        agent = vf.AgentInfo(
            config=vf.AgentConfig(),
            name="auxiliary",
            trainable=False,
        )
    rollout = Rollout[vf.TaskData](
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=task_idx, prompt="")),
        agent=agent,
        nodes=[
            vf.MessageNode(
                message=vf.AssistantMessage(content="x"),
                token_ids=[10, 20],
                mask=[True, True],
                logprobs=[-0.1, -0.2],
            )
        ],
        rewards={"reward": vf.Reward(score=reward)},
        is_completed=True,
        ok=True,
    )
    rollout.env_name = "test"
    rollout.group_id = group_id
    return rollout


def test_zero_advantage_group_does_not_consume_batch_slots() -> None:
    env = SimpleNamespace(
        config=SimpleNamespace(group_size=2),
        algorithm=_GroupRelativeAlgorithm(),
        sampling_args={"temperature": 1.0},
        requires_group_scoring=False,
    )
    observations = []

    def observe(*args, **kwargs):
        observations.append((args, kwargs))

    sink = TrainSink(
        config=None,
        tokenizer=None,
        train_envs=_TrainEnvs(env),
        mm_token_type_ids_mapping=None,
        batch_size=2,
        token_batch_size=None,
        pre_filters=[],
        post_filters=[ZeroAdvantageFilter(name="zero_advantage", enforce=True)],
        group_observer=observe,
    )

    dead_group_id = uuid.uuid4()
    dead = [
        _rollout(reward=1.0, group_id=dead_group_id, task_idx=0),
        _rollout(reward=1.0, group_id=dead_group_id, task_idx=0),
    ]
    assert asyncio.run(sink.add([dead[0]])) is None
    assert asyncio.run(sink.add([dead[1]])) is None
    assert sink.batch_progress() == (0, 2, "rollouts")
    assert all(r.is_filtered for r in dead)
    assert all(r.filter_results == {"zero_advantage": True} for r in dead)
    assert observations == [
        (
            ("test", 0),
            {
                "rewards": [1.0, 1.0],
                "approval_rate": None,
                "admitted": False,
                "trainable": False,
            },
        )
    ]

    live_group_id = uuid.uuid4()
    live = [
        _rollout(reward=0.0, group_id=live_group_id, task_idx=1),
        _rollout(reward=2.0, group_id=live_group_id, task_idx=1),
    ]
    assert asyncio.run(sink.add([live[0]])) is None
    batch = asyncio.run(sink.add([live[1]]))

    assert batch is not None
    assert len(batch.rollouts) == 4
    assert len(batch.samples) == 2
    assert all(not r.is_filtered and r.is_trainable for r in live)
    assert all(r.filter_results == {"zero_advantage": False} for r in live)
    assert sink.batch_progress() == (0, 2, "rollouts")
    assert observations[-1][1]["admitted"] is True
    assert observations[-1][1]["trainable"] is True


@pytest.mark.parametrize("censor_source", ["framework", "explicit_info", "metric"])
def test_censored_rollouts_are_removed_before_grpo_baseline(censor_source) -> None:
    env = SimpleNamespace(
        config=SimpleNamespace(group_size=4),
        algorithm=_GroupRelativeAlgorithm(),
        sampling_args={"temperature": 1.0},
        requires_group_scoring=False,
    )
    sink = TrainSink(
        config=None,
        tokenizer=None,
        train_envs=_TrainEnvs(env),
        mm_token_type_ids_mapping=None,
        batch_size=2,
        token_batch_size=None,
        pre_filters=[CensoredRolloutFilter(name="censored_rollout", enforce=True)],
        post_filters=[ZeroAdvantageFilter(name="zero_advantage", enforce=True)],
    )

    group_id = uuid.uuid4()
    success = _rollout(reward=1.0, group_id=group_id, task_idx=0)
    genuine_failure = _rollout(reward=0.0, group_id=group_id, task_idx=0)
    timeout = _rollout(reward=0.0, group_id=group_id, task_idx=0)
    timeout.stop_condition = "harness_timeout"
    context_limit = _rollout(reward=0.0, group_id=group_id, task_idx=0)
    context_limit.stop_condition = "context_length"
    if censor_source != "framework":
        context_limit.stop_condition = "has_final_env_response"
        context_limit.info = {"resolved_generation_truncation": {"count": 1}}
        if censor_source == "explicit_info":
            context_limit.info["infrastructure_censor"] = {"outcome_known": False, "reason": "test_timeout"}
        else:
            context_limit.metrics["censored_reward"] = 1.0

    batch = None
    for rollout in (success, genuine_failure, timeout, context_limit):
        batch = asyncio.run(sink.add([rollout])) or batch

    assert batch is not None
    assert list(batch.rollouts.effective) == [success, genuine_failure]
    assert len(batch.samples) == 2
    assert success.scalar_advantage() == 0.5
    assert genuine_failure.scalar_advantage() == -0.5
    assert not genuine_failure.is_filtered
    assert timeout.is_filtered and context_limit.is_filtered
    assert timeout.filter_results == {"censored_rollout": True}
    assert context_limit.filter_results == {"censored_rollout": True}
    assert timeout.advantages is None and context_limit.advantages is None


def test_clean_overflow_is_observed_only_with_the_batch_that_ships_it() -> None:
    env = SimpleNamespace(
        config=SimpleNamespace(group_size=2),
        algorithm=_GroupRelativeAlgorithm(),
        sampling_args={"temperature": 1.0},
        requires_group_scoring=False,
    )
    sink = TrainSink(
        config=None,
        tokenizer=None,
        train_envs=_TrainEnvs(env),
        mm_token_type_ids_mapping=None,
        batch_size=3,
        token_batch_size=None,
        pre_filters=[],
        post_filters=[],
    )

    def live_group(task_idx: int) -> list[Rollout]:
        group_id = uuid.uuid4()
        return [
            _rollout(reward=0.0, group_id=group_id, task_idx=task_idx),
            _rollout(reward=2.0, group_id=group_id, task_idx=task_idx),
        ]

    groups = [live_group(task_idx) for task_idx in range(3)]

    first_batch = None
    for rollout in [*groups[0], *groups[1]]:
        first_batch = asyncio.run(sink.add([rollout])) or first_batch
    assert first_batch is not None
    assert list(first_batch.rollouts.effective) == [*groups[0], groups[1][0]]
    assert len(first_batch.samples) == 3

    second_batch = None
    for rollout in groups[2]:
        second_batch = asyncio.run(sink.add([rollout])) or second_batch
    assert second_batch is not None
    assert list(second_batch.rollouts.effective) == [groups[1][1], *groups[2]]
    assert len(second_batch.samples) == 3

    observed = [*first_batch.rollouts.effective, *second_batch.rollouts.effective]
    assert observed == [*groups[0], *groups[1], *groups[2]]


def test_auxiliary_episode_trace_is_observed_but_not_scored_or_shipped() -> None:
    env = SimpleNamespace(
        config=SimpleNamespace(group_size=1),
        algorithm=_GroupRelativeAlgorithm(),
        sampling_args={"temperature": 1.0},
        requires_group_scoring=False,
    )
    sink = TrainSink(
        config=None,
        tokenizer=None,
        train_envs=_TrainEnvs(env),
        mm_token_type_ids_mapping=None,
        batch_size=1,
        token_batch_size=None,
        pre_filters=[],
        post_filters=[],
    )

    group_id = uuid.uuid4()
    policy = _rollout(reward=1.0, group_id=group_id, task_idx=0)
    auxiliary = _rollout(
        reward=0.0,
        group_id=group_id,
        task_idx=0,
        trainable=False,
    )

    batch = asyncio.run(sink.add([policy, auxiliary]))

    assert batch is not None
    assert list(batch.rollouts) == [auxiliary, policy]
    assert list(batch.rollouts.effective) == [policy]
    assert len(batch.samples) == 1
    assert auxiliary.samples == []
    assert auxiliary.advantages is None


def test_group_observer_receives_outcome_and_separate_admission_flags() -> None:
    env = SimpleNamespace(
        config=SimpleNamespace(group_size=2),
        algorithm=_GroupRelativeAlgorithm(),
        sampling_args={"temperature": 1.0},
        requires_group_scoring=False,
    )
    observations = []

    def observe(*args, **kwargs):
        observations.append((args, kwargs))

    sink = TrainSink(
        config=None,
        tokenizer=None,
        train_envs=_TrainEnvs(env),
        mm_token_type_ids_mapping=None,
        batch_size=2,
        token_batch_size=None,
        pre_filters=[],
        post_filters=[],
        group_observer=observe,
    )
    group_id = uuid.uuid4()
    rollouts = [
        _rollout(reward=0.0, group_id=group_id, task_idx=9),
        _rollout(reward=2.0, group_id=group_id, task_idx=9),
    ]
    rollouts[0].metrics["approved"] = 0.0
    rollouts[1].metrics["approved"] = 1.0

    assert asyncio.run(sink.add([rollouts[0]])) is None
    assert asyncio.run(sink.add([rollouts[1]])) is not None

    assert observations == [
        (
            ("test", 9),
            {
                "rewards": [0.0, 2.0],
                "approval_rate": 0.5,
                "admitted": True,
                "trainable": True,
            },
        )
    ]
