import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from prime_rl.orchestrator.dispatcher import RolloutDispatcher
from prime_rl.orchestrator.types import GroupState, InflightRollout, Policy


def _group(*, kind: str, rollouts: int = 8) -> GroupState:
    return GroupState(
        kind=kind,
        env_name="test-env",
        task_idx=0,
        rollouts_to_schedule=rollouts,
        target_rollouts=rollouts,
        eval_step=0 if kind == "eval" else None,
    )


def _bare_dispatcher(
    max_train_groups: int | None,
    *,
    max_train_groups_per_batch: int | None = None,
) -> tuple[RolloutDispatcher, Mock, Mock]:
    dispatcher = RolloutDispatcher.__new__(RolloutDispatcher)
    dispatcher.max_inflight = 8
    dispatcher.inflight_permits = 0
    dispatcher.max_train_groups = max_train_groups
    dispatcher.train_groups_admitted = 0
    dispatcher.max_train_groups_per_batch = max_train_groups_per_batch
    dispatcher.train_groups_admitted_this_batch = 0
    dispatcher.train_scheduling_disabled = False
    dispatcher.groups = {}
    dispatcher.inflight = {}
    dispatcher.out_q = asyncio.Queue()
    dispatcher.policy = Policy()

    env = SimpleNamespace(requires_group_scoring=False, config=SimpleNamespace(group_size=8))
    dispatcher.train_envs = SimpleNamespace(get=Mock(return_value=env))
    dispatcher.eval_envs = SimpleNamespace(get=Mock(return_value=env))

    train_next_example = Mock(return_value={"env_name": "test-env", "task_idx": 0})
    eval_next_example = Mock(return_value={"env_name": "test-env", "task_idx": 0, "eval_step": 0})
    dispatcher.train_source = SimpleNamespace(next_example=train_next_example)
    dispatcher.eval_source = SimpleNamespace(next_example=eval_next_example)

    async def schedule_group_rollout(_group_id: uuid.UUID, group: GroupState) -> bool:
        group.rollouts_to_schedule -= 1
        return True

    dispatcher.schedule_group_rollout = AsyncMock(side_effect=schedule_group_rollout)
    return dispatcher, train_next_example, eval_next_example


def test_train_group_cap_allows_every_member_of_the_admitted_group():
    dispatcher, train_next_example, _ = _bare_dispatcher(max_train_groups=1)

    async def run() -> None:
        for _ in range(8):
            assert await dispatcher.try_schedule("train")

        train_groups = [group for group in dispatcher.groups.values() if group.kind == "train"]
        assert len(train_groups) == 1
        assert train_groups[0].rollouts_to_schedule == 0
        assert dispatcher.train_groups_admitted == 1
        assert dispatcher.train_admission_exhausted

        assert not await dispatcher.try_schedule("train")

    asyncio.run(run())
    assert train_next_example.call_count == 1


def test_none_train_group_cap_keeps_fresh_group_admission_unlimited():
    dispatcher, train_next_example, _ = _bare_dispatcher(max_train_groups=None)

    async def run() -> None:
        for _ in range(9):
            assert await dispatcher.try_schedule("train")

    asyncio.run(run())
    assert sum(group.kind == "train" for group in dispatcher.groups.values()) == 2
    assert dispatcher.train_groups_admitted == 2
    assert not dispatcher.train_admission_exhausted
    assert train_next_example.call_count == 2


def test_per_batch_group_cap_resets_only_after_a_batch_ships():
    dispatcher, train_next_example, _ = _bare_dispatcher(
        max_train_groups=None,
        max_train_groups_per_batch=1,
    )

    async def run() -> None:
        for _ in range(8):
            assert await dispatcher.try_schedule("train")
        assert dispatcher.train_admission_exhausted
        assert dispatcher.train_groups_admitted_this_batch == 1
        assert not await dispatcher.try_schedule("train")

        dispatcher.groups.clear()
        dispatcher.on_train_batch_shipped()
        assert not dispatcher.train_admission_exhausted
        assert await dispatcher.try_schedule("train")

    asyncio.run(run())
    assert train_next_example.call_count == 2
    assert dispatcher.train_groups_admitted == 2
    assert dispatcher.train_groups_admitted_this_batch == 1


def test_eval_groups_do_not_consume_exhausted_train_group_budget():
    dispatcher, train_next_example, eval_next_example = _bare_dispatcher(max_train_groups=1)

    async def run() -> None:
        assert await dispatcher.try_schedule("train")
        assert dispatcher.train_admission_exhausted

        for _ in range(9):
            assert await dispatcher.try_schedule("eval")

    asyncio.run(run())
    assert dispatcher.train_groups_admitted == 1
    assert sum(group.kind == "eval" for group in dispatcher.groups.values()) == 2
    assert train_next_example.call_count == 1
    assert eval_next_example.call_count == 2


def test_train_admission_exhausted_and_drained_requires_every_train_stage_to_empty():
    dispatcher, _, _ = _bare_dispatcher(max_train_groups=1)

    assert not dispatcher.train_admission_exhausted_and_drained

    dispatcher.train_groups_admitted = 1
    group_id = uuid.uuid4()
    dispatcher.groups[group_id] = _group(kind="train", rollouts=0)
    assert not dispatcher.train_admission_exhausted_and_drained

    dispatcher.groups.clear()
    dispatcher.inflight[object()] = InflightRollout(
        kind="train",
        env_name="test-env",
        group_id=group_id,
        policy_version=0,
        rollout_count=1,
    )
    assert not dispatcher.train_admission_exhausted_and_drained

    dispatcher.inflight.clear()
    dispatcher.out_q.put_nowait(object())
    assert not dispatcher.train_admission_exhausted_and_drained

    dispatcher.out_q.get_nowait()
    assert dispatcher.train_admission_exhausted_and_drained
