import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from prime_rl.orchestrator.orchestrator import Orchestrator
from prime_rl.orchestrator.watcher import WeightWatcher
from prime_rl.utils.pathing import get_broadcast_dir


class _RolloutPool(list):
    def __init__(self, rollouts):
        super().__init__(rollouts)
        self.metrics = SimpleNamespace(
            to_wandb=MagicMock(return_value={}),
            zero_advantage_group_diagnostics=MagicMock(return_value=[]),
        )

    @property
    def effective(self):
        return self

    @property
    def rollouts(self):
        return list(self)

    def by_env(self):
        return {}


@pytest.mark.parametrize(
    ("step", "max_steps", "should_drain"),
    [
        (1, 1, True),
        (1, 2, False),
        (9, 10, False),
        (10, 10, True),
        (19, 20, False),
        (20, 20, True),
        (50, 51, False),
        (51, 51, True),
        (1, None, False),
    ],
)
def test_drain_starts_after_shipping_the_last_allowed_batch(tmp_path, step, max_steps, should_drain):
    async def run() -> None:
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.config = SimpleNamespace(
            max_steps=max_steps,
            output_dir=tmp_path,
            training_mode="rl",
            bench=True,
        )
        orchestrator.progress = SimpleNamespace(
            step=step,
            total_tokens=0,
            total_samples=0,
            total_problems=0,
        )
        orchestrator.last_batch_at = time.perf_counter()
        orchestrator.draining = False
        orchestrator.consecutive_empty_batches = 0
        orchestrator.ckpt_manager = None
        orchestrator.teacher_inference = None
        orchestrator.usage_reporter = None
        orchestrator.heart = None
        orchestrator.wait_for_policy_time = 0.0

        orchestrator.dispatcher = SimpleNamespace(
            on_train_batch_shipped=MagicMock(),
            disable_train_scheduling=MagicMock(),
            cancel_inflight_train_rollouts=AsyncMock(return_value=3),
        )
        orchestrator.sender = SimpleNamespace(send=AsyncMock())
        orchestrator.monitor = SimpleNamespace(
            log=MagicMock(),
            log_samples=MagicMock(),
            log_distributions=MagicMock(),
        )
        orchestrator.train_sink = SimpleNamespace(
            pre_filter_seen=0,
            pre_filter_dropped=0,
            pre_filter_dropped_by_name={},
            reset_pre_filter_stats=MagicMock(),
        )
        orchestrator.train_source = SimpleNamespace(exposure_metrics=MagicMock(return_value={}))
        orchestrator.maybe_save_ckpt = AsyncMock(return_value=0.0)
        orchestrator.update_dispatch_gate = MagicMock()
        orchestrator.log_train_batch = MagicMock()
        orchestrator.maybe_trigger_eval = MagicMock()
        orchestrator.train_envs = SimpleNamespace(
            get=MagicMock(return_value=SimpleNamespace(sampler=SimpleNamespace(samples_from_live_policy=False)))
        )

        rollout = SimpleNamespace(
            is_trainable=True,
            trainable=True,
            to_record=MagicMock(return_value={}),
            reward=1.0,
            scalar_advantage=MagicMock(return_value=0.5),
            num_total_tokens=4,
            num_input_tokens=2,
            num_output_tokens=2,
            group_id="group-1",
            env_name="test",
            policy_version=0,
            off_policy_steps=0,
        )
        batch = SimpleNamespace(
            rollouts=_RolloutPool([rollout]),
            samples=[
                SimpleNamespace(
                    mask=[False, True, True, True],
                    advantages=[0.0, 0.0, 0.5, -0.5],
                    rl_weights=None,
                )
            ],
        )

        with (
            patch("prime_rl.orchestrator.orchestrator.save_rollouts"),
            patch("prime_rl.orchestrator.orchestrator.trim_process_memory"),
        ):
            await orchestrator.finalize_train_batch(batch)

        assert orchestrator.progress.step == step + 1
        assert orchestrator.sender.send.await_args.args[0].step == step
        assert orchestrator.draining is should_drain
        orchestrator.dispatcher.on_train_batch_shipped.assert_called_once_with()
        if should_drain:
            orchestrator.dispatcher.disable_train_scheduling.assert_called_once_with()
            orchestrator.dispatcher.cancel_inflight_train_rollouts.assert_awaited_once_with()
        else:
            orchestrator.dispatcher.disable_train_scheduling.assert_not_called()
            orchestrator.dispatcher.cancel_inflight_train_rollouts.assert_not_awaited()
        logged_metrics = orchestrator.monitor.log.call_args.args[0]
        assert logged_metrics["batch/rl_advantage_tokens"] == 3.0
        assert logged_metrics["batch/zero_advantage_tokens"] == 1.0
        assert logged_metrics["batch/zero_advantage_token_rate"] == pytest.approx(1 / 3)

    asyncio.run(run())


def test_policy_update_waits_for_active_synchronized_eval():
    async def run() -> None:
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.config = SimpleNamespace(
            eval=SimpleNamespace(trigger_on_policy_update=True),
            max_steps=20,
        )
        orchestrator.policy = SimpleNamespace(version=5)
        orchestrator.policy_eval_pending = {("canary", 5)}
        orchestrator.policy_eval_completed = asyncio.Event()
        orchestrator.model_express = None
        orchestrator.version_advanced = asyncio.Event()

        pending_update = asyncio.create_task(orchestrator.on_version_pending(6))
        await asyncio.sleep(0)
        assert not pending_update.done()

        orchestrator.mark_policy_eval_complete("canary", 5)
        await asyncio.wait_for(pending_update, timeout=1)
        assert orchestrator.policy_eval_completed.is_set()
        assert orchestrator.version_advanced.is_set()

    asyncio.run(run())


def test_final_live_policy_forces_eval_and_keeps_drain_open():
    async def run() -> None:
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.config = SimpleNamespace(
            eval=SimpleNamespace(trigger_on_policy_update=True),
            max_steps=1,
        )
        orchestrator.policy = SimpleNamespace(version=0)
        orchestrator.policy_eval_pending = set()
        orchestrator.policy_eval_completed = asyncio.Event()
        orchestrator.policy_eval_completed.set()
        orchestrator.model_express = None
        orchestrator.update_dispatch_gate = MagicMock()

        def trigger_final(step, *, force=False):
            assert (step, force) == (1, True)
            orchestrator.policy_eval_pending = {("canary", step)}
            orchestrator.policy_eval_completed.clear()

        orchestrator.maybe_trigger_eval = MagicMock(side_effect=trigger_final)

        assert orchestrator.waiting_for_final_policy_eval is True
        orchestrator.policy.version = 1
        await orchestrator.on_new_version(1)

        orchestrator.update_dispatch_gate.assert_called_once_with()
        orchestrator.maybe_trigger_eval.assert_called_once_with(1, force=True)
        assert orchestrator.waiting_for_final_policy_eval is True
        orchestrator.mark_policy_eval_complete("canary", 1)
        assert orchestrator.waiting_for_final_policy_eval is False

    asyncio.run(run())


def test_synchronized_eval_rejects_policy_version_mismatch():
    async def run() -> None:
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.config = SimpleNamespace(
            eval=SimpleNamespace(trigger_on_policy_update=True),
        )
        batch = SimpleNamespace(
            env_name="canary",
            step=5,
            rollouts=[SimpleNamespace(policy_version=4)],
        )

        with pytest.raises(RuntimeError, match=r"expected only policy v5, got \[4\]"):
            await orchestrator.finalize_eval_batch(batch)

    asyncio.run(run())


def test_synchronized_watcher_does_not_skip_stable_policy_versions(tmp_path):
    config = SimpleNamespace(
        output_dir=tmp_path,
        eval=SimpleNamespace(trigger_on_policy_update=True),
    )
    policy = SimpleNamespace(version=4)
    watcher = WeightWatcher(
        config,
        policy=policy,
        inference=SimpleNamespace(),
        observers=[],
        lora_name=None,
        ckpt_step=4,
    )
    for step in (5, 6):
        step_dir = get_broadcast_dir(tmp_path) / f"step_{step}"
        step_dir.mkdir(parents=True)
        (step_dir / "STABLE").touch()

    assert watcher.compute_next_ckpt_step() == 5
    watcher.ckpt_step = 5
    policy.version = 5
    assert watcher.compute_next_ckpt_step() == 6


def test_main_loop_raises_when_train_group_budget_drains_before_batch():
    async def run() -> None:
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.stopped = asyncio.Event()
        orchestrator.draining = False
        orchestrator.progress = SimpleNamespace(step=1)
        orchestrator.config = SimpleNamespace(max_steps=2)
        orchestrator.dispatcher = SimpleNamespace(
            is_idle=False,
            out_q=asyncio.Queue(),
            train_admission_exhausted_and_drained=True,
            train_groups_admitted=1,
            max_train_groups=1,
            train_groups_admitted_this_batch=1,
            max_train_groups_per_batch=None,
        )
        orchestrator.train_sink = SimpleNamespace(
            batch_progress=MagicMock(return_value=(6, 8, "rollouts")),
        )

        async def timeout_once(awaitable, *, timeout):
            del timeout
            awaitable.close()
            orchestrator.stopped.set()
            raise asyncio.TimeoutError

        with (
            patch("prime_rl.orchestrator.orchestrator.asyncio.wait_for", new=timeout_once),
            pytest.raises(
                RuntimeError,
                match=r"lifetime groups=1/1.*current-batch groups=1/unlimited.*"
                r"batch 6/8 rollouts.*step 1.*max_steps=2",
            ),
        ):
            await orchestrator.main_loop()

    asyncio.run(run())
