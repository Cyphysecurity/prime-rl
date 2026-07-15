import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from prime_rl.orchestrator.orchestrator import Orchestrator


def test_last_allowed_batch_enters_drain_without_waiting_for_another_batch(tmp_path):
    async def run() -> None:
        orchestrator = Orchestrator.__new__(Orchestrator)
        orchestrator.config = SimpleNamespace(
            max_steps=1,
            output_dir=tmp_path,
            training_mode="rl",
        )
        orchestrator.progress = SimpleNamespace(
            step=0,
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

        orchestrator.dispatcher = SimpleNamespace(
            disable_train_scheduling=MagicMock(),
            cancel_inflight_train_rollouts=AsyncMock(return_value=3),
        )
        orchestrator.sender = SimpleNamespace(send=AsyncMock())
        orchestrator.metrics = SimpleNamespace(build=MagicMock(return_value={}))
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
        orchestrator.maybe_save_ckpt = AsyncMock(return_value=0.0)
        orchestrator.update_dispatch_gate = MagicMock()
        orchestrator.log_train_batch = MagicMock()
        orchestrator.maybe_trigger_eval = MagicMock()

        rollout = SimpleNamespace(
            model_dump=MagicMock(return_value={}),
            reward=1.0,
            advantage=0.5,
            total_tokens=4,
            group_id="group-1",
        )
        batch = SimpleNamespace(
            rollouts=[rollout],
            samples=[object()],
            metrics=SimpleNamespace(
                n_trainable=1,
                num_prefill_tokens=2,
                num_decode_tokens=2,
            ),
        )

        with (
            patch("prime_rl.orchestrator.orchestrator.save_rollouts"),
            patch("prime_rl.orchestrator.orchestrator.trim_process_memory"),
        ):
            await orchestrator.finalize_train_batch(batch)

        assert orchestrator.progress.step == 1
        assert orchestrator.draining is True
        orchestrator.dispatcher.disable_train_scheduling.assert_called_once_with()
        orchestrator.dispatcher.cancel_inflight_train_rollouts.assert_awaited_once_with()

    asyncio.run(run())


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
                match=r"admitted 1/1 train groups.*batch 6/8 rollouts.*step 1.*max_steps=2",
            ),
        ):
            await orchestrator.main_loop()

    asyncio.run(run())
