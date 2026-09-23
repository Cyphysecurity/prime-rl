"""TrainSink: three-level rollout sink for the training side.

1. ``process_rollout`` — eager per-rollout tokenization (overlaps with
   dispatcher producing more rollouts), then the env algorithm's
   ``finalize_rollout`` (rollout-local scoring + any reference I/O). Errored
   censored, and untrainable rollouts skip this.
2. ``process_group`` — removes errored, censored, and untrainable traces,
   hands the scoreable survivors to the env algorithm's ``finalize_group``
   (advantages + per-sample wire stamping), runs both ordinary filter passes,
   and admits only effective rollouts to the batch.
3. ``process_batch`` — assembles the trainer-bound ``TrainingSample`` list.
   Returns a ``TrainBatch``.

``add()`` takes one episode (``list[Rollout]``) and returns
``TrainBatch | None``; group accounting counts episodes, never loose traces.
I/O concerns (ship to trainer, save_rollouts, monitor.log) live on the
orchestrator.
"""

from __future__ import annotations

import asyncio
import uuid
from collections import defaultdict
from collections.abc import Callable

from prime_rl.configs.orchestrator import OrchestratorConfig
from prime_rl.orchestrator.envs import TrainEnvs
from prime_rl.orchestrator.filters import RolloutFilter, apply_filters
from prime_rl.orchestrator.metrics import TrainRollouts
from prime_rl.orchestrator.trajectories import trace_to_samples
from prime_rl.orchestrator.types import Rollout, TrainBatch
from prime_rl.transport import TrainingSample
from prime_rl.utils.logger import get_logger


def payload_tokens(rollout: Rollout) -> int:
    """Token cost of the rollout's trainer-bound payload — the samples built by
    ``process_rollout``. This is what actually ships: forked traces can drop
    branches with no trainable tokens, so ``Trace.num_total_tokens`` (which sums
    over all branches) may overcount. For linear traces the two agree.

    Zero-payload rollouts (no trainable samples at all) fall back to the trace
    total so they still advance token batching — a degenerate all-zero-payload
    stream then ships empty batches and trips the orchestrator's
    consecutive-empty-batch abort instead of stalling the readiness check."""
    return sum(len(sample.token_ids) for sample in rollout.samples) or rollout.num_total_tokens


class TrainSink:
    """Three-level train sink. Constructed once, fed via ``add(rollout)``."""

    def __init__(
        self,
        config: OrchestratorConfig,
        *,
        tokenizer,
        train_envs: TrainEnvs,
        mm_token_type_ids_mapping: dict[int, int] | None,
        batch_size: int | None,
        token_batch_size: int | None,
        pre_filters: list[RolloutFilter],
        post_filters: list[RolloutFilter],
        group_observer: Callable[..., None] | None = None,
    ) -> None:
        assert (batch_size is None) != (token_batch_size is None), (
            "Exactly one of batch_size / token_batch_size must be set"
        )
        self.config = config
        self.tokenizer = tokenizer
        self.train_envs = train_envs
        self.mm_token_type_ids_mapping = mm_token_type_ids_mapping
        self.batch_size = batch_size
        self.token_batch_size = token_batch_size
        # Resource-truncation filters must run before group-relative scoring:
        # excluding a censored rollout only after ``finalize_group`` would
        # leave its placeholder reward in the GRPO baseline. Other pre-batch
        # filters still run after advantages exist.
        self.pre_group_filters = [filt for filt in pre_filters if getattr(filt, "before_group_scoring", False)]
        self.pre_filters = [filt for filt in pre_filters if not getattr(filt, "before_group_scoring", False)]
        self.post_filters = post_filters
        self.group_observer = group_observer

        # Errored/filtered/untrainable observations waiting to accompany the
        # next real shipment. Clean survivors live in ``pending_batch`` and
        # enter the observation window only when their samples actually ship.
        self.pending_observations: TrainRollouts = TrainRollouts()
        # Keyed by the dispatcher's group UUID. ``(env_name, task_idx)``
        # isn't unique — the same task can be re-sampled while an
        # earlier group is still in flight
        self.pending_groups: dict[uuid.UUID, list[Rollout]] = defaultdict(list)
        # Episodes arrived per group — the finalization count (an episode may
        # add several traces to ``pending_groups`` but counts once here).
        self.pending_group_episodes: dict[uuid.UUID, int] = defaultdict(int)
        self.pending_batch: list[Rollout] = []
        # Running payload-token total of ``pending_batch`` (token-batched
        # runs), kept in sync on append/pop so the readiness check never
        # re-sums per arrival.
        self.pending_tokens: int = 0

        # Reset by the orchestrator after each ship via ``reset_pre_filter_stats``
        self.pre_filter_seen = 0
        self.pre_filter_dropped = 0
        self.pre_filter_dropped_by_name: dict[str, int] = {}

    def group_size_for(self, env_name: str) -> int:
        return self.train_envs.get(env_name).config.group_size

    def batch_progress(self) -> tuple[int, int, str]:
        """``(current, target, unit)`` for the train batch — counts only
        ``pending_batch`` (survivors of finalized groups, queued for the
        trainer), so it's an honest 0→target fill. Partial-group arrivals are
        reported separately by ``buffered_count()``."""
        if self.batch_size is not None:
            return len(self.pending_batch), self.batch_size, "rollouts"
        assert self.token_batch_size is not None
        return self.pending_tokens, self.token_batch_size, "tokens"

    def buffered_count(self) -> int:
        """Episodes that have arrived but sit in not-yet-complete groups
        (non-group-scoring envs) — buffered in the sink ahead of the batch."""
        return sum(
            self.pending_group_episodes.get(group_id, 0)
            for group_id, rollouts in self.pending_groups.items()
            if rollouts and not self.train_envs.get(rollouts[0].env_name).requires_group_scoring
        )

    def pending_batch_by_env(self) -> dict[str, int]:
        """Per-env breakdown of ``batch_progress()`` (``pending_batch`` only);
        values sum to the aggregate."""
        counts: dict[str, int] = defaultdict(int)
        for r in self.pending_batch:
            counts[r.env_name] += 1
        return dict(counts)

    async def add(self, episode: list[Rollout]) -> TrainBatch | None:
        """Process one episode arrival; finalize the group on the
        ``group_size``-th episode; return a ``TrainBatch`` if the finalization
        pushed (or left) the batch over its threshold. Arrivals into
        still-incomplete groups never ship a batch."""
        group_id = episode[0].group_id
        env_name = episode[0].env_name
        for rollout in episode:
            await self.process_rollout(rollout)
        self.pending_groups[group_id].extend(episode)
        self.pending_group_episodes[group_id] += 1
        if self.pending_group_episodes[group_id] < self.group_size_for(env_name):
            return None
        await self.process_group(group_id)
        # ``pending_batch`` only grows on group finalization, so readiness is
        # only re-checked here — the window of a shipped batch then always
        # contains at least the group that finalized it.
        ready = (
            len(self.pending_batch) >= self.batch_size
            if self.batch_size is not None
            else self.pending_tokens >= (self.token_batch_size or 0)
        )
        if ready:
            return self.process_batch()
        return None

    async def process_rollout(self, rollout: Rollout) -> None:
        """Build training samples from the rollout's Trace (one per branch), walking the
        message graph. Training is renderer-only across all modes (RL/OPD student, SFT teacher),
        so every node already carries its tokens. Errored rollouts are dropped at the group
        level, pre-score censoring is repeated there to annotate the trace, and
        untrainable auxiliary traces never become training data."""
        if (
            rollout.has_error
            or not rollout.agent.trainable
            or any(filt.enforce and filt.check(rollout).detected for filt in self.pre_group_filters)
        ):
            return
        samples = await asyncio.to_thread(
            trace_to_samples,
            rollout,
            env_name=rollout.env_name,
            mm_token_type_ids_mapping=self.mm_token_type_ids_mapping,
        )
        rollout.samples = samples or []
        # Arrival phase: rollout-local scoring (raw reward, echo observation
        # weighting, opd/opsd reference logprobs) runs as soon as the rollout is
        # tokenized — before its group is complete.
        await self.train_envs.get(rollout.env_name).algorithm.finalize_rollout(rollout)

    async def process_group(self, group_id: uuid.UUID) -> None:
        """Finalize one GRPO group: drop errored/censored/untrainable traces
        (the whole group when ``requires_group_scoring`` and an outcome is
        missing), assign advantages, run filters, and append effective
        survivors to ``pending_batch``."""
        group = self.pending_groups.pop(group_id, [])
        self.pending_group_episodes.pop(group_id, None)
        if not group:
            return
        env_name = group[0].env_name
        task_idx = group[0].task.data.idx
        non_errored = [r for r in group if not r.has_error]
        num_errored = len(group) - len(non_errored)

        # Censored rollouts (timeouts, context/length limits) carry no known
        # behavioral outcome. Detect and remove them before GRPO computes its
        # group mean; filtering them afterward would still make their
        # placeholder reward alter every completed rollout's advantage.
        if self.pre_group_filters:
            apply_filters(self.pre_group_filters, non_errored)
        censored = [r for r in non_errored if r.is_filtered]
        untrainable = [r for r in non_errored if not r.is_filtered and not r.agent.trainable]
        scored_survivors = [r for r in non_errored if not r.is_filtered and r.agent.trainable]

        # Filter admission metrics describe policy traces only. Auxiliary
        # traces are observations, not candidates for the trainer.
        for r in (*censored, *scored_survivors):
            if not r.agent.trainable:
                continue
            self.pre_filter_seen += 1
        filtered_by_name: dict[str, int] = {}
        for r in censored:
            if not r.agent.trainable:
                continue
            self.pre_filter_dropped += 1
            for name, hit in r.filter_results.items():
                if hit:
                    self.pre_filter_dropped_by_name[name] = self.pre_filter_dropped_by_name.get(name, 0) + 1
                    filtered_by_name[name] = filtered_by_name.get(name, 0) + 1

        # Group-scoring envs: any missing/unknown member makes every survivor's
        # relative reward unsafe, so retain the observations but drop the group.
        env = self.train_envs.get(env_name)
        if (num_errored > 0 or censored) and env.requires_group_scoring:
            self.pending_observations.rollouts.extend(group)
            self._observe_group(
                env_name,
                task_idx,
                rewards=None,
                scored_rollouts=[],
                admitted=False,
                trainable=False,
            )
            get_logger().debug(
                f"Finished group | env={env_name} task_idx={task_idx} | "
                f"rollouts={len(group)} (errored={num_errored}, censored={len(censored)}) | "
                "dropped: group-scored partial"
            )
            return
        if num_errored:
            self.pending_observations.rollouts.extend(r for r in group if r.has_error)
        self.pending_observations.rollouts.extend(censored)
        self.pending_observations.rollouts.extend(untrainable)

        if not scored_survivors:
            self._observe_group(
                env_name,
                task_idx,
                rewards=None,
                scored_rollouts=[],
                admitted=False,
                trainable=False,
            )
            get_logger().debug(
                f"Finished group | env={env_name} task_idx={task_idx} | "
                f"rollouts={len(group)} (errored={num_errored}, censored={len(censored)}, "
                f"untrainable={len(untrainable)}) | "
                "dropped: no scoreable rollouts"
            )
            return

        # Advantages + per-sample wire stamping (advantage stream, loss
        # routing) are the algorithm's job (finalize_group); the sink only
        # owns the grouping mechanics.
        await env.algorithm.finalize_group(scored_survivors)

        # The env has a single sampling temperature; fan it out per token
        # (context tokens are masked out, so their temperature is don't-care).
        temperature = env.sampling_args["temperature"]
        for r in scored_survivors:
            for sample in r.samples:
                sample.temperatures = [temperature] * len(sample.token_ids)

        if self.pre_filters:
            early_results = {id(r): dict(r.filter_results) for r in scored_survivors}
            apply_filters(self.pre_filters, scored_survivors)
            for r in scored_survivors:
                r.filter_results = early_results[id(r)] | r.filter_results
        num_filtered = len(censored)
        candidates: list[Rollout] = []
        for r in scored_survivors:
            if r.is_filtered:
                self.pending_observations.append(r)
                self.pre_filter_dropped += 1
                num_filtered += 1
                for name, hit in r.filter_results.items():
                    if hit:
                        self.pre_filter_dropped_by_name[name] = self.pre_filter_dropped_by_name.get(name, 0) + 1
                        filtered_by_name[name] = filtered_by_name.get(name, 0) + 1
                continue
            # Reset annotations so the post-filter pass starts clean.
            r.filter_results = {}
            r.is_filtered = False
            candidates.append(r)

        # Post filters need group-level advantages, but not a completed train
        # batch. Apply them before admission so enforced matches do not consume
        # rollout slots or token budget. Running the whole pass here preserves
        # monitoring detections on rollouts rejected by another filter.
        if self.post_filters:
            apply_filters(self.post_filters, candidates)
        admitted_rollouts: list[Rollout] = []
        for r in candidates:
            if r.is_filtered:
                self.pending_observations.append(r)
                num_filtered += 1
                for name, hit in r.filter_results.items():
                    if hit:
                        filtered_by_name[name] = filtered_by_name.get(name, 0) + 1
                continue
            admitted_rollouts.append(r)
            self.pending_batch.append(r)
            if self.token_batch_size is not None:
                self.pending_tokens += payload_tokens(r)

        self._observe_group(
            env_name,
            task_idx,
            rewards=[float(r.reward) for r in scored_survivors],
            scored_rollouts=scored_survivors,
            admitted=bool(admitted_rollouts),
            trainable=any(r.is_trainable for r in admitted_rollouts),
        )

        # Per-group summary. One line per finalized group; per-filter
        # detection breakdown lives at debug level in ``apply_filters``
        rewards = [r.reward for r in scored_survivors]
        avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
        filter_str = ", ".join(f"{n}={c}" for n, c in filtered_by_name.items()) if filtered_by_name else "—"
        get_logger().debug(
            f"Finished group | env={env_name} task_idx={task_idx} | "
            f"rollouts={len(group)} (errored={num_errored}, censored={len(censored)}, "
            f"untrainable={len(untrainable)}, filtered={num_filtered}) | "
            f"reward={avg_reward:.4f} | filters: {filter_str}"
        )

    def _observe_group(
        self,
        env_name: str,
        task_idx: int,
        *,
        rewards: list[float] | None,
        scored_rollouts: list[Rollout],
        admitted: bool,
        trainable: bool,
    ) -> None:
        if self.group_observer is None:
            return
        approvals = [float(r.metrics["approved"]) for r in scored_rollouts if "approved" in r.metrics]
        approval_rate = sum(approvals) / len(approvals) if approvals else None
        self.group_observer(
            env_name,
            task_idx,
            rewards=rewards,
            approval_rate=approval_rate,
            admitted=admitted,
            trainable=trainable,
        )

    def process_batch(self) -> TrainBatch:
        """Pop a cohort off ``pending_batch`` (by rollout count when
        ``batch_size`` is set, by token count when ``token_batch_size`` is
        set) and assemble the trainer-bound ``TrainingSample`` list. Overflow
        stays for the next batch. All admitted rollouts already passed the
        post-filter pass during group finalization."""
        if self.batch_size is not None:
            cohort = self.pending_batch[: self.batch_size]
            self.pending_batch = self.pending_batch[self.batch_size :]
        else:
            assert self.token_batch_size is not None
            cut = 0
            running = 0
            for i, r in enumerate(self.pending_batch):
                running += payload_tokens(r)
                cut = i + 1
                if running >= self.token_batch_size:
                    break
            cohort = self.pending_batch[:cut]
            self.pending_batch = self.pending_batch[cut:]
            self.pending_tokens -= running

        # Samples are pre-built by ``process_rollout``; ``process_group`` already stamped the
        # advantage stream and loss routing on each sample and admitted only filter survivors.
        samples: list[TrainingSample] = [sample for r in cohort for sample in r.samples]

        # The observation window contains dropped observations accumulated
        # since the prior shipment plus exactly this clean cohort. Clean
        # overflow remains in ``pending_batch`` for the step where it ships.
        rollouts = TrainRollouts([*self.pending_observations, *cohort])
        if samples:
            self.pending_observations = TrainRollouts()
        else:
            # The orchestrator does not persist/log an empty shipment, so keep
            # its cohort visible for the next non-empty batch.
            self.pending_observations.rollouts.extend(cohort)
        return TrainBatch(rollouts=rollouts, samples=samples)

    def reset_pre_filter_stats(self) -> None:
        self.pre_filter_seen = 0
        self.pre_filter_dropped = 0
        self.pre_filter_dropped_by_name.clear()
