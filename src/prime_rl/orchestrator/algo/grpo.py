from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import torch

from prime_rl.configs.algorithm import GRPOAlgoConfig
from prime_rl.orchestrator.algo.base import Algorithm
from prime_rl.utils.client import StaticInferencePool

if TYPE_CHECKING:
    from prime_rl.orchestrator.types import Rollout
    from prime_rl.transport import TrainingSample
    from prime_rl.utils.client import InferencePool


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = reward minus the group mean (optionally
    length-shaped and normalized); action tokens feed the ``rl`` loss and may
    additionally feed a frozen-reference KL anchor."""

    def __init__(self, config: GRPOAlgoConfig, policy_pool: InferencePool):
        super().__init__(config, policy_pool)
        self.length_penalty = config.length_penalty
        self.advantage_normalization = config.advantage_normalization
        self.advantage_epsilon = config.advantage_epsilon
        self.advantage_max_abs = config.advantage_max_abs
        self.reference_anchor = config.reference_anchor
        self.reference_pool: StaticInferencePool | None = None

    async def setup(self) -> None:
        anchor = self.reference_anchor
        if anchor is None:
            return
        pool = await self.connect(anchor.teacher)
        if not isinstance(pool, StaticInferencePool):
            raise TypeError("GRPO reference anchor must be a static endpoint — prefill scoring needs fixed endpoints")
        self.reference_pool = pool

    async def score_rollout(self, rollout: Rollout) -> None:
        anchor = self.reference_anchor
        if anchor is None:
            return
        pool = self.reference_pool
        assert pool is not None, "reference pool not connected — Algorithm.setup() must run first"

        async def score_sample(sample: TrainingSample) -> None:
            sample.ref_logprobs = await pool.score(list(sample.token_ids))
            sample.ref_kl_weights = [anchor.weight if trainable else 0.0 for trainable in sample.mask]

        await asyncio.gather(*(score_sample(sample) for sample in rollout.samples))

    async def score_group(self, group: list[Rollout]) -> None:
        rewards = torch.tensor([rollout.reward for rollout in group], dtype=torch.float32)
        length_penalty = self.length_penalty
        if length_penalty is None:
            shaped_rewards = rewards
        else:
            output = torch.tensor([rollout.num_output_tokens for rollout in group], dtype=rewards.dtype)
            total = torch.tensor([rollout.num_total_tokens for rollout in group], dtype=rewards.dtype)
            turns = torch.tensor([rollout.num_turns for rollout in group], dtype=rewards.dtype)
            input = total - output
            penalty_frac = (
                length_penalty.num_output_tokens_weight * (output / output.max().clamp(min=1))
                + length_penalty.num_input_tokens_weight * (input / input.max().clamp(min=1))
                + length_penalty.num_turns_weight * (turns / turns.max().clamp(min=1))
            )
            penalty = rewards.mean() * penalty_frac
            shaped_rewards = rewards - penalty
        advantages = shaped_rewards - shaped_rewards.mean()
        denominator = torch.ones((), dtype=advantages.dtype)
        if self.advantage_normalization == "std":
            denominator = advantages.std(correction=0).clamp(min=self.advantage_epsilon)
        if self.advantage_max_abs is not None:
            denominator = torch.maximum(denominator, advantages.abs().max() / self.advantage_max_abs)
        advantages = advantages / denominator
        for rollout, advantage in zip(group, advantages.tolist(), strict=True):
            rollout.assign_advantages(advantage)
