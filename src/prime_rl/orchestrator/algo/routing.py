"""Wire-field stamping for the per-token streams.

The training loss is a sum of three components — ``rl`` (importance-weighted
PG + KL), ``ce`` (masked NLL), and ``ref_kl`` (reverse KL to a reference model
as the PG signal) — each normalized by its own global member mass in the
trainer. The algorithm decides which component the action tokens feed, how
member mass is assigned, and the per-token advantages the rl component
consumes; these helpers write those streams onto the ``TrainingSample`` wire
fields at group finalization.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from prime_rl.configs.algorithm import ActionLossType
from prime_rl.transport import TrainingSample

if TYPE_CHECKING:
    from prime_rl.orchestrator.types import Rollout


def stamp_loss_routing(
    sample: TrainingSample,
    action_loss_type: ActionLossType,
    *,
    loss_weight: float = 1.0,
) -> None:
    """Stamp the algorithm's loss routing onto one sample's component weight
    streams: action tokens (the trainable completion tokens, per the loss
    mask) feed the algorithm's declared component.

    ``rl`` at weight 1 is the default and ships nothing (absent streams mean
    rl weight 1.0 on the loss mask — the hot path); any other route writes the
    configured weight on action tokens. ``ce``/``ref_kl`` also zero the rl
    stream. Streams an algorithm wrote directly (echo's observation ce
    weights) are merged, not clobbered — env-provided tokens stay out of the
    loss ``mask``, so the component an algorithm weights them into is the only
    one that trains them.
    """
    if action_loss_type == "rl" and loss_weight == 1.0:
        return

    seq_len = len(sample.token_ids)
    if action_loss_type == "rl":
        sample.rl_weights = [loss_weight if trains else 0.0 for trains in sample.mask]
        return

    sample.rl_weights = [0.0] * seq_len
    existing_weights = sample.ce_weights if action_loss_type == "ce" else sample.ref_kl_weights
    action_weights = existing_weights if existing_weights is not None else [0.0] * seq_len
    for i, trains in enumerate(sample.mask):
        if trains:
            action_weights[i] = loss_weight
    if action_loss_type == "ce":
        sample.ce_weights = action_weights
    else:
        assert action_loss_type == "ref_kl"
        sample.ref_kl_weights = action_weights


def stamp_advantages(rollout: Rollout) -> None:
    """Stamp the rollout's per-token advantage stream onto its samples' wire
    fields. The stream is full-length-N — aligned to the samples' ``token_ids``
    concatenated in order, 0.0 on non-trainable positions — and sliced across
    them. Rollouts with no credit assigned (``advantages=None``, e.g. opd/opsd)
    ship no advantage stream.
    """
    advantages = rollout.advantages
    if advantages is None:
        return
    total = sum(len(sample.token_ids) for sample in rollout.samples)
    if len(advantages) != total:
        raise ValueError(
            f"advantage stream must align with the rollout's tokens: "
            f"got {len(advantages)}, expected {total} (env '{rollout.env_name}')."
        )
    offset = 0
    for sample in rollout.samples:
        num_tokens = len(sample.token_ids)
        sample.advantages = list(advantages[offset : offset + num_tokens])
        offset += num_tokens


def stamp_loss_normalization(rollout: Rollout) -> None:
    """Stamp component-specific weights that make one rollout contribute one
    mean per active component, regardless of its token or branch count.

    Component membership is read after loss routing. A rollout with multiple
    trainable branches shares one denominator across all of those samples;
    treating each branch as a separate unit would overweight forked traces.
    """
    normalization_id = uuid.uuid4().hex
    for sample in rollout.samples:
        sample.loss_normalization_id = normalization_id

    components = (
        ("rl", "rl_weights", "rl_normalization_weights"),
        ("ce", "ce_weights", "ce_normalization_weights"),
        ("ref_kl", "ref_kl_weights", "ref_kl_normalization_weights"),
    )
    for component, weight_field, normalization_field in components:
        member_masks: list[list[bool]] = []
        for sample in rollout.samples:
            component_weights = getattr(sample, weight_field)
            if component == "rl":
                members = [
                    trainable and (component_weights is None or component_weights[idx] != 0.0)
                    for idx, trainable in enumerate(sample.mask)
                ]
            else:
                members = (
                    [False] * len(sample.token_ids)
                    if component_weights is None
                    else [weight != 0.0 for weight in component_weights]
                )
            member_masks.append(members)

        member_count = sum(sum(members) for members in member_masks)
        if member_count == 0:
            continue
        member_weight = 1.0 / member_count
        for sample, members in zip(rollout.samples, member_masks, strict=True):
            setattr(
                sample,
                normalization_field,
                [member_weight if member else 0.0 for member in members],
            )
