"""CPU checks of token eligibility and the policy-gradient objective."""

from functools import partial

import pytest
import torch

from prime_rl.configs.trainer import DefaultLossConfig, IPOLossConfig
from prime_rl.trainer.rl.loss import (
    LossInputs,
    ce_loss_fn,
    compute_loss,
    default_loss_fn,
    ipo_loss_fn,
    ref_kl_loss_fn,
)


@pytest.fixture(params=["default", "ipo", "reference", "ce"])
def loss_fn(request):
    return {
        "default": partial(default_loss_fn, loss_config=DefaultLossConfig()),
        "ipo": partial(ipo_loss_fn, loss_config=IPOLossConfig()),
        "reference": ref_kl_loss_fn,
        "ce": ce_loss_fn,
    }[request.param]


def _inputs(trainer, inference, advantages, mask, weights=None):
    return LossInputs(
        trainer_logprobs=torch.tensor(trainer, dtype=torch.float32, requires_grad=True),
        inference_logprobs=torch.tensor(inference, dtype=torch.float32),
        ref_logprobs=torch.full((len(trainer),), -0.5),
        advantages=torch.tensor(advantages, dtype=torch.float32),
        loss_mask=torch.tensor(mask, dtype=torch.bool),
        loss_weights=torch.tensor(weights, dtype=torch.float32) if weights is not None else None,
    )


@pytest.mark.parametrize("excluded", ["extreme_ratio", "sentinel", "nan", "nan_weight"])
def test_excluded_tokens_do_not_change_loss_or_gradients(loss_fn, excluded):
    baseline = _inputs([-1.0], [-1.0], [1.0], [True], [1.0])
    expected = loss_fn(baseline).loss
    expected.backward()
    trainer, inference, weight = {
        "extreme_ratio": (-1.0, -1000.0, 1.0),
        "sentinel": (float("-inf"), float("-inf"), 1.0),
        "nan": (float("nan"), float("nan"), 1.0),
        "nan_weight": (-1.0, -1.0, float("nan")),
    }[excluded]
    inputs = _inputs([-1.0, trainer], [-1.0, inference], [1.0, 1.0], [True, False], [1.0, weight])
    actual = loss_fn(inputs).loss
    actual.backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(inputs.trainer_logprobs.grad[:1], baseline.trainer_logprobs.grad)
    assert inputs.trainer_logprobs.grad[1].item() == 0.0


@pytest.mark.parametrize("kind", ["default", "ipo"])
@pytest.mark.parametrize("advantage", [0.0, 1.0])
@pytest.mark.parametrize("kl_tau", [0.0, 0.001])
def test_zero_or_dropped_policy_signal_cannot_overflow(kind, advantage, kl_tau):
    inputs = _inputs([-1.0], [-1000.0], [advantage], [True])
    fn, config = (default_loss_fn, DefaultLossConfig) if kind == "default" else (ipo_loss_fn, IPOLossConfig)
    output = fn(inputs, config(kl_tau=kl_tau))
    output.loss.backward()
    torch.testing.assert_close(output.loss, torch.tensor(kl_tau * 999.0**2))
    torch.testing.assert_close(inputs.trainer_logprobs.grad, torch.tensor([2 * kl_tau * 999.0]))


def test_zero_reference_signal_cannot_overflow_policy_term():
    inputs = _inputs([-0.5], [-1000.0], [1.0], [True])
    output = ref_kl_loss_fn(inputs)
    output.loss.backward()
    torch.testing.assert_close(output.loss, torch.tensor(0.001 * 999.5**2))
    torch.testing.assert_close(inputs.trainer_logprobs.grad, torch.tensor([0.002 * 999.5]))


def test_dppo_loss_and_gradient_match_the_declared_formula():
    trainer = torch.tensor([-1.0, -1.0, -3.0, -3.0, -2.0, -2.0], dtype=torch.float64, requires_grad=True)
    inference = torch.tensor([-1.0, -3.0, -1.0, -1.0, -3.0, -2.0], dtype=torch.float64)
    advantages = torch.tensor([1.0, 1.0, -1.0, 1.0, -1.0, 0.0], dtype=torch.float64)
    weights = torch.tensor([1.0, 0.5, 1.0, 2.0, 0.25, 1.0], dtype=torch.float64)
    mask = torch.tensor([True, True, True, True, True, False])
    inputs = LossInputs(trainer, inference, None, advantages, mask, weights)
    output = default_loss_fn(inputs, DefaultLossConfig())
    output.loss.backward()
    # The second positive and third negative exceed their directional regions.
    kept = torch.tensor([True, False, False, True, True, False])
    difference = trainer.detach() - inference
    pg = torch.where(kept, advantages * difference.exp(), 0.0)
    expected_loss = ((-pg + 0.001 * difference.square()) * weights)[mask].sum()
    expected_gradient = torch.where(mask, (-pg + 0.002 * difference) * weights, 0.0)
    torch.testing.assert_close(output.loss, expected_loss)
    torch.testing.assert_close(trainer.grad, expected_gradient)


@pytest.mark.parametrize("explicit_weights", [False, True])
def test_empty_components_ignore_nonfinite_unused_inputs(explicit_weights):
    inputs = _inputs([float("nan"), float("-inf")], [0.0, 0.0], [0.0, 0.0], [False, False])
    weights = [torch.zeros(2)] if explicit_weights else None
    output, _metrics = compute_loss(
        trainer_logprobs=[inputs.trainer_logprobs],
        inference_logprobs=[inputs.inference_logprobs],
        ref_logprobs=None,
        advantages=[inputs.advantages],
        loss_mask=[inputs.loss_mask],
        rl_weights=weights,
        ce_weights=None,
        ref_kl_weights=None,
        rl_loss_fn=partial(default_loss_fn, loss_config=DefaultLossConfig()),
        rl_scale=1,
        ce_scale=1,
        ref_kl_scale=1,
    )
    output.backward()
    assert output.item() == 0.0
    torch.testing.assert_close(inputs.trainer_logprobs.grad, torch.zeros(2))


def test_active_nonfinite_inputs_remain_visible(loss_fn):
    inputs = _inputs([float("nan")], [-1.0], [1.0], [True])
    assert not torch.isfinite(loss_fn(inputs).loss)


def test_packing_and_microbatch_splits_preserve_normalized_gradients():
    inputs = _inputs(
        [-1.0, -2.0, -3.0, -2.0], [-1.1, -1.9, -3.2, -2.0], [1.0, -1.0, 1.0, 0.0], [True, True, True, False]
    )
    fn = partial(default_loss_fn, loss_config=DefaultLossConfig())
    expected = fn(inputs).loss / 3
    expected.backward()
    actual_trainer = inputs.trainer_logprobs.detach().clone().requires_grad_(True)
    parts = []
    for selected in (slice(0, 1), slice(1, 4)):
        loss, _metrics = compute_loss(
            trainer_logprobs=[actual_trainer[selected]],
            inference_logprobs=[inputs.inference_logprobs[selected]],
            ref_logprobs=None,
            advantages=[inputs.advantages[selected]],
            loss_mask=[inputs.loss_mask[selected]],
            rl_weights=None,
            ce_weights=None,
            ref_kl_weights=None,
            rl_loss_fn=fn,
            rl_scale=3,
            ce_scale=1,
            ref_kl_scale=1,
        )
        loss.backward()
        parts.append(loss.detach())
    torch.testing.assert_close(sum(parts), expected)
    torch.testing.assert_close(actual_trainer.grad, inputs.trainer_logprobs.grad)
