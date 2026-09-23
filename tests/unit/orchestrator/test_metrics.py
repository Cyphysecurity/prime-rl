import math
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf

from prime_rl.orchestrator.metrics import EvalRollouts, Stat, TrainRollouts
from prime_rl.orchestrator.utils import compute_pass_metrics


def mk(
    reward: float = 0.0,
    *,
    num_total_tokens: int = 10,
    num_input_tokens: int = 4,
    num_output_tokens: int = 6,
    num_turns: int = 1,
    num_branches: int = 1,
    is_truncated: bool = False,
    is_completed: bool = True,
    has_error: bool = False,
    error_type: str = "error",
    stop_condition: str | None = None,
    info: dict | None = None,
    metrics: dict | None = None,
    rewards: dict | None = None,
    env_name: str = "env",
    group_id: str = "g0",
    trainable: bool = True,
    is_trainable: bool = True,
    is_filtered: bool = False,
    filter_results: dict | None = None,
    advantages: list[float] | None = None,
    task_idx: int = 0,
    setup: float = 0.0,
    generation: float = 0.0,
    generation_model: float = 0.0,
    generation_harness: float = 0.0,
    finalize: float = 0.0,
    scoring: float = 0.0,
):
    """Duck-typed stand-in for ``Rollout``, exposing only the Trace properties the metrics read."""
    return SimpleNamespace(
        reward=reward,
        rewards=rewards or {},
        num_total_tokens=num_total_tokens,
        num_input_tokens=num_input_tokens,
        num_output_tokens=num_output_tokens,
        num_turns=num_turns,
        num_branches=num_branches,
        is_truncated=is_truncated,
        is_completed=is_completed,
        has_error=has_error,
        last_error=SimpleNamespace(type=error_type) if has_error else None,
        stop_condition=stop_condition,
        info=info or {},
        metrics=metrics or {},
        env_name=env_name,
        group_id=group_id,
        agent=SimpleNamespace(trainable=trainable),
        is_trainable=is_trainable,
        is_filtered=is_filtered,
        filter_results=filter_results or {},
        advantages=advantages,
        task=SimpleNamespace(data=SimpleNamespace(idx=task_idx)),
        timing=SimpleNamespace(
            setup=SimpleNamespace(duration=setup),
            generation=SimpleNamespace(
                duration=generation,
                model=SimpleNamespace(duration=generation_model),
                harness=SimpleNamespace(duration=generation_harness),
            ),
            finalize=SimpleNamespace(duration=finalize),
            scoring=SimpleNamespace(duration=scoring),
        ),
    )


def train_wandb(rollouts, subset: str = "all") -> dict:
    return TrainRollouts(rollouts).metrics.to_wandb(prefix="train/agg", subset=subset)


def test_stat():
    s = Stat([1.0, 2.0, 3.0])
    assert (s.mean(), s.max(), s.min()) == (2.0, 3.0, 1.0)
    assert (s.p10(), s.p90()) == pytest.approx((1.2, 2.8))  # linear-interpolated percentiles
    assert s.to_dict("p") == pytest.approx({"p/mean": 2.0, "p/max": 3.0, "p/min": 1.0, "p/p10": 1.2, "p/p90": 2.8})
    assert Stat([]).p90() == 0.0 and Stat([]).to_dict("p") == {}


def test_container_effective_by_env_and_listlike():
    rc = TrainRollouts(
        [mk(env_name="a"), mk(env_name="a", has_error=True), mk(env_name="b", is_filtered=True), mk(env_name="b")]
    )
    assert len(rc) == 4 and [r.env_name for r in rc] == ["a", "a", "b", "b"]  # sized + iterable
    eff = rc.effective
    assert isinstance(eff, TrainRollouts) and len(eff) == 2  # same type, errored + filtered dropped
    assert all(not r.has_error and not r.is_filtered and r in rc.rollouts for r in eff)  # view of references
    by_env = rc.by_env()
    assert set(by_env) == {"a", "b"} and len(by_env["a"]) == 2 and isinstance(by_env["a"], TrainRollouts)
    rc.append(mk())
    assert len(rc) == 5


def test_to_wandb_distributions():
    m = TrainRollouts(
        [
            mk(reward=1.0, num_total_tokens=10, num_input_tokens=4),
            mk(reward=0.0, num_total_tokens=20, num_input_tokens=6),
        ]
    ).metrics
    assert m.num_input_tokens.mean() == 5.0  # fluent Stat access
    out = m.to_wandb(prefix="train/agg", subset="all")
    assert out["train/agg/all/reward/mean"] == 0.5
    assert out["train/agg/all/num_total_tokens/mean"] == 15.0
    assert out["train/agg/all/num_total_tokens/max"] == 20.0  # flat over rollouts, not per-group
    assert out["train/agg/all/num_input_tokens/mean"] == 5.0
    assert out["train/agg/all/num_output_tokens/mean"] == 6.0


def test_boolean_rates_and_error_breakdown_all_only():
    rc = TrainRollouts([mk(is_truncated=True), mk(has_error=True, error_type="ProviderError"), mk(is_filtered=True)])
    out = rc.metrics.to_wandb(prefix="train/agg", subset="all")
    assert out["train/agg/all/is_truncated/mean"] == 1 / 3
    assert out["train/agg/all/is_completed/mean"] == 1.0
    assert out["train/agg/all/has_error/mean"] == 1 / 3
    assert out["train/agg/all/error/ProviderError"] == 1  # error-type breakdown by count
    assert not any("no_response" in k for k in out)  # removed metric
    # has_error + the error-type counts are structurally empty on effective, so emitted on `all` only
    eff = rc.effective.metrics.to_wandb(prefix="train/agg", subset="effective")
    assert not any(k.endswith("/has_error/mean") or "/error/" in k for k in eff)


def test_solve_rates():
    groups = {"A": [1.0, 1.0], "B": [0.0, 0.0], "C": [1.0, 0.0], "D": [1.0, 0.0]}  # all / none / some / some
    out = train_wandb([mk(reward=r, group_id=g) for g, rs in groups.items() for r in rs])
    rates = (out["train/agg/all/solved_all"], out["train/agg/all/solved_none"], out["train/agg/all/solved_some"])
    assert rates == (0.25, 0.25, 0.5)


def test_stop_condition_breakdown():
    truncated = [mk(is_truncated=True, stop_condition=c) for c in ("length", "max_turns", "prompt_too_long")]
    out = train_wandb(truncated + [mk(stop_condition=None)])
    assert out["train/agg/all/stop_condition/generation_truncated"] == 0.5  # truncated & not prompt_too_long, over all
    assert out["train/agg/all/stop_condition/length"] == 1 / 3  # over the 3 recorded conditions
    assert out["train/agg/all/stop_condition/prompt_too_long"] == 1 / 3


def test_nested_metrics_and_rewards():
    rollouts = [
        mk(metrics={"acc": 1.0}, rewards={"correct": vf.Reward(score=1.0), "format": vf.Reward(score=0.0)}),
        mk(metrics={"acc": 3.0, "fmt": 5.0}, rewards={"correct": vf.Reward(score=0.0), "format": vf.Reward(score=1.0)}),
    ]
    m = TrainRollouts(rollouts).metrics
    assert m.metrics["acc"].mean() == 2.0 and m.rewards["correct"].mean() == 0.5  # nested group access
    out = m.to_wandb(prefix="train/agg", subset="all")
    assert out["train/agg/all/metrics/acc/mean"] == 2.0  # averaged over reporters
    assert out["train/agg/all/metrics/fmt/mean"] == 5.0  # single reporter
    assert out["train/agg/all/rewards/format/mean"] == 0.5


def test_nested_timing():
    m = TrainRollouts(
        [mk(setup=1.0, generation=2.0, generation_model=1.5, generation_harness=0.5, finalize=0.5, scoring=0.5)]
    ).metrics
    assert m.timing.setup.mean() == 1.0 and m.timing.total.mean() == 4.0  # total sums all four phases
    assert m.timing.generation_model.mean() == 1.5 and m.timing.generation_harness.mean() == 0.5
    out = m.to_wandb(prefix="train/agg", subset="all")
    assert out["train/agg/all/timing/setup/mean"] == 1.0
    assert out["train/agg/all/timing/total/mean"] == 4.0
    assert out["train/agg/all/timing/generation/model/mean"] == 1.5
    assert out["train/agg/all/timing/generation/harness/mean"] == 0.5


def test_train_only_metrics_absent_from_eval():
    rollouts = [
        mk(is_trainable=True, is_filtered=True, filter_results={"gibberish": True}),
        mk(is_trainable=False, filter_results={"gibberish": False}),
    ]
    out = train_wandb(rollouts)
    assert out["train/agg/all/is_trainable/mean"] == 0.5
    assert out["train/agg/all/is_filtered/mean"] == 0.5
    assert out["train/agg/all/filters/gibberish/mean"] == 0.5
    eval_out = EvalRollouts(rollouts).metrics.to_wandb(prefix="eval/x", subset="all")
    assert not any("is_trainable" in k or "is_filtered" in k or "/filters/" in k for k in eval_out)


def test_zero_advantage_group_metrics_and_task_diagnostics():
    rollouts = [
        mk(reward=0.0, group_id="zero", task_idx=7, advantages=[1e-10, -1e-10]),
        mk(reward=0.0, group_id="zero", task_idx=7, advantages=[0.0, 0.0]),
        mk(reward=2.0, group_id="constant", task_idx=8, advantages=[0.0]),
        mk(reward=2.0, group_id="constant", task_idx=8, advantages=[0.0]),
        mk(reward=1.0, group_id="collapse", task_idx=11, advantages=[0.0]),
        mk(reward=0.0, group_id="collapse", task_idx=11, advantages=[0.0]),
        mk(reward=1.0, group_id="mixed", task_idx=9, advantages=[0.5]),
        mk(reward=0.0, group_id="mixed", task_idx=9, advantages=[-0.5]),
        mk(reward=1.0, env_name="other", group_id="zero", task_idx=7, advantages=[0.5]),
        mk(reward=0.0, env_name="other", group_id="zero", task_idx=7, advantages=[-0.5]),
        mk(reward=0.0, group_id="opd", task_idx=10, advantages=None),
    ]
    metrics = TrainRollouts(rollouts).metrics
    diagnostics = metrics.zero_advantage_group_diagnostics()
    assert diagnostics == [
        {"env_name": "env", "task_idx": 7, "group_id": "zero", "reason": "all_zero_reward"},
        {
            "env_name": "env",
            "task_idx": 8,
            "group_id": "constant",
            "reason": "constant_nonzero_reward",
        },
        {"env_name": "env", "task_idx": 11, "group_id": "collapse", "reason": "credit_collapse"},
    ]
    out = metrics.to_wandb(prefix="train/agg", subset="all")
    assert out["train/agg/all/zero_advantage_groups/count"] == 3
    assert out["train/agg/all/zero_advantage_groups/scored_count"] == 5
    assert out["train/agg/all/zero_advantage_groups/rate"] == pytest.approx(3 / 5)
    assert out["train/agg/all/zero_advantage_groups/reason/all_zero_reward/count"] == 1
    assert out["train/agg/all/zero_advantage_groups/reason/constant_nonzero_reward/count"] == 1
    assert out["train/agg/all/zero_advantage_groups/reason/credit_collapse/count"] == 1


def test_eval_avg_at_k_and_pass_k():
    binary = EvalRollouts([mk(reward=1.0, group_id="g0"), mk(reward=0.0, group_id="g0")])
    eff = binary.effective.metrics.to_wandb(prefix="eval/x", subset="effective")
    assert eff["eval/x/effective/avg@2"] == 0.5  # mean reward under avg@<k> (k derived from the groups)
    assert not any(k.startswith("eval/x/effective/reward") for k in eff)
    assert eff["eval/x/effective/pass@1"] == 0.5 and eff["eval/x/effective/pass^2"] == 0.0
    all_out = binary.metrics.to_wandb(prefix="eval/x", subset="all")
    assert all_out["eval/x/all/avg@2"] == 0.5
    assert not any("pass@" in k or "pass^" in k for k in all_out)  # pass@k effective-only
    non_binary = EvalRollouts([mk(reward=0.5, group_id="g0"), mk(reward=1.0, group_id="g0")])
    assert not any("pass@" in k for k in non_binary.effective.metrics.to_wandb(prefix="eval/x", subset="effective"))


@pytest.mark.parametrize("censor_source", ["framework", "explicit_info", "metric"])
def test_eval_effective_excludes_context_limit_and_timeout_censoring(censor_source):
    valid = [mk(reward=15 / 13, group_id=f"g{i}") for i in range(13)]
    context_limited = [
        mk(
            reward=0.0,
            group_id=f"g{i}",
            is_truncated=True,
            stop_condition="prompt_too_long",
        )
        for i in (13, 14)
    ]
    legacy_timeout = mk(
        reward=0.0,
        group_id="g15",
        stop_condition="timeout_reached",
    )
    if censor_source != "framework":
        legacy_timeout.stop_condition = "has_final_env_response"
        if censor_source == "explicit_info":
            legacy_timeout.info["training_censor"] = {"scoring_status": "censored", "reason": "test_timeout"}
        else:
            legacy_timeout.metrics["censored_reward"] = 1.0
    rollouts = EvalRollouts(valid + context_limited + [legacy_timeout])

    assert rollouts.metrics.reward.mean() == pytest.approx(0.9375)
    assert len(rollouts.effective) == 13
    assert rollouts.effective.metrics.reward.mean() == pytest.approx(15 / 13)
    assert rollouts.effective.group_size == rollouts.group_size
    assert len(EvalRollouts([valid[0], mk(trainable=False)]).effective) == 1


def test_compute_pass_metrics_matches_closed_form():
    out = compute_pass_metrics([1.0, 1.0, 0.0, 0.0])  # n=4, c=2
    assert out["pass@1"] == 1.0 - math.comb(2, 1) / math.comb(4, 1)
    assert out["pass@2"] == 1.0 - math.comb(2, 2) / math.comb(4, 2)
    assert out["pass^2"] == math.comb(2, 2) / math.comb(4, 2)
    assert set(out) == {"pass@1", "pass@2", "pass@4", "pass^1", "pass^2", "pass^4"}
