from types import SimpleNamespace

import pytest

from prime_rl.orchestrator.eval_source import EvalSource


class _EvalEnvs(list):
    def get(self, name):
        return next(env for env in self if env.name == name)


def _eval_env(name: str = "canary", *, interval: int = 5):
    return SimpleNamespace(
        name=name,
        examples=[{"task_idx": 7}],
        config=SimpleNamespace(interval=interval, group_size=1),
        requires_group_scoring=False,
    )


def test_force_triggers_off_interval_eval_after_resume():
    source = EvalSource(
        _EvalEnvs([_eval_env()]),
        SimpleNamespace(skip_first_step=False),
        is_resumed=True,
    )

    assert source.trigger(1) == []
    assert source.trigger(1, force=True) == ["canary"]
    assert source.next_example(available_permits=1) == {
        "task_idx": 7,
        "env_name": "canary",
        "eval_step": 1,
    }


def test_fresh_start_eval_uses_supplied_policy_version():
    source = EvalSource(
        _EvalEnvs([_eval_env()]),
        SimpleNamespace(skip_first_step=False),
    )

    assert source.trigger(0) == ["canary"]
    assert source.next_example(available_permits=1)["eval_step"] == 0


def test_empty_eval_environment_is_rejected_before_it_can_deadlock():
    env = _eval_env()
    env.examples = []

    with pytest.raises(ValueError, match="no examples"):
        EvalSource(
            _EvalEnvs([env]),
            SimpleNamespace(skip_first_step=False),
        )
