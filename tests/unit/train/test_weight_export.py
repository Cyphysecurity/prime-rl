"""CPU serialization checks for serving checkpoint metadata."""

import json

import pytest
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GenerationConfig, PretrainedConfig, PreTrainedTokenizerFast, Qwen3_5MoeConfig

from prime_rl.configs.trainer import WeightCheckpointConfig
from prime_rl.trainer.ckpt import WeightCheckpointManager


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("composite", [False, True])
def test_weight_export_describes_saved_tensors_without_mutating_training_config(tmp_path, dtype, composite):
    model = torch.nn.Linear(2, 2)
    if composite:
        model.config = Qwen3_5MoeConfig(
            text_config={"dtype": "float32"},
            vision_config={"dtype": "float32"},
        )
    else:
        model.config = PretrainedConfig(dtype="float32")
    model.generation_config = GenerationConfig(use_cache=False)
    training_config = model.config.to_dict()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    # An integer buffer precedes the floating weights; sharded saving consumes
    # the input mapping, so metadata must be derived before writing the shards.
    exported = {"position_ids": torch.arange(2), **{k: v.to(dtype) for k, v in model.state_dict().items()}}
    expected = {key: value.clone() for key, value in exported.items()}
    manager = WeightCheckpointManager(tmp_path, WeightCheckpointConfig(save_sharded=True))
    destination = tmp_path / "snapshot"
    manager.save_to_path(destination, exported, None, model, tokenizer)

    config = json.loads((destination / "config.json").read_text())
    expected_dtype = str(dtype).removeprefix("torch.")
    if composite:
        assert config["text_config"]["dtype"] == expected_dtype
        assert config["vision_config"]["dtype"] == expected_dtype
        assert config.get("dtype") in (None, expected_dtype)
    else:
        assert config["dtype"] == expected_dtype
    assert model.config.to_dict() == training_config
    assert model.generation_config.use_cache is False
    assert GenerationConfig.from_pretrained(destination, local_files_only=True).use_cache is True
    assert not exported
    with safe_open(destination / "model.safetensors", framework="pt", device="cpu") as saved:
        assert set(saved.keys()) == set(expected)
        for key, value in expected.items():
            torch.testing.assert_close(saved.get_tensor(key), value, rtol=0, atol=0)


def test_mixed_export_preserves_explicit_component_dtypes():
    from prime_rl.trainer.weights import get_export_model_config

    config = Qwen3_5MoeConfig(
        text_config={"dtype": "bfloat16"},
        vision_config={"dtype": "float32"},
    )
    before = config.to_dict()
    state = {"text.weight": torch.zeros(2, dtype=torch.bfloat16), "vision.weight": torch.zeros(2)}
    exported = get_export_model_config(config, state)
    assert exported.to_dict() == before
    assert exported is not config
    assert config.to_dict() == before


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.int64])
def test_quantized_storage_does_not_replace_compute_dtype(dtype):
    from prime_rl.trainer.weights import get_export_model_config

    config = PretrainedConfig(dtype="bfloat16")
    exported = get_export_model_config(config, {"weight": torch.zeros(2, dtype=dtype)})
    assert exported.to_dict() == config.to_dict()


@pytest.mark.parametrize("weight_retention,expected_weights", [(None, [5]), (5, [1, 2, 3, 4, 5])])
def test_weight_retention_preserves_eval_snapshots_while_pruning_resume_states(
    tmp_path, weight_retention, expected_weights
):
    from prime_rl.configs.trainer import CheckpointConfig
    from prime_rl.trainer.ckpt import setup_ckpt_managers

    config = CheckpointConfig(keep_last=1, weights=WeightCheckpointConfig(keep_last=weight_retention))
    states, weights = setup_ckpt_managers(tmp_path, config)
    for manager, get_path in ((states, states.get_ckpt_path), (weights, weights.get_step_path)):
        manager.ckpt_steps = [1, 2, 3, 4, 5]
        for step in manager.ckpt_steps:
            path = get_path(step)
            path.mkdir(parents=True)
            (path / "STABLE").touch()
        manager.maybe_clean()
    assert states.ckpt_steps == [5]
    assert weights.ckpt_steps == expected_weights
    for step in range(1, 6):
        assert states.get_ckpt_path(step).exists() == (step == 5)
        assert weights.get_step_path(step).exists() == (step in expected_weights)
