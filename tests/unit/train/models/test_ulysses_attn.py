from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import transformers.modeling_flash_attention_utils as hf_flash_attention_utils
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from prime_rl.trainer.models.layers import ulysses_attn


@pytest.fixture
def patched_hf_ulysses(monkeypatch):
    saved_legacy_handler = hf_flash_attention_utils._flash_attention_forward
    saved_v2_local_mapping = ALL_ATTENTION_FUNCTIONS._local_mapping.copy()
    saved_ulysses_params = ulysses_attn.ULYSSES_PARAMS.copy()

    expected_v2 = (object(), object())
    expected_legacy = object()
    original_v2 = Mock(return_value=expected_v2)
    original_legacy = Mock(return_value=expected_legacy)
    process_group = object()

    def get_world_size(*, group):
        assert group is process_group
        return 2

    try:
        hf_flash_attention_utils._flash_attention_forward = original_legacy
        ALL_ATTENTION_FUNCTIONS["flash_attention_2"] = original_v2
        monkeypatch.setattr(ulysses_attn.dist, "get_world_size", get_world_size)
        ulysses_attn.substitute_hf_ulysses_attn(process_group)
        yield SimpleNamespace(
            expected_legacy=expected_legacy,
            expected_v2=expected_v2,
            original_legacy=original_legacy,
            original_v2=original_v2,
            process_group=process_group,
        )
    finally:
        hf_flash_attention_utils._flash_attention_forward = saved_legacy_handler
        ALL_ATTENTION_FUNCTIONS._local_mapping.clear()
        ALL_ATTENTION_FUNCTIONS._local_mapping.update(saved_v2_local_mapping)
        ulysses_attn.ULYSSES_PARAMS.clear()
        ulysses_attn.ULYSSES_PARAMS.update(saved_ulysses_params)


@pytest.mark.parametrize(
    ("module_is_causal", "extra_kwargs"),
    [(False, {}), (True, {"is_causal": False})],
    ids=["module-non-causal", "explicit-non-causal"],
)
def test_hf_ulysses_v2_delegates_non_causal_attention(patched_hf_ulysses, module_is_causal, extra_kwargs):
    module = SimpleNamespace(is_causal=module_is_causal)
    query = torch.randn(1, 2, 3, 4)
    key = torch.randn(1, 2, 3, 4)
    value = torch.randn(1, 2, 3, 4)
    attention_mask = torch.ones(1, 3, dtype=torch.bool)
    marker = object()

    actual = ALL_ATTENTION_FUNCTIONS["flash_attention_2"](
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=0.1,
        scaling=0.5,
        sliding_window=8,
        softcap=2.0,
        marker=marker,
        **extra_kwargs,
    )

    assert actual is patched_hf_ulysses.expected_v2
    patched_hf_ulysses.original_v2.assert_called_once()
    args, kwargs = patched_hf_ulysses.original_v2.call_args
    assert len(args) == 5
    assert args[0] is module
    assert args[1] is query
    assert args[2] is key
    assert args[3] is value
    assert args[4] is attention_mask
    expected_kwargs = {
        "dropout": 0.1,
        "scaling": 0.5,
        "sliding_window": 8,
        "softcap": 2.0,
        "marker": marker,
        **extra_kwargs,
    }
    assert kwargs == expected_kwargs
    assert ("is_causal" in kwargs) is ("is_causal" in extra_kwargs)
    patched_hf_ulysses.original_legacy.assert_not_called()


def test_hf_ulysses_legacy_delegates_non_causal_attention(patched_hf_ulysses):
    query = torch.randn(1, 3, 2, 4)
    key = torch.randn(1, 3, 2, 4)
    value = torch.randn(1, 3, 2, 4)
    attention_mask = torch.ones(1, 3, dtype=torch.bool)
    position_ids = torch.arange(3).unsqueeze(0)
    marker = object()

    actual = hf_flash_attention_utils._flash_attention_forward(
        query,
        key,
        value,
        attention_mask,
        query_length=3,
        is_causal=False,
        dropout=0.2,
        position_ids=position_ids,
        softmax_scale=0.6,
        sliding_window=9,
        use_top_left_mask=True,
        softcap=1.5,
        deterministic=True,
        marker=marker,
    )

    assert actual is patched_hf_ulysses.expected_legacy
    patched_hf_ulysses.original_legacy.assert_called_once()
    args, kwargs = patched_hf_ulysses.original_legacy.call_args
    assert len(args) == 4
    assert args[0] is query
    assert args[1] is key
    assert args[2] is value
    assert args[3] is attention_mask
    assert kwargs == {
        "query_length": 3,
        "is_causal": False,
        "dropout": 0.2,
        "position_ids": position_ids,
        "softmax_scale": 0.6,
        "sliding_window": 9,
        "use_top_left_mask": True,
        "softcap": 1.5,
        "deterministic": True,
        "marker": marker,
    }
    patched_hf_ulysses.original_v2.assert_not_called()


def test_hf_ulysses_v2_routes_causal_attention_through_ulysses(monkeypatch, patched_hf_ulysses):
    query = torch.randn(1, 2, 3, 4)
    key = torch.randn(1, 2, 3, 4)
    value = torch.randn(1, 2, 3, 4)
    cu_seqlens = torch.tensor([0, 3], dtype=torch.int32)
    ulysses_output = torch.randn(3, 2, 4)
    ulysses_forward = Mock(return_value=ulysses_output)
    monkeypatch.setattr(ulysses_attn, "ulysses_flash_attn_varlen_func", ulysses_forward)
    ulysses_attn.ULYSSES_PARAMS.update(cu_seqlens=cu_seqlens, max_seqlen=3)

    actual = ALL_ATTENTION_FUNCTIONS["flash_attention_2"](
        SimpleNamespace(is_causal=True),
        query,
        key,
        value,
        is_causal=True,
        deterministic=True,
    )

    patched_hf_ulysses.original_v2.assert_not_called()
    patched_hf_ulysses.original_legacy.assert_not_called()
    ulysses_forward.assert_called_once()
    args, kwargs = ulysses_forward.call_args
    torch.testing.assert_close(args[1], query.transpose(1, 2).squeeze(0))
    torch.testing.assert_close(args[2], key.transpose(1, 2).squeeze(0))
    torch.testing.assert_close(args[3], value.transpose(1, 2).squeeze(0))
    assert kwargs["cu_seqlens_q"] is cu_seqlens
    assert kwargs["cu_seqlens_k"] is cu_seqlens
    assert kwargs["max_seqlen_q"] == 3
    assert kwargs["max_seqlen_k"] == 3
    assert kwargs["causal"] is True
    assert kwargs["cp_group"] is patched_hf_ulysses.process_group
    assert kwargs["cp_size"] == 2
    assert kwargs["deterministic"] is None
    assert isinstance(actual, tuple)
    assert len(actual) == 2
    torch.testing.assert_close(actual[0], ulysses_output.unsqueeze(0))
    assert actual[1] is None
