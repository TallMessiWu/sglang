# SPDX-License-Identifier: Apache-2.0
"""Exercise dense USP dispatch on CPU at the SDK and collective boundaries."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.layers import usp
from sglang.multimodal_gen.runtime.layers.attention import layer
from sglang.multimodal_gen.runtime.layers.attention.backends import ascend_fa
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context


@pytest.fixture
def group(monkeypatch):
    group = object()
    sp = SimpleNamespace(
        ulysses_group=group, ulysses_shm_handle=None, ring_group=object()
    )
    for module in (layer, usp):
        monkeypatch.setattr(module, "get_sp_group", lambda: sp)
        monkeypatch.setattr(module, "get_ulysses_parallel_world_size", lambda: 2)
    monkeypatch.setattr(layer, "get_sequence_parallel_world_size", lambda: 2)
    monkeypatch.setattr(layer, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        layer, "get_attn_backend", lambda *a, **kw: ascend_fa.AscendFABackend
    )
    monkeypatch.setattr(
        ascend_fa, "current_platform", SimpleNamespace(is_npu=lambda: True)
    )
    monkeypatch.setattr(usp, "current_platform", SimpleNamespace(is_cpu=lambda: False))
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, **kw: None)
    return group


@pytest.fixture
def qkv():
    q = torch.arange(32).reshape(2, 4, 4, 1).expand(-1, -1, -1, 64).bfloat16()
    return q, q + 32, q + 64


def run(qkv, config=None, *, options=None, **kwargs):
    metadata = ascend_fa.AscendFAMetadataBuilder().build(
        attention_backend_config=config
    )
    with set_forward_context(0, metadata):
        return layer.USPAttention(num_heads=4, head_size=64, **(options or {}))(
            *qkv, **kwargs
        )


@pytest.mark.parametrize("config", [{}, {"precision": "bf16"}])
def test_bf16_delegates_local_shards_once(monkeypatch, group, qkv, config):
    def sdk(q, k, v, *, ulysses_group, layout, backend, comm_dtype):
        assert ulysses_group is group
        assert (layout, backend, comm_dtype) == ("BSND", "npu_fa", "none")
        assert all(x is y for x, y in zip((q, k, v), qkv))
        return v.flip(1)

    provider = Mock(side_effect=sdk)
    monkeypatch.setitem(
        sys.modules, "mindiesd.layers.usp", SimpleNamespace(usp_attention=provider)
    )
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    monkeypatch.setattr(
        dist, "all_to_all_single", lambda *a, **kw: pytest.fail("duplicate exchange")
    )
    output = run(qkv, config)
    provider.assert_called_once()
    torch.testing.assert_close(output, qkv[2].flip(1), check_stride=True)


@pytest.fixture
def native(monkeypatch):
    # Loopback emulates paired, inverse all-to-alls around an identity FIA.
    exchange = Mock(side_effect=lambda out, x, **kw: out.copy_(x))
    monkeypatch.setattr(dist, "all_to_all_single", exchange)
    monkeypatch.setattr(
        ascend_fa,
        "fused_infer_attention_score",
        lambda q, k, v, **kw: (q, None),
        raising=False,
    )
    return exchange


@pytest.mark.parametrize("mode", ["missing", "old", "other_rank"])
def test_unavailable_sdk_falls_back_on_every_rank(
    monkeypatch, group, qkv, native, mode
):
    provider = Mock(side_effect=AssertionError("cannot enter USP"))
    sdk = (
        None
        if mode == "missing"
        else SimpleNamespace(
            usp_attention=provider if mode == "other_rank" else lambda q, k, v: q,
        )
    )
    monkeypatch.setitem(sys.modules, "mindiesd.layers.usp", sdk)
    votes = []

    def vote(tensor, *, op, group):
        assert op == dist.ReduceOp.MIN
        votes.append((group, tensor.item()))
        tensor.zero_()

    monkeypatch.setattr(dist, "all_reduce", vote)
    for _ in range(2):
        torch.testing.assert_close(run(qkv), qkv[0])
    assert votes == [(group, int(mode == "other_rank"))]
    assert native.call_count == 8


@pytest.mark.parametrize(
    "options", [{"softmax_scale": 0.37}, {"causal": True}, {"is_cross_attention": True}]
)
def test_unsupported_semantics_preserve_native_fia(
    monkeypatch, group, qkv, native, options
):
    provider = Mock(side_effect=AssertionError("unexpected SDK call"))
    monkeypatch.setitem(
        sys.modules, "mindiesd.layers.usp", SimpleNamespace(usp_attention=provider)
    )
    torch.testing.assert_close(run(qkv, options=options), qkv[0])
    assert native.call_count == 4


@pytest.mark.parametrize("available", [True, False])
def test_reports_selected_path(monkeypatch, caplog, group, qkv, native, available):
    caplog.set_level("INFO", logger=ascend_fa.__name__)
    sdk = (
        SimpleNamespace(usp_attention=Mock(return_value=qkv[0][:1]))
        if available
        else None
    )
    monkeypatch.setitem(sys.modules, "mindiesd.layers.usp", sdk)
    run(tuple(x[:1] for x in qkv))
    backend = "mindiesd" if available else "sglang"
    reason = "none" if available else "usp_unavailable"
    assert (
        f"USP backend={backend} precision=bf16 comm_dtype=none qkv_shape=1x4x4x64 reason={reason}"
        in caplog.text
    )


@pytest.mark.parametrize("failure", [RuntimeError("exchange failed"), None])
def test_no_retry_after_sdk_starts(monkeypatch, group, qkv, native, failure):
    provider = Mock(side_effect=failure, return_value=None)
    monkeypatch.setitem(
        sys.modules, "mindiesd.layers.usp", SimpleNamespace(usp_attention=provider)
    )
    with pytest.raises(RuntimeError, match="exchange failed" if failure else "local"):
        run(qkv)
    native.assert_not_called()


def test_non_ascend_keeps_original_dispatch(monkeypatch, group, qkv, native):
    from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import SDPABackend

    monkeypatch.setattr(layer, "get_attn_backend", lambda *a, **kw: SDPABackend)
    monkeypatch.setenv("SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT", "false")
    monkeypatch.setattr(
        layer, "get_sp_group", lambda: pytest.fail("unexpected USP offer")
    )
    output = run(qkv)
    assert output.shape == qkv[0].shape and output.dtype == qkv[0].dtype
    assert native.call_count == 4


@pytest.mark.parametrize(
    "mode", ["single", "pre_exchanged", "ring", "joint", "varlen", "fp16"]
)
def test_preserves_existing_exchanges(monkeypatch, group, qkv, native, mode):
    from torch.distributed.tensor.experimental import _attention

    monkeypatch.setattr(
        dist, "all_reduce", lambda *a, **kw: pytest.fail("unexpected USP vote")
    )
    monkeypatch.setattr(usp, "get_ulysses_parallel_rank", lambda: 0)
    monkeypatch.setattr(layer, "get_ulysses_parallel_rank", lambda: 0)
    kwargs: dict[str, object] = {}
    if mode == "single":
        monkeypatch.setattr(layer, "get_sequence_parallel_world_size", lambda: 1)
    elif mode == "pre_exchanged":
        kwargs["qkv_pre_all_to_all"] = True
        out = run(qkv, **kwargs)
        assert out.shape == (2, 2, 8, 64)
        assert native.call_count == 1
        return
    elif mode == "ring":
        monkeypatch.setattr(layer, "get_ring_parallel_world_size", lambda: 2)
        monkeypatch.setattr(
            _attention, "_templated_ring_attention", lambda query, **kw: (query, None)
        )
    elif mode == "joint":
        kwargs["num_replicated_kv_prefix"] = 1
    elif mode == "varlen":
        kwargs["seq_lens"] = [4, 4]
    elif mode == "fp16":
        qkv = tuple(x.half() for x in qkv)
    torch.testing.assert_close(run(qkv, **kwargs), qkv[0])


def test_bf16_vote_does_not_override_implicit_native_mxfp8(
    monkeypatch, group, qkv, native
):
    sdk = SimpleNamespace(usp_attention=Mock(return_value=qkv[2]))
    monkeypatch.setitem(sys.modules, "mindiesd.layers.usp", sdk)
    torch.testing.assert_close(run(qkv), qkv[2])
    monkeypatch.setenv("SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION", "true")
    monkeypatch.setattr(
        "sglang.srt.hardware_backend.npu.utils.is_ascend_950", lambda: True
    )
    monkeypatch.setattr(
        "sglang.srt.hardware_backend.npu.utils.is_npu_op_supported", lambda op: True
    )
    for name in ("dynamic_mx_quant", "fused_infer_attention_score_v2"):
        monkeypatch.setattr(torch.ops.npu, "npu_" + name, object(), raising=False)
        monkeypatch.setattr(
            ascend_fa, name, lambda x, *a, **kw: (x, None), raising=False
        )
    monkeypatch.setattr(torch, "float8_e8m0fnu", torch.uint8, raising=False)
    options = {
        "quant_config": type("MXFP8Config", (), {"use_offline_qk_rotation": True})()
    }
    aligned = tuple(x.repeat(1, 4, 1, 1) for x in qkv)
    torch.testing.assert_close(run(aligned, options=options), aligned[0])
    sdk.usp_attention.assert_called_once()


def test_decline_preserves_backend_qkv_format(monkeypatch, group, qkv, native):
    from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
        UlyssesQKVFormat,
    )

    class Format(UlyssesQKVFormat):
        record_bytes = 1

        def encode(self, q, k, v, out):
            out.fill_(7)

        def attend(self, received):
            return received.bfloat16().expand(-1, -1, -1, 64)

    class Impl(ascend_fa.AscendFAImpl):
        def ulysses_qkv_format(self, query, key, value, group):
            return Format()

    class Backend(ascend_fa.AscendFABackend):
        @staticmethod
        def get_impl_cls():
            return Impl

    monkeypatch.setattr(layer, "get_attn_backend", lambda *a, **kw: Backend)
    monkeypatch.setitem(sys.modules, "mindiesd.layers.usp", None)
    monkeypatch.setenv("SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT", "true")
    torch.testing.assert_close(run(qkv), torch.full_like(qkv[0], 7))
    assert native.call_count == 2


def test_broken_optional_sdk_still_votes(monkeypatch, group, qkv, native):
    class Unavailable:
        @property
        def usp_attention(self):
            raise RuntimeError("native operators are unavailable")

    monkeypatch.setitem(sys.modules, "mindiesd.layers.usp", Unavailable())
    vote = Mock()
    monkeypatch.setattr(dist, "all_reduce", vote)
    torch.testing.assert_close(run(qkv), qkv[0])
    assert vote.call_args.args[0].item() == 0
