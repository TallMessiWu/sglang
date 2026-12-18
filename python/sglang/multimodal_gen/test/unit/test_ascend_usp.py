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
    # The CPU loopback group has no CUDA IPC peers, even on GPU test hosts.
    monkeypatch.setenv("SGLANG_DIFFUSION_IPC_A2A", "0")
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


@pytest.mark.parametrize("comm", [None, "", "fp8", "MXFP8", 4])
def test_rejects_invalid_comm_before_exchange(group, qkv, native, comm):
    with pytest.raises(ValueError, match="comm_dtype"):
        run(qkv, {"comm_dtype": comm})
    native.assert_not_called()


@pytest.fixture
def quant_sdk(monkeypatch):
    quant = Mock(side_effect=lambda q, *a, **kw: q)
    provider = Mock(side_effect=lambda q, *a, **kw: q)

    def usp_attention(
        q,
        k,
        v,
        *,
        precision=None,
        comm_tensors=None,
        q_rot=None,
        k_rot=None,
        scale=None,
        fia_head_chunk_size=None,
        **options,
    ):
        return provider(
            q,
            k,
            v,
            precision=precision,
            comm_tensors=comm_tensors,
            q_rot=q_rot,
            k_rot=k_rot,
            scale=scale,
            fia_head_chunk_size=fia_head_chunk_size,
            **options,
        )

    sdk = SimpleNamespace(usp_attention=usp_attention)
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(quant_attention=quant))
    monkeypatch.setitem(sys.modules, "mindiesd.layers.usp", sdk)
    return sdk, provider, quant


@pytest.mark.parametrize("rotation", ["online", "offline", "disabled"])
def test_native_usp_preserves_scale_and_rotation(
    group, qkv, native, quant_sdk, rotation
):
    _, provider, quant = quant_sdk
    shards = tuple(x[:1] for x in qkv)
    config = {"precision": "mxfp8", "head_chunk_size": 3}
    if rotation == "disabled":
        config.update(qk_rotation=False, comm_dtype="none")
    options = {
        "softmax_scale": 0.37,
        "quant_config": SimpleNamespace(use_offline_qk_rotation=rotation == "offline"),
    }
    torch.testing.assert_close(run(shards, config, options=options), shards[0])
    provider.assert_called_once()
    args, kw = provider.call_args
    assert args[0] is shards[0] and args[1] is shards[1]
    assert kw["backend"] == "quant_fa" and kw["precision"] == "mxfp8"
    assert kw["scale"] == 0.37 and kw["fia_head_chunk_size"] == 3
    assert kw["q_rot"] is kw["k_rot"]
    assert (kw["q_rot"] is not None) == (rotation == "online")
    assert kw["comm_dtype"] == "none"
    quant.assert_not_called()
    native.assert_not_called()


@pytest.mark.parametrize(
    "mode, scale, delegated",
    [
        ("high_precision", 0.125, True),
        ("HIGH_PRECISION", 0.0, False),
        ("C8V16", 0.125, False),
        ("C8V16_TILING512", 0.125, False),
    ],
)
def test_block_fp8_preserves_mode_scale_and_rotation(
    group, qkv, native, quant_sdk, mode, scale, delegated
):
    _, provider, quant = quant_sdk
    config = {"precision": "fp8", "fp8_fa_mode": mode}
    shards = tuple(x[:1] for x in qkv)
    run(shards, config, options={"softmax_scale": scale})
    if delegated:
        provider.assert_called_once()
        args, kw = provider.call_args
        assert kw["backend"] == "quant_fa"
        assert kw["precision"] in (None, "fp8")
        assert kw["q_rot"] is kw["k_rot"] is None
        assert not torch.equal(args[0], shards[0])
        torch.testing.assert_close(args[2], shards[2])
        native.assert_not_called()
        quant.assert_not_called()
    else:
        provider.assert_not_called()
        assert quant.call_args.kwargs["fp8_fa_mode"] == mode
        assert quant.call_args.kwargs["scale"] == scale


@pytest.mark.parametrize("precision", ["bf16", "fp8", "mxfp8"])
@pytest.mark.parametrize("comm", ["fp8_e4m3", "mxfp8"])
def test_compression_is_input_only(
    group, qkv, native, quant_sdk, precision, comm, caplog
):
    _, provider, quant = quant_sdk
    caplog.set_level("INFO", logger=ascend_fa.__name__)
    shards = tuple(x[:1, :3] for x in qkv)
    config = {"precision": precision, "comm_dtype": comm, "qk_rotation": False}
    torch.testing.assert_close(run(shards, config), shards[0])
    kw = provider.call_args.kwargs
    assert kw["comm_tensors"] == ("q", "k", "v") and kw["comm_dtype"] == comm
    assert (
        f"USP backend=mindiesd precision={precision} comm_dtype={comm}" in caplog.text
    )
    if precision == comm == "mxfp8":
        assert "dequant" in caplog.text and "reuse_unavailable" in caplog.text
    quant.assert_not_called()
    native.assert_not_called()


@pytest.mark.parametrize("algorithm", ["A", "B"])
def test_graph_capture_keeps_compression_without_reuse(
    monkeypatch, group, qkv, native, quant_sdk, caplog, algorithm
):
    sdk, provider, _ = quant_sdk
    caplog.set_level("INFO", logger=ascend_fa.__name__)
    capture = False
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_current_stream_capturing=lambda: capture),
        raising=False,
    )
    sdk.MXFP8_USP_REUSE_ALGORITHM = algorithm
    sdk.supports_mxfp8_usp_reuse = lambda q, k, v, *, ulysses_group: not capture
    config = {"precision": "mxfp8", "comm_dtype": "mxfp8"}
    shards = tuple(x.repeat(1, 16 if algorithm == "A" else 32, 1, 1) for x in qkv)
    run(shards, config)
    assert f"exchange=reuse algorithm={algorithm}" in caplog.text
    capture = True
    caplog.clear()
    monkeypatch.setattr(
        dist, "all_reduce", lambda *a, **kw: pytest.fail("vote during capture")
    )
    run(shards, config)
    assert "exchange=dequant" in caplog.text
    assert provider.call_args.kwargs["comm_dtype"] == "mxfp8"


def test_unavailable_codec_preserves_compute_without_compression(
    group, qkv, native, quant_sdk, caplog
):
    sdk, provider, quant = quant_sdk

    def no_qkv_selection(
        q,
        k,
        v,
        *,
        precision=None,
        scale=None,
        q_rot=None,
        k_rot=None,
        fia_head_chunk_size=None,
        **kw,
    ):
        return provider(q, k, v, precision=precision, **kw)

    sdk.usp_attention = no_qkv_selection
    run(tuple(x[:1] for x in qkv), {"precision": "mxfp8", "comm_dtype": "fp8_e4m3"})
    assert provider.call_args.kwargs["precision"] == "mxfp8"
    assert provider.call_args.kwargs["comm_dtype"] == "none"
    assert "fp8_e4m3" in caplog.text and "comm_unavailable" in caplog.text
    native.assert_not_called()
    quant.assert_not_called()


def test_mixed_reuse_builds_fall_back_before_exchange(
    group, monkeypatch, qkv, native, quant_sdk, caplog
):
    sdk, provider, quant = quant_sdk
    sdk.MXFP8_USP_REUSE_ALGORITHM = "B"
    sdk.supports_mxfp8_usp_reuse = lambda *a, **kw: True
    # Ranks agree on computation and the codec, but no shared reuse path.
    votes = torch.tensor([1, 1, 0, 0, 0])
    monkeypatch.setattr(dist, "all_reduce", lambda t, **kw: t.copy_(votes))
    shards = tuple(x[:1].repeat(1, 32, 1, 1) for x in qkv)
    run(shards, {"precision": "mxfp8", "comm_dtype": "mxfp8"})
    assert provider.call_args.kwargs["comm_dtype"] == "none"
    assert "reuse_mismatch" in caplog.text
    native.assert_not_called()
    quant.assert_not_called()


@pytest.mark.parametrize("mode", ["old_sdk", "unaligned_batch", "custom_scale"])
def test_unsupported_computation_reports_original_exchange(
    group, qkv, native, quant_sdk, caplog, mode
):
    sdk, provider, quant = quant_sdk
    config = {
        "precision": "fp8" if mode == "custom_scale" else "mxfp8",
        "comm_dtype": "mxfp8",
    }
    shards = qkv if mode == "unaligned_batch" else tuple(x[:1, :2] for x in qkv)
    options = {"softmax_scale": 0.37} if mode == "custom_scale" else {}
    if mode == "old_sdk":
        sdk.usp_attention = lambda q, k, v, **kw: pytest.fail(
            "Block FP8 cannot substitute for MXFP8"
        )
    caplog.set_level("INFO", logger=ascend_fa.__name__)
    torch.testing.assert_close(run(shards, config, options=options), shards[0])
    assert quant.call_args.kwargs["precision"] == config["precision"]
    assert quant.call_count == len(shards[0])
    assert "USP backend=sglang" in caplog.text and "comm_dtype=none" in caplog.text
    assert any(rec.levelname == "WARNING" for rec in caplog.records)
    provider.assert_not_called()


def test_never_reuses_stale_positive_vote(monkeypatch, group, qkv, native, quant_sdk):
    sdk, provider, _ = quant_sdk
    sdk.MXFP8_USP_REUSE_ALGORITHM = "B"
    sdk.supports_mxfp8_usp_reuse = lambda *a, **kw: True
    shards = tuple(x.repeat(1, 16, 1, 1) for x in qkv)
    config = {"precision": "mxfp8", "comm_dtype": "mxfp8"}
    vote = Mock()
    monkeypatch.setattr(dist, "all_reduce", vote)
    run(shards, config)
    sdk.supports_mxfp8_usp_reuse = lambda *a, **kw: False
    with pytest.raises(RuntimeError, match="changed"):
        run(shards, config)
    provider.assert_called_once()
    vote.assert_called_once()


def test_build_with_only_e4m3_cannot_use_mxfp8_codec(group, qkv, native, quant_sdk):
    from typing import Literal

    sdk, provider, _ = quant_sdk

    def e4m3(
        q, k, v, *, comm_dtype: Literal["none", "fp8_e4m3"], comm_tensors=None, **kw
    ):
        return provider(q, k, v, comm_dtype=comm_dtype, **kw)

    sdk.usp_attention = e4m3
    run(qkv, {"precision": "bf16", "comm_dtype": "mxfp8"})
    assert provider.call_args.kwargs["comm_dtype"] == "none"
