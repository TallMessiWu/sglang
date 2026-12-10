# SPDX-License-Identifier: Apache-2.0
"""CPU/mock tests for NPU Ulysses low-bit (FP8 / INT8) communication quantization."""

from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.layers import usp as usp_mod
from sglang.multimodal_gen.runtime.layers.attention import layer as layer_mod
from sglang.multimodal_gen.runtime.layers.attention import npu_comm_quant as ncq
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(af, bf).item() / denom)


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = float(bf.norm().item())
    if denom == 0.0:
        return float((af - bf).norm().item())
    return float((af - bf).norm().item() / denom)


class TestRecordCodec:
    def test_record_bytes_and_ratio(self):
        assert ncq.SUPPORTED_COMM_QUANT_MODES == ("fp8", "int8")
        assert ncq.record_bytes(3, 128) == 396
        assert ncq.record_bytes(2, 128) == 264
        assert ncq.record_bytes(1, 128) == 132
        # 396 / (3 * 128 * 2) == 0.515625 (~51.56% of BF16)
        assert ncq.record_bytes(3, 128) / (3 * 128 * 2) == pytest.approx(0.515625)

    @pytest.mark.parametrize("mode", ["fp8", "int8"])
    @pytest.mark.parametrize("num_tensors", [1, 2, 3])
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_quantize_pack_dequantize_unpack_roundtrip(
        self, mode: str, num_tensors: int, dtype: torch.dtype
    ):
        gen = torch.Generator(device="cpu").manual_seed(42)
        tensors = tuple(
            torch.randn((2, 5, 4, 128), generator=gen, dtype=torch.float32).to(dtype)
            for _ in range(num_tensors)
        )
        records = ncq.quantize_pack_records(tensors, mode)
        assert records.dtype == torch.uint8
        assert records.shape == (2, 5, 4, ncq.record_bytes(num_tensors, 128))

        # Preallocated out buffer produces byte-identical records.
        out = torch.empty_like(records)
        ret = ncq.quantize_pack_records(tensors, mode, out=out)
        assert ret is out
        assert torch.equal(ret, records)

        restored = ncq.dequantize_unpack_records(
            records, num_tensors=num_tensors, head_dim=128, dtype=dtype, mode=mode
        )
        assert len(restored) == num_tensors
        for orig, dec in zip(tensors, restored):
            assert dec.shape == orig.shape
            assert dec.dtype == dtype
            assert _cosine_similarity(dec, orig) > 0.998
            assert _rel_rms(dec, orig) < 0.05

    @pytest.mark.parametrize("mode", ["fp8", "int8"])
    def test_zero_row_roundtrips_without_nan(self, mode: str):
        x = torch.zeros((1, 4, 2, 64), dtype=torch.bfloat16)
        x[0, 1, 0, 0] = 3.5
        records = ncq.quantize_pack_records((x,), mode)
        (dec,) = ncq.dequantize_unpack_records(
            records, num_tensors=1, head_dim=64, dtype=torch.bfloat16, mode=mode
        )
        assert torch.isfinite(dec).all()
        assert torch.equal(dec[0, 0], torch.zeros_like(dec[0, 0]))
        assert _cosine_similarity(dec, x) > 0.998


class TestCapabilityContract:
    def test_is_stream_capturing_safe_on_cpu(self):
        assert ncq.is_stream_capturing(torch.device("cpu")) is False

    def test_mode_supported_gates_npu_and_fp8_operator_capability(self):
        cpu_dev = torch.device("cpu")
        npu_dev = SimpleNamespace(type="npu")

        assert ncq.npu_comm_quant_mode_supported("int8", cpu_dev) is False
        assert ncq.npu_comm_quant_mode_supported("fp8", cpu_dev) is False
        assert ncq.npu_comm_quant_mode_supported("int4", npu_dev) is False

        # INT8 is supported on any NPU generation.
        with patch.object(ncq, "_npu_fp8_quant_supported", return_value=False):
            assert ncq.npu_comm_quant_mode_supported("int8", npu_dev) is True
            assert ncq.npu_comm_quant_mode_supported("fp8", npu_dev) is False

        # FP8 requires operator-registry FP8 quant support + torch.float8_e4m3fn.
        with patch.object(ncq, "_npu_fp8_quant_supported", return_value=True):
            assert ncq.npu_comm_quant_mode_supported("fp8", npu_dev) is True

    def test_npu_fp8_quant_supported_uses_operator_registry(self):
        import sys
        import types

        with patch.object(ncq, "is_npu", return_value=False):
            assert ncq._npu_fp8_quant_supported() is False

        sentinel_op = object()
        fake_quant_mod = types.ModuleType("sgl_kernel_npu.operators.quant")
        fake_quant_mod.dynamic_mx_quant = sentinel_op
        fake_ops_mod = types.ModuleType("sgl_kernel_npu.operators")
        fake_ops_mod.quant = fake_quant_mod
        fake_pkg_mod = types.ModuleType("sgl_kernel_npu")
        fake_pkg_mod.operators = fake_ops_mod

        fake_npu_utils = types.ModuleType("sglang.srt.hardware_backend.npu.utils")
        seen = []
        fake_npu_utils.is_npu_op_supported = lambda op: (seen.append(op) or True)

        with (
            patch.object(ncq, "is_npu", return_value=True),
            patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu": fake_pkg_mod,
                    "sgl_kernel_npu.operators": fake_ops_mod,
                    "sgl_kernel_npu.operators.quant": fake_quant_mod,
                    "sglang.srt.hardware_backend.npu.utils": fake_npu_utils,
                },
            ),
        ):
            assert ncq._npu_fp8_quant_supported() is True
            assert seen == [sentinel_op]


def _sdpa_attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
    ).transpose(1, 2)


def _run_emulated_ulysses(
    q_full: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    world: int,
    mode: str,
) -> tuple[torch.Tensor, list[tuple[str | None, torch.dtype, int]]]:
    """Run all ``world`` ranks through ``usp.ulysses_attention_in_format`` in-process."""
    q_shards = q_full.chunk(world, dim=1)
    k_shards = k_full.chunk(world, dim=1)
    v_shards = v_full.chunk(world, dim=1)
    head_dim = q_full.shape[-1]

    rank_local = threading.local()
    barrier = threading.Barrier(world)
    mailbox: list[torch.Tensor | None] = [None] * world
    wire_events: list[tuple[str | None, torch.dtype, int]] = []
    events_lock = threading.Lock()

    def emulated_a2a(send: torch.Tensor, role: str | None = None) -> torch.Tensor:
        r = rank_local.rank
        with events_lock:
            wire_events.append((role, send.dtype, send.nbytes))
        mailbox[r] = send.clone()
        barrier.wait()
        recv = torch.stack([mailbox[src][r] for src in range(world)], dim=0)
        barrier.wait()
        return recv

    def worker(rank: int) -> torch.Tensor:
        rank_local.rank = rank
        fmt = ncq.NpuLowBitExchangeFormat(
            _sdpa_attend, world=world, head_dim=head_dim, mode=mode
        )
        return usp_mod.ulysses_attention_in_format(
            fmt, q_shards[rank], k_shards[rank], v_shards[rank]
        )

    with (
        patch.object(usp_mod, "get_ulysses_parallel_world_size", return_value=world),
        patch.object(usp_mod, "_usp_all_to_all_single", side_effect=emulated_a2a),
        patch.object(ncq, "_usp_all_to_all_single", side_effect=emulated_a2a),
    ):
        with ThreadPoolExecutor(max_workers=world) as pool:
            rank_outputs = list(pool.map(worker, range(world)))

    return torch.cat(rank_outputs, dim=1), wire_events


class TestNpuUlyssesBidirectionalExchange:
    @pytest.mark.parametrize("mode", ["fp8", "int8"])
    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_emulated_multirank_bidirectional_exchange(
        self, mode: str, batch_size: int
    ):
        world, s_local, heads, head_dim = 2, 16, 4, 128
        s_global = world * s_local
        gen = torch.Generator(device="cpu").manual_seed(123 + batch_size)
        q = torch.randn((batch_size, s_global, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )
        k = torch.randn((batch_size, s_global, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )
        v = torch.randn((batch_size, s_global, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )

        expected = _sdpa_attend(q, k, v)
        actual, wire_events = _run_emulated_ulysses(q, k, v, world=world, mode=mode)

        assert actual.shape == expected.shape
        assert actual.dtype == torch.bfloat16
        assert _cosine_similarity(actual, expected) > 0.995
        assert _rel_rms(actual, expected) < 0.08

        # Both input QKV and output attention exchanges travel as uint8 at ~51.56% of BF16.
        in_events = [e for e in wire_events if e[0] == "usp_format_recv"]
        out_events = [e for e in wire_events if e[0] == "usp_npu_output_recv"]
        assert len(in_events) == world
        assert len(out_events) == world

        bf16_in_bytes_per_rank = 3 * batch_size * s_local * heads * head_dim * 2
        bf16_out_bytes_per_rank = batch_size * s_local * heads * head_dim * 2
        for _, dtype, nbytes in in_events:
            assert dtype == torch.uint8
            assert nbytes / bf16_in_bytes_per_rank == pytest.approx(0.515625)
        for _, dtype, nbytes in out_events:
            assert dtype == torch.uint8
            assert nbytes / bf16_out_bytes_per_rank == pytest.approx(0.515625)

    def test_exchange_output_returns_none_when_tokens_not_divisible_by_world(self):
        fmt = ncq.NpuLowBitExchangeFormat(_sdpa_attend, world=2, head_dim=128, mode="int8")
        # S_global = 15 is not divisible by world = 2 -> graceful fallback to BF16.
        out = torch.randn((1, 15, 2, 128), dtype=torch.bfloat16)
        assert fmt.exchange_output(out) is None


class TestNpuLowBitSupportsAndFallbacks:
    def _make_qkv(self, shape=(1, 8, 4, 128), dtype=torch.bfloat16):
        return tuple(torch.randn(shape, dtype=dtype) for _ in range(3))

    def test_supports_rejects_bad_shapes_dtypes_and_capture(self):
        q, k, v = self._make_qkv((1, 8, 4, 128))
        with patch.object(ncq, "npu_comm_quant_mode_supported", return_value=True):
            assert ncq.NpuLowBitExchangeFormat.supports(q, k, v, world=2, mode="int8")
            assert ncq.NpuLowBitExchangeFormat.supports(q, k, v, world=2, mode="fp8")

            # D % 4 != 0
            q_d, k_d, v_d = self._make_qkv((1, 8, 4, 66))
            assert not ncq.NpuLowBitExchangeFormat.supports(
                q_d, k_d, v_d, world=2, mode="int8"
            )
            # H % world != 0
            q_h, k_h, v_h = self._make_qkv((1, 8, 3, 128))
            assert not ncq.NpuLowBitExchangeFormat.supports(
                q_h, k_h, v_h, world=2, mode="int8"
            )
            # FP32 unsupported
            q_f, k_f, v_f = self._make_qkv((1, 8, 4, 128), dtype=torch.float32)
            assert not ncq.NpuLowBitExchangeFormat.supports(
                q_f, k_f, v_f, world=2, mode="int8"
            )
            # Stream capturing rejects low-bit exchange
            with patch.object(ncq, "is_stream_capturing", return_value=True):
                assert not ncq.NpuLowBitExchangeFormat.supports(
                    q, k, v, world=2, mode="int8"
                )

    def test_supports_respects_group_vote_for_heterogeneous_ranks(self):
        q, k, v = self._make_qkv((1, 8, 4, 128))
        fake_group = object()
        with (
            patch.object(ncq, "npu_comm_quant_mode_supported", return_value=True),
            patch.object(
                ncq, "ulysses_group_agrees", return_value=False
            ) as mock_vote,
        ):
            assert not ncq.NpuLowBitExchangeFormat.supports(
                q, k, v, world=2, mode="fp8", group=fake_group
            )
            mock_vote.assert_called_once_with("npu_comm_quant_fp8", True, q.device)


class TestUSPAttentionLayerDispatch:
    def _make_stub_usp(self):
        stub = object.__new__(layer_mod.USPAttention)
        stub.attn_impl = SimpleNamespace(
            forward=lambda q, k, v, metadata=None: _sdpa_attend(q, k, v)
        )
        return stub

    def test_default_none_bypasses_quantized_exchange(self):
        stub = self._make_stub_usp()
        q, k, v = (torch.randn((1, 8, 4, 128), dtype=torch.bfloat16) for _ in range(3))
        batch = SimpleNamespace(sampling_params=SamplingParams(prompt="p"), extra={})
        with (
            set_forward_context(0, None, forward_batch=batch),
            patch.object(layer_mod, "get_ulysses_parallel_world_size", return_value=2),
            patch.object(
                layer_mod,
                "get_sp_group",
                return_value=SimpleNamespace(ulysses_group="grp"),
            ),
            patch.object(ncq, "npu_comm_quant_mode_supported", return_value=True),
        ):
            assert stub._forward_in_qkv_format(q, k, v) is None

    @pytest.mark.parametrize("mode", ["fp8", "int8"])
    def test_npu_dispatch_uses_npu_low_bit_exchange_format(self, mode: str):
        stub = self._make_stub_usp()
        q, k, v = (torch.randn((1, 8, 4, 128), dtype=torch.bfloat16) for _ in range(3))
        batch = SimpleNamespace(
            sampling_params=SamplingParams(prompt="p", ulysses_comm_quantization=mode),
            extra={},
        )
        captured_fmt = []

        def fake_in_format(fmt, q_in, k_in, v_in):
            captured_fmt.append(fmt)
            return q_in

        with (
            set_forward_context(0, None, forward_batch=batch),
            patch.object(layer_mod, "get_ulysses_parallel_world_size", return_value=2),
            patch.object(
                layer_mod,
                "get_sp_group",
                return_value=SimpleNamespace(ulysses_group="grp"),
            ),
            patch.object(ncq, "npu_comm_quant_mode_supported", return_value=True),
            patch.object(ncq, "ulysses_group_agrees", return_value=True),
            patch.object(
                layer_mod, "ulysses_attention_in_format", side_effect=fake_in_format
            ),
        ):
            out = stub._forward_in_qkv_format(q, k, v)
            assert out is q
            assert len(captured_fmt) == 1
            assert isinstance(captured_fmt[0], ncq.NpuLowBitExchangeFormat)
            assert captured_fmt[0].mode == mode

    def test_npu_dispatch_falls_back_to_bf16_when_mode_unsupported(self):
        stub = self._make_stub_usp()
        q, k, v = (torch.randn((1, 8, 4, 128), dtype=torch.bfloat16) for _ in range(3))
        batch = SimpleNamespace(
            sampling_params=SamplingParams(prompt="p", ulysses_comm_quantization="fp8"),
            extra={},
        )
        with (
            set_forward_context(0, None, forward_batch=batch),
            patch.object(layer_mod, "get_ulysses_parallel_world_size", return_value=2),
            patch.object(
                layer_mod,
                "get_sp_group",
                return_value=SimpleNamespace(ulysses_group="grp"),
            ),
            patch.object(ncq, "npu_comm_quant_mode_supported", return_value=False),
            patch.object(ncq, "ulysses_group_agrees", return_value=False),
        ):
            assert stub._forward_in_qkv_format(q, k, v) is None


class TestOpenAIParameterPassThrough:
    def test_video_and_image_api_passthrough_supports_int8_and_fp8(self):
        from sglang.multimodal_gen.runtime.entrypoints.openai import (
            image_api,
            video_api,
        )

        assert "ulysses_comm_quantization" in video_api._MULTIPART_EXTRA_FORM_FIELDS
        for mode in ("fp8", "int8"):
            req = SimpleNamespace(model_extra={"ulysses_comm_quantization": mode})
            val = image_api.request_extra_value(req, "ulysses_comm_quantization")
            assert val == mode
            params = SamplingParams(prompt="p", ulysses_comm_quantization=val)
            assert params.ulysses_comm_quantization == mode
