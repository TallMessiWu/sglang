# SPDX-License-Identifier: Apache-2.0
"""CPU/mock tests for NPU Ring-SP KV P2P low-bit (FP8 / INT8) communication quantization."""

from concurrent.futures import ThreadPoolExecutor
import math
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.openai import image_api, video_api
from sglang.multimodal_gen.runtime.layers import usp as usp_mod
from sglang.multimodal_gen.runtime.layers.attention import layer as layer_mod
from sglang.multimodal_gen.runtime.layers.attention import npu_comm_quant as ncq
from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
    AscendFAImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionImpl,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context


class TestRingCommQuantConfig:
    def test_sampling_params_validation(self):
        assert SamplingParams(prompt="p").ring_comm_quantization is None
        assert (
            SamplingParams(
                prompt="p", ring_comm_quantization="fp8"
            ).ring_comm_quantization
            == "fp8"
        )
        assert (
            SamplingParams(
                prompt="p", ring_comm_quantization="fp8", quality="high"
            ).ring_comm_quantization
            == "fp8"
        )
        assert (
            SamplingParams(
                prompt="p", ring_comm_quantization="int8"
            ).ring_comm_quantization
            == "int8"
        )
        assert (
            SamplingParams(
                prompt="p", ring_comm_quantization="int8", quality="high"
            ).ring_comm_quantization
            == "int8"
        )
        with pytest.raises(ValueError):
            SamplingParams(prompt="p", ring_comm_quantization="int4")
        with pytest.raises(ValueError):
            SamplingParams(prompt="p", ring_comm_quantization="fp8", quality="exact")
        with pytest.raises(ValueError):
            SamplingParams(prompt="p", ring_comm_quantization="int8", quality="exact")

    def test_request_ring_comm_quantization_switch(self):
        assert ncq.request_ring_comm_quantization() is None
        for value in (None, "fp8", "int8"):
            batch = SimpleNamespace(
                sampling_params=SimpleNamespace(ring_comm_quantization=value)
            )
            with set_forward_context(0, None, forward_batch=batch):
                assert ncq.request_ring_comm_quantization() == value
        with set_forward_context(0, None):
            assert ncq.request_ring_comm_quantization() is None

    def test_openai_video_api_forwards_ring_comm_quantization(self):
        assert "ring_comm_quantization" in video_api._MULTIPART_EXTRA_FORM_FIELDS
        req = video_api.VideoGenerationsRequest(
            prompt="a cat running",
            ring_comm_quantization="int8",
        )
        captured = {}

        def fake_build_sampling_params(request_id, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(**kwargs)

        with (
            patch.object(video_api, "get_global_server_args", return_value=SimpleNamespace()),
            patch.object(
                video_api, "resolve_sampling_params_cls", return_value=SamplingParams
            ),
            patch.object(video_api, "request_model_kwargs", return_value={}),
            patch.object(
                video_api, "build_sampling_params", side_effect=fake_build_sampling_params
            ),
        ):
            video_api._build_video_sampling_params("req-1", req)
        assert captured["ring_comm_quantization"] == "int8"

    def test_openai_image_api_forwards_ring_comm_quantization(self):
        import inspect

        src = inspect.getsource(image_api)
        assert "ring_comm_quantization" in src


class _DummyLseAttnImpl:
    """Minimal attention impl supporting 4D forward(..., return_softmax_lse=True) and 3D chunk."""

    def forward(self, q, k, v, attn_metadata=None, return_softmax_lse=False):
        raise NotImplementedError

    def forward_ring_kv_chunk(self, q, k, v):
        raise NotImplementedError


class TestRingCapabilityContract:
    def test_ring_group_agrees_votes_and_caches(self):
        fake_pg = object()
        sp_group = SimpleNamespace(ring_group=fake_pg)
        calls = []

        def fake_all_reduce(tensor, op=None, group=None):
            calls.append((int(tensor.item()), op, group))
            tensor.fill_(0)  # simulate a peer voting False

        with (
            patch.object(usp_mod, "get_sp_group", return_value=sp_group),
            patch.object(usp_mod.dist, "all_reduce", side_effect=fake_all_reduce),
            patch.dict(usp_mod._GROUP_AGREEMENT, {}, clear=True),
        ):
            assert (
                usp_mod.ring_group_agrees("test_key", True, torch.device("cpu"))
                is False
            )
            # Second call uses cached vote without another collective.
            assert (
                usp_mod.ring_group_agrees("test_key", True, torch.device("cpu"))
                is False
            )
        assert len(calls) == 1
        assert calls[0][2] is fake_pg

    def test_capability_contract_rejections_fall_back_safely(self):
        q = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
        k = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
        v = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
        impl = _DummyLseAttnImpl()

        with (
            patch.object(ncq, "npu_comm_quant_mode_supported", return_value=True),
            patch.object(usp_mod, "ring_group_agrees", return_value=True),
            patch.object(usp_mod, "_is_stream_capturing", return_value=False),
        ):
            # Happy path
            assert usp_mod._can_use_ring_comm_quant(
                q, k, v, impl, "int8", is_causal=False, dropout_p=0.0
            )
            # None / invalid mode
            assert not usp_mod._can_use_ring_comm_quant(
                q, k, v, impl, None, is_causal=False, dropout_p=0.0
            )
            assert not usp_mod._can_use_ring_comm_quant(
                q, k, v, impl, "int4", is_causal=False, dropout_p=0.0
            )
            # Causal / dropout
            assert not usp_mod._can_use_ring_comm_quant(
                q, k, v, impl, "int8", is_causal=True, dropout_p=0.0
            )
            assert not usp_mod._can_use_ring_comm_quant(
                q, k, v, impl, "int8", is_causal=False, dropout_p=0.1
            )
            # Head dim not multiple of 4
            k_bad = torch.randn(1, 8, 4, 126, dtype=torch.bfloat16)
            v_bad = torch.randn(1, 8, 4, 126, dtype=torch.bfloat16)
            assert not usp_mod._can_use_ring_comm_quant(
                q, k_bad, v_bad, impl, "int8", is_causal=False, dropout_p=0.0
            )
            # FP32 dtype rejected
            k_f32 = k.float()
            v_f32 = v.float()
            assert not usp_mod._can_use_ring_comm_quant(
                q.float(), k_f32, v_f32, impl, "int8", is_causal=False, dropout_p=0.0
            )
            # K/V shape mismatch
            assert not usp_mod._can_use_ring_comm_quant(
                q, k, v[:, :4], impl, "int8", is_causal=False, dropout_p=0.0
            )

        # Stream capturing rejected
        with (
            patch.object(ncq, "npu_comm_quant_mode_supported", return_value=True),
            patch.object(usp_mod, "ring_group_agrees", return_value=True),
            patch.object(usp_mod, "_is_stream_capturing", return_value=True),
        ):
            assert not usp_mod._can_use_ring_comm_quant(
                q, k, v, impl, "int8", is_causal=False, dropout_p=0.0
            )

        # Unsupported NPU mode (e.g. fp8 on non-950)
        with (
            patch.object(ncq, "npu_comm_quant_mode_supported", return_value=False),
            patch.object(usp_mod, "ring_group_agrees", side_effect=lambda k, ok, d: ok),
        ):
            assert not usp_mod._can_use_ring_comm_quant(
                q, k, v, impl, "fp8", is_causal=False, dropout_p=0.0
            )

        # Heterogeneous ring group disagreement
        with (
            patch.object(ncq, "npu_comm_quant_mode_supported", return_value=True),
            patch.object(usp_mod, "ring_group_agrees", return_value=False),
        ):
            assert not usp_mod._can_use_ring_comm_quant(
                q, k, v, impl, "int8", is_causal=False, dropout_p=0.0
            )

        # torch.compiler.is_compiling() rejected
        with (
            patch.object(ncq, "npu_comm_quant_mode_supported", return_value=True),
            patch.object(usp_mod, "ring_group_agrees", return_value=True),
            patch.object(usp_mod, "_is_stream_capturing", return_value=False),
            patch.object(torch.compiler, "is_compiling", return_value=True),
        ):
            assert not usp_mod._can_use_ring_comm_quant(
                q, k, v, impl, "int8", is_causal=False, dropout_p=0.0
            )

        # AscendFAImpl: MindIE-SD quantized FA executor & MXFP8 scheme reject LSE,
        # while standard BF16 AscendFAImpl accepts it via supports_ring_lse().
        sd_impl = object.__new__(AscendFAImpl)
        sd_impl._quant_scheme = None
        sd_impl._resolve_metadata = lambda m: SimpleNamespace(precision="fp8")
        sd_impl._get_sd_executor = lambda m: object()

        mxfp8_impl = object.__new__(AscendFAImpl)
        mxfp8_impl._quant_scheme = "MXFP8"
        mxfp8_impl._resolve_metadata = lambda m: None
        mxfp8_impl._get_sd_executor = lambda m: None

        bf16_ascend_impl = object.__new__(AscendFAImpl)
        bf16_ascend_impl._quant_scheme = None
        bf16_ascend_impl._resolve_metadata = lambda m: None
        bf16_ascend_impl._get_sd_executor = lambda m: None

        # Non-ring AttentionImpl subclasses: missing forward_ring_kv_chunk (3D)
        # or forward() without return_softmax_lse (4D) must fall back safely.
        class _NonRingAttentionImpl(AttentionImpl):
            def __init__(self):
                pass

            def forward(self, query, key, value, attn_metadata):
                raise NotImplementedError

        non_ring_impl = _NonRingAttentionImpl()
        q_3d = torch.randn(8, 4, 128, dtype=torch.bfloat16)
        k_3d = torch.randn(8, 4, 128, dtype=torch.bfloat16)
        v_3d = torch.randn(8, 4, 128, dtype=torch.bfloat16)

        with (
            patch.object(ncq, "npu_comm_quant_mode_supported", return_value=True),
            patch.object(usp_mod, "ring_group_agrees", return_value=True),
            patch.object(usp_mod, "_is_stream_capturing", return_value=False),
        ):
            assert not usp_mod._can_use_ring_comm_quant(
                q, k, v, sd_impl, "int8", is_causal=False, dropout_p=0.0
            )
            assert not usp_mod._can_use_ring_comm_quant(
                q, k, v, mxfp8_impl, "int8", is_causal=False, dropout_p=0.0
            )
            assert usp_mod._can_use_ring_comm_quant(
                q, k, v, bf16_ascend_impl, "int8", is_causal=False, dropout_p=0.0
            )
            assert not usp_mod._can_use_ring_comm_quant(
                q, k, v, non_ring_impl, "int8", is_causal=False, dropout_p=0.0
            )
            assert not usp_mod._can_use_ring_comm_quant(
                q_3d, k_3d, v_3d, non_ring_impl, "int8", is_causal=False, dropout_p=0.0
            )

    @pytest.mark.parametrize("ndim", [3, 4])
    @pytest.mark.parametrize("return_lse", [False, True])
    def test_ring_attention_quantized_empty_seq_len_safe(
        self, ndim: int, return_lse: bool
    ):
        shape = (4, 2, 64) if ndim == 3 else (2, 4, 2, 64)
        q = torch.randn(shape, dtype=torch.bfloat16)
        k = torch.randn(shape, dtype=torch.bfloat16)
        v = torch.randn(shape, dtype=torch.bfloat16)
        impl = _DummyLseAttnImpl()

        res = usp_mod._ring_attention_quantized(
            q,
            k,
            v,
            attn_impl=impl,
            real_seq_len=0,
            ring_ws=2,
            mode="int8",
            return_softmax_lse=return_lse,
        )
        if return_lse:
            out, lse = res
            expected_lse_shape = (2, 4) if ndim == 3 else (2, 2, 4)
            assert lse.shape == expected_lse_shape
            assert lse.dtype == torch.float32
            assert torch.isneginf(lse).all()
        else:
            out = res
        assert out.shape == q.shape
        assert out.dtype == q.dtype
        assert torch.equal(out, torch.zeros_like(q))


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


def _exact_sdpa_with_lse(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference attention returning ``(out [B, S_q, H, D], lse [B, H, S_q])``."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    qf = q.float().transpose(1, 2)  # [B, H, S_q, D]
    kf = k.float().transpose(1, 2)  # [B, H, S_k, D]
    vf = v.float().transpose(1, 2)  # [B, H, S_k, D]
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    lse = torch.logsumexp(scores, dim=-1)  # [B, H, S_q]
    probs = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(probs, vf).transpose(1, 2).to(q.dtype)
    return out, lse


class _RefLseAttnImpl:
    """Reference LSE-capable attention impl recording compute events for overlap checks."""

    def __init__(self, event_hook=None):
        self._event_hook = event_hook

    def forward(self, q, k, v, attn_metadata=None, return_softmax_lse=False):
        if self._event_hook is not None:
            self._event_hook("attn_compute")
        out, lse = _exact_sdpa_with_lse(q, k, v)
        if return_softmax_lse:
            return out, lse
        return out

    def forward_ring_kv_chunk(self, q, k, v):
        if self._event_hook is not None:
            self._event_hook("attn_compute")
        out4, lse4 = _exact_sdpa_with_lse(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        )
        return out4.squeeze(0), lse4.squeeze(0)


def _run_emulated_ring(
    ring_ws: int,
    worker_fn,
) -> tuple[list, list[tuple[int, torch.dtype, int]], dict[int, list[str]]]:
    """Run ``ring_ws`` threads with emulated async ``batch_isend_irecv`` P2P rotation."""
    rank_local = threading.local()
    barrier = threading.Barrier(ring_ws)
    mailbox: dict[int, torch.Tensor] = {}
    wire_events: list[tuple[int, torch.dtype, int]] = []
    timelines: dict[int, list[str]] = {r: [] for r in range(ring_ws)}
    lock = threading.Lock()
    fake_pg = object()
    sp_group = SimpleNamespace(ring_group=fake_pg)

    class _FakeP2POp:
        def __init__(self, op, tensor, peer, group=None):
            self.op = op
            self.tensor = tensor
            self.peer = peer
            self.group = group

    class _FakeWork:
        def __init__(self, recv_tensor: torch.Tensor, peer: int, rank: int):
            self._recv_tensor = recv_tensor
            self._peer = peer
            self._rank = rank

        def wait(self):
            with lock:
                timelines[self._rank].append("p2p_wait")
            barrier.wait()
            self._recv_tensor.copy_(mailbox[self._peer])
            barrier.wait()

    def fake_batch_isend_irecv(ops):
        r = rank_local.rank
        with lock:
            timelines[r].append("p2p_issue")
        recv_op = None
        for op in ops:
            if op.op is torch.distributed.isend:
                with lock:
                    wire_events.append((r, op.tensor.dtype, op.tensor.nbytes))
                mailbox[r] = op.tensor.clone()
            elif op.op is torch.distributed.irecv:
                recv_op = op
        assert recv_op is not None
        return [_FakeWork(recv_op.tensor, recv_op.peer, r)]

    def record_event(name: str):
        r = rank_local.rank
        with lock:
            timelines[r].append(name)

    def _entry(rank: int):
        rank_local.rank = rank
        return worker_fn(rank, record_event)

    with (
        patch.object(usp_mod, "get_sp_group", return_value=sp_group),
        patch.object(
            usp_mod, "get_ring_ctx", side_effect=lambda: (ring_ws, rank_local.rank)
        ),
        patch.object(
            torch.distributed, "get_global_rank", side_effect=lambda pg, r: r
        ),
        patch.object(torch.distributed, "P2POp", _FakeP2POp),
        patch.object(
            torch.distributed, "batch_isend_irecv", side_effect=fake_batch_isend_irecv
        ),
        patch.object(ncq, "npu_comm_quant_mode_supported", return_value=True),
        patch.object(usp_mod, "ring_group_agrees", return_value=True),
        patch.object(usp_mod, "_is_stream_capturing", return_value=False),
    ):
        with ThreadPoolExecutor(max_workers=ring_ws) as pool:
            results = list(pool.map(_entry, range(ring_ws)))
    return results, wire_events, timelines


class TestRingDenseQuantizedP2P:
    @pytest.mark.parametrize("ring_ws", [2, 4])
    @pytest.mark.parametrize("mode", ["fp8", "int8"])
    def test_dense_ring_attn_quantized_accuracy_bytes_and_overlap(
        self, ring_ws: int, mode: str
    ):
        gen = torch.Generator(device="cpu").manual_seed(100 + ring_ws)
        batch, seq_local, heads, head_dim = 2, 16, 4, 128
        seq_total = seq_local * ring_ws
        q_full = torch.randn(
            (batch, seq_total, heads, head_dim), generator=gen, dtype=torch.float32
        ).to(torch.bfloat16)
        k_full = torch.randn(
            (batch, seq_total, heads, head_dim), generator=gen, dtype=torch.float32
        ).to(torch.bfloat16)
        v_full = torch.randn(
            (batch, seq_total, heads, head_dim), generator=gen, dtype=torch.float32
        ).to(torch.bfloat16)

        ref_out, _ = _exact_sdpa_with_lse(q_full, k_full, v_full)

        q_shards = q_full.chunk(ring_ws, dim=1)
        k_shards = k_full.chunk(ring_ws, dim=1)
        v_shards = v_full.chunk(ring_ws, dim=1)

        def worker(rank: int, record_event):
            impl = _RefLseAttnImpl(event_hook=record_event)
            return usp_mod.ring_attn(
                q_shards[rank],
                k_shards[rank],
                v_shards[rank],
                attn_impl=impl,
                comm_quantization=mode,
            )

        out_shards, wire_events, timelines = _run_emulated_ring(ring_ws, worker)
        got_out = torch.cat(out_shards, dim=1)

        # 1. Wire bytes: uint8 at 51.5625% of BF16 (2*(128+4) / (2*128*2))
        bf16_kv_bytes = k_shards[0].nbytes + v_shards[0].nbytes
        assert len(wire_events) == ring_ws * (ring_ws - 1)
        for _rank, dtype, nbytes in wire_events:
            assert dtype == torch.uint8
            assert nbytes / bf16_kv_bytes == pytest.approx(0.515625)

        # 2. Overlap contract: on every non-final step, p2p_issue happens BEFORE
        # attn_compute, which happens BEFORE p2p_wait.
        expected_timeline = (
            ["p2p_issue", "attn_compute", "p2p_wait"] * (ring_ws - 1)
            + ["attn_compute"]
        )
        for rank in range(ring_ws):
            assert timelines[rank] == expected_timeline

        # 3. Numerical accuracy vs 16-bit full attention reference
        assert got_out.dtype == torch.bfloat16
        assert _cosine_similarity(got_out, ref_out) > 0.995
        assert _rel_rms(got_out, ref_out) < 0.08

    @pytest.mark.parametrize("mode", ["fp8", "int8"])
    def test_dense_ring_attn_return_softmax_lse_merges_with_replicated_kv(
        self, mode: str
    ):
        ring_ws = 2
        gen = torch.Generator(device="cpu").manual_seed(77)
        batch, seq_local, rep_len, heads, head_dim = 1, 12, 6, 4, 128
        q_full = torch.randn(
            (batch, seq_local * ring_ws, heads, head_dim), generator=gen
        ).to(torch.bfloat16)
        k_shard_full = torch.randn(
            (batch, seq_local * ring_ws, heads, head_dim), generator=gen
        ).to(torch.bfloat16)
        v_shard_full = torch.randn(
            (batch, seq_local * ring_ws, heads, head_dim), generator=gen
        ).to(torch.bfloat16)
        k_rep = torch.randn((batch, rep_len, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )
        v_rep = torch.randn((batch, rep_len, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )

        ref_out, _ = _exact_sdpa_with_lse(
            q_full,
            torch.cat([k_shard_full, k_rep], dim=1),
            torch.cat([v_shard_full, v_rep], dim=1),
        )

        q_shards = q_full.chunk(ring_ws, dim=1)
        k_shards = k_shard_full.chunk(ring_ws, dim=1)
        v_shards = v_shard_full.chunk(ring_ws, dim=1)

        def worker(rank: int, record_event):
            impl = _RefLseAttnImpl(event_hook=record_event)
            out_ring, lse_ring = usp_mod.ring_attn(
                q_shards[rank],
                k_shards[rank],
                v_shards[rank],
                attn_impl=impl,
                return_softmax_lse=True,
                comm_quantization=mode,
            )
            assert lse_ring.shape == (batch, heads, seq_local)
            out_rep, lse_rep = impl.forward(
                q_shards[rank], k_rep, v_rep, return_softmax_lse=True
            )
            return usp_mod._merge_attention_partials(
                out_ring, lse_ring, out_rep, lse_rep
            ).to(q_shards[rank].dtype)

        merged_shards, _, _ = _run_emulated_ring(ring_ws, worker)
        got_out = torch.cat(merged_shards, dim=1)
        assert _cosine_similarity(got_out, ref_out) > 0.995
        assert _rel_rms(got_out, ref_out) < 0.08

    def test_dense_ring_attn_none_uses_untouched_16bit_path(self):
        q = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
        k = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
        v = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
        impl = _RefLseAttnImpl()
        fake_pg = object()
        sp_group = SimpleNamespace(ring_group=fake_pg)
        called_templated = []

        def fake_templated(**kwargs):
            called_templated.append(kwargs)
            out_bhsd = kwargs["query"].clone()
            lse = torch.zeros(1, 4, 8, dtype=torch.float32)
            return out_bhsd, lse

        with (
            patch.object(usp_mod, "get_sp_group", return_value=sp_group),
            patch(
                "torch.distributed.tensor.experimental._attention._templated_ring_attention",
                side_effect=fake_templated,
            ),
        ):
            out = usp_mod.ring_attn(q, k, v, attn_impl=impl, comm_quantization=None)
        assert len(called_templated) == 1
        assert torch.equal(out, q)

    def test_dense_ring_attn_falls_back_to_16bit_when_contract_rejected(self):
        q = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
        k = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
        v = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
        impl = _RefLseAttnImpl()
        fake_pg = object()
        sp_group = SimpleNamespace(ring_group=fake_pg)
        called_templated = []

        def fake_templated(**kwargs):
            called_templated.append(kwargs)
            return kwargs["query"].clone(), torch.zeros(1, 4, 8, dtype=torch.float32)

        with (
            patch.object(usp_mod, "get_sp_group", return_value=sp_group),
            patch(
                "torch.distributed.tensor.experimental._attention._templated_ring_attention",
                side_effect=fake_templated,
            ),
        ):
            out = usp_mod.ring_attn(
                q, k, v, attn_impl=impl, is_causal=True, comm_quantization="int8"
            )
        assert len(called_templated) == 1
        assert torch.equal(out, q)


class TestRingVarlenQuantizedP2P:
    @pytest.mark.parametrize("mode", ["fp8", "int8"])
    def test_varlen_3d_tail_pad_and_empty_chunk_skip(self, mode: str):
        ring_ws = 4
        ring_chunk_len = 16
        real_seq_len = 38  # rank0:16, rank1:16, rank2:6+10pad, rank3:0+16pad
        heads, head_dim = 4, 128

        gen = torch.Generator(device="cpu").manual_seed(2025)
        q_real = torch.randn((real_seq_len, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )
        k_real = torch.randn((real_seq_len, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )
        v_real = torch.randn((real_seq_len, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )

        ref_out, _ = _exact_sdpa_with_lse(
            q_real.unsqueeze(0), k_real.unsqueeze(0), v_real.unsqueeze(0)
        )
        ref_out = ref_out.squeeze(0)

        total_padded = ring_ws * ring_chunk_len
        q_pad = torch.zeros((total_padded, heads, head_dim), dtype=torch.bfloat16)
        k_pad = torch.full((total_padded, heads, head_dim), 1e3, dtype=torch.bfloat16)
        v_pad = torch.full((total_padded, heads, head_dim), 1e3, dtype=torch.bfloat16)
        q_pad[:real_seq_len] = q_real
        k_pad[:real_seq_len] = k_real
        v_pad[:real_seq_len] = v_real

        q_shards = q_pad.chunk(ring_ws, dim=0)
        k_shards = k_pad.chunk(ring_ws, dim=0)
        v_shards = v_pad.chunk(ring_ws, dim=0)

        def worker(rank: int, record_event):
            impl = _RefLseAttnImpl(event_hook=record_event)
            return usp_mod._ring_attention_varlen(
                q_shards[rank],
                k_shards[rank],
                v_shards[rank],
                attn_impl=impl,
                real_seq_len=real_seq_len,
                ring_ws=ring_ws,
                comm_quantization=mode,
            )

        out_shards, wire_events, timelines = _run_emulated_ring(ring_ws, worker)
        got_real = torch.cat(out_shards, dim=0)[:real_seq_len]

        # Wire bytes: uint8 at 51.5625% of BF16
        bf16_kv_bytes = k_shards[0].nbytes + v_shards[0].nbytes
        assert len(wire_events) == ring_ws * (ring_ws - 1)
        for _rank, dtype, nbytes in wire_events:
            assert dtype == torch.uint8
            assert nbytes / bf16_kv_bytes == pytest.approx(0.515625)

        # Rank 3's all-padding chunk is skipped on every rank -> exactly 3 compute calls
        for rank in range(ring_ws):
            assert timelines[rank].count("attn_compute") == 3

        assert torch.isfinite(got_real).all()
        assert _cosine_similarity(got_real, ref_out) > 0.995
        assert _rel_rms(got_real, ref_out) < 0.08

    def test_varlen_3d_none_stays_on_16bit_path(self):
        ring_ws = 2
        ring_chunk_len = 8
        real_seq_len = 12
        heads, head_dim = 4, 128

        gen = torch.Generator(device="cpu").manual_seed(99)
        q_pad = torch.randn((ring_ws * ring_chunk_len, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )
        k_pad = torch.randn((ring_ws * ring_chunk_len, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )
        v_pad = torch.randn((ring_ws * ring_chunk_len, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )

        q_shards = q_pad.chunk(ring_ws, dim=0)
        k_shards = k_pad.chunk(ring_ws, dim=0)
        v_shards = v_pad.chunk(ring_ws, dim=0)

        def worker(rank: int, record_event):
            impl = _RefLseAttnImpl(event_hook=record_event)
            return usp_mod._ring_attention_varlen(
                q_shards[rank],
                k_shards[rank],
                v_shards[rank],
                attn_impl=impl,
                real_seq_len=real_seq_len,
                ring_ws=ring_ws,
                comm_quantization=None,
            )

        out_shards, wire_events, _ = _run_emulated_ring(ring_ws, worker)
        bf16_kv_bytes = k_shards[0].nbytes + v_shards[0].nbytes
        assert len(wire_events) == ring_ws * (ring_ws - 1)
        for _rank, dtype, nbytes in wire_events:
            assert dtype == torch.bfloat16
            assert nbytes == bf16_kv_bytes

        # Byte-exact match with calling without comm_quantization kwarg
        def worker_default(rank: int, record_event):
            impl = _RefLseAttnImpl(event_hook=record_event)
            return usp_mod._ring_attention_varlen(
                q_shards[rank],
                k_shards[rank],
                v_shards[rank],
                attn_impl=impl,
                real_seq_len=real_seq_len,
                ring_ws=ring_ws,
            )

        default_shards, _, _ = _run_emulated_ring(ring_ws, worker_default)
        for a, b in zip(out_shards, default_shards):
            assert torch.equal(a, b)


class TestHybridUlyssesRingAndLayerWiring:
    @staticmethod
    def _make_stub_usp_attention(impl) -> layer_mod.USPAttention:
        attn = object.__new__(layer_mod.USPAttention)
        torch.nn.Module.__init__(attn)
        attn.attn_impl = impl
        attn.causal = False
        attn.dropout_p = 0.0
        attn.skip_sequence_parallel = False
        attn.enable_packed_qkv_input_a2a = False
        attn.sp_attention_mode = "ulysses"
        return attn

    @pytest.mark.parametrize("mode", ["fp8", "int8"])
    def test_hybrid_ulysses_x_ring_usp_attention_forward(self, mode: str):
        ulysses_ws = 2
        ring_ws = 2
        total_ranks = ulysses_ws * ring_ws
        batch, seq_local, heads, head_dim = 1, 8, 4, 128
        seq_total = seq_local * total_ranks

        gen = torch.Generator(device="cpu").manual_seed(314)
        q_full = torch.randn((batch, seq_total, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )
        k_full = torch.randn((batch, seq_total, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )
        v_full = torch.randn((batch, seq_total, heads, head_dim), generator=gen).to(
            torch.bfloat16
        )
        ref_out, _ = _exact_sdpa_with_lse(q_full, k_full, v_full)

        # Shard layout: global_rank = ring_rank * ulysses_ws + ulysses_rank
        q_shards = q_full.chunk(total_ranks, dim=1)
        k_shards = k_full.chunk(total_ranks, dim=1)
        v_shards = v_full.chunk(total_ranks, dim=1)

        rank_local = threading.local()
        ulysses_barriers = [threading.Barrier(ulysses_ws) for _ in range(ring_ws)]
        ulysses_mailboxes = [[None] * ulysses_ws for _ in range(ring_ws)]
        ring_barriers = [threading.Barrier(ring_ws) for _ in range(ulysses_ws)]
        ring_mailboxes = [{} for _ in range(ulysses_ws)]
        ring_wire_events: list[tuple[int, torch.dtype, int]] = []
        lock = threading.Lock()

        ring_pgs = [object() for _ in range(ulysses_ws)]
        ulysses_pgs = [object() for _ in range(ring_ws)]

        def get_sp_group_for_rank():
            return SimpleNamespace(
                ulysses_group=ulysses_pgs[rank_local.ring_rank],
                ring_group=ring_pgs[rank_local.ulysses_rank],
                ulysses_shm_handle=None,
            )

        def fake_a2a(send: torch.Tensor, role: str | None = None) -> torch.Tensor:
            rr = rank_local.ring_rank
            ur = rank_local.ulysses_rank
            send_chunks = send.contiguous().view(ulysses_ws, -1)
            ulysses_mailboxes[rr][ur] = send_chunks.clone()
            ulysses_barriers[rr].wait()
            recv = torch.cat(
                [ulysses_mailboxes[rr][src][ur] for src in range(ulysses_ws)], dim=0
            ).reshape(send.shape)
            ulysses_barriers[rr].wait()
            return recv

        class _FakeP2POp:
            def __init__(self, op, tensor, peer, group=None):
                self.op = op
                self.tensor = tensor
                self.peer = peer
                self.group = group

        class _FakeWork:
            def __init__(self, recv_tensor, peer_ring_rank, ulysses_rank):
                self._recv_tensor = recv_tensor
                self._peer_ring_rank = peer_ring_rank
                self._ulysses_rank = ulysses_rank

            def wait(self):
                ur = self._ulysses_rank
                ring_barriers[ur].wait()
                self._recv_tensor.copy_(ring_mailboxes[ur][self._peer_ring_rank])
                ring_barriers[ur].wait()

        def fake_batch_isend_irecv(ops):
            rr = rank_local.ring_rank
            ur = rank_local.ulysses_rank
            recv_op = None
            for op in ops:
                if op.op is torch.distributed.isend:
                    with lock:
                        ring_wire_events.append(
                            (rank_local.global_rank, op.tensor.dtype, op.tensor.nbytes)
                        )
                    ring_mailboxes[ur][rr] = op.tensor.clone()
                elif op.op is torch.distributed.irecv:
                    recv_op = op
            assert recv_op is not None
            return [_FakeWork(recv_op.tensor, recv_op.peer, ur)]

        def worker(global_rank: int):
            rank_local.global_rank = global_rank
            rank_local.ring_rank = global_rank // ulysses_ws
            rank_local.ulysses_rank = global_rank % ulysses_ws
            attn = self._make_stub_usp_attention(_RefLseAttnImpl())
            batch_ctx = SimpleNamespace(
                sampling_params=SimpleNamespace(
                    ring_comm_quantization=mode,
                    ulysses_comm_quantization=None,
                )
            )
            with set_forward_context(0, None, forward_batch=batch_ctx):
                return attn.forward(
                    q_shards[global_rank],
                    k_shards[global_rank],
                    v_shards[global_rank],
                )

        with (
            patch.object(layer_mod, "get_ulysses_parallel_world_size", return_value=ulysses_ws),
            patch.object(layer_mod, "get_ring_parallel_world_size", return_value=ring_ws),
            patch.object(layer_mod, "get_sequence_parallel_world_size", return_value=total_ranks),
            patch.object(usp_mod, "get_ulysses_parallel_world_size", return_value=ulysses_ws),
            patch.object(usp_mod, "get_sp_group", side_effect=get_sp_group_for_rank),
            patch.object(
                usp_mod,
                "get_ring_ctx",
                side_effect=lambda: (ring_ws, rank_local.ring_rank),
            ),
            patch.object(usp_mod, "_usp_all_to_all_single", side_effect=fake_a2a),
            patch.object(
                torch.distributed, "get_global_rank", side_effect=lambda pg, r: r
            ),
            patch.object(torch.distributed, "P2POp", _FakeP2POp),
            patch.object(
                torch.distributed, "batch_isend_irecv", side_effect=fake_batch_isend_irecv
            ),
            patch.object(ncq, "npu_comm_quant_mode_supported", return_value=True),
            patch.object(usp_mod, "ring_group_agrees", return_value=True),
            patch.object(usp_mod, "_is_stream_capturing", return_value=False),
        ):
            with ThreadPoolExecutor(max_workers=total_ranks) as pool:
                out_shards = list(pool.map(worker, range(total_ranks)))

        got_out = torch.cat(out_shards, dim=1)

        # Ring P2P wire bytes: each rank sends [B, ulysses_ws*seq_local, H//ulysses_ws, record_bytes(2, D)]
        ring_kv_bf16_bytes = 2 * batch * (ulysses_ws * seq_local) * (heads // ulysses_ws) * head_dim * 2
        assert len(ring_wire_events) == total_ranks * (ring_ws - 1)
        for _r, dtype, nbytes in ring_wire_events:
            assert dtype == torch.uint8
            assert nbytes / ring_kv_bf16_bytes == pytest.approx(0.515625)

        assert _cosine_similarity(got_out, ref_out) > 0.995
        assert _rel_rms(got_out, ref_out) < 0.08

    def test_layer_tail_pad_and_replicated_kv_forward_ring_comm_quantization(self):
        attn = self._make_stub_usp_attention(_RefLseAttnImpl())
        q = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
        k = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
        v = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
        k_rep = torch.randn(1, 4, 4, 128, dtype=torch.bfloat16)
        v_rep = torch.randn(1, 4, 4, 128, dtype=torch.bfloat16)

        batch_ctx = SimpleNamespace(
            sampling_params=SimpleNamespace(ring_comm_quantization="int8")
        )
        varlen_kwargs = {}
        ring_kwargs = {}

        def fake_varlen(q_, k_, v_, **kwargs):
            varlen_kwargs.update(kwargs)
            return q_.clone()

        def fake_ring_attn(q_, k_, v_, attn_impl, **kwargs):
            ring_kwargs.update(kwargs)
            lse = torch.zeros(q_.shape[0], q_.shape[2], q_.shape[1], dtype=torch.float32)
            return q_.clone(), lse

        with (
            set_forward_context(0, None, forward_batch=batch_ctx),
            patch.object(layer_mod, "get_ring_parallel_world_size", return_value=2),
            patch.object(layer_mod, "get_ring_parallel_rank", return_value=0),
            patch.object(
                layer_mod, "_usp_input_all_to_all_qkv", side_effect=lambda a, b, c: (a, b, c)
            ),
            patch.object(
                layer_mod, "_usp_output_all_to_all", side_effect=lambda x, head_dim=2: x
            ),
            patch.object(layer_mod, "_ring_attention_varlen", side_effect=fake_varlen),
            patch.object(layer_mod, "ring_attn", side_effect=fake_ring_attn),
        ):
            attn._forward_ring_tail_pad(q, k, v, {"pad_start": 12})
            attn._replicated_kv_attention(q, k, v, k_rep, v_rep, ctx_attn_metadata=None)

        assert varlen_kwargs.get("comm_quantization") == "int8"
        assert ring_kwargs.get("comm_quantization") == "int8"
        assert ring_kwargs.get("return_softmax_lse") is True
