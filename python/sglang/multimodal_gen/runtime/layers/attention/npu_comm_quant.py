# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU low-bit (FP8 / INT8) communication quantization codec & Ulysses exchange.

Packs per-row dynamically quantized payloads together with their FP32 scales
into contiguous ``uint8`` records so collectives transfer ~51.56% of BF16 bytes
at ``head_dim=128`` without depending on collective backend support for exotic
low-bit dtypes. Shared between Ulysses SP (Q/K/V and output all-to-all) and
Ring SP (K/V P2P rotation).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    UlyssesQKVFormat,
)
from sglang.multimodal_gen.runtime.layers.usp import (
    _a2a_staging_buffer,
    _usp_all_to_all_single,
    is_stream_capturing,
    ulysses_group_agrees,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.utils import is_npu

logger = init_logger(__name__)

SUPPORTED_COMM_QUANT_MODES: tuple[str, ...] = ("fp8", "int8")
_FP8_MAX: float = 448.0
_INT8_MAX: float = 127.0


def _request_comm_quantization(attr_name: str) -> str | None:
    context = get_forward_context_or_none()
    batch = None if context is None else context.forward_batch
    sampling_params = getattr(batch, "sampling_params", None)
    mode = getattr(sampling_params, attr_name, None)
    return mode if mode in SUPPORTED_COMM_QUANT_MODES else None


def request_comm_quantization() -> str | None:
    """Return the requested Ulysses communication quantization mode, or None."""
    return _request_comm_quantization("ulysses_comm_quantization")


def request_ring_comm_quantization() -> str | None:
    """Return the requested Ring-SP communication quantization mode, or None."""
    return _request_comm_quantization("ring_comm_quantization")


def record_bytes(num_tensors: int, head_dim: int) -> int:
    """Byte width of a packed ``uint8`` record holding ``num_tensors`` rows.

    Layout per record:
      ``[payload_0 (D) | ... | payload_{N-1} (D) | scale_0 (4) | ... | scale_{N-1} (4)]``
    """
    return num_tensors * (head_dim + 4)


def _npu_fp8_quant_supported() -> bool:
    """Whether the current NPU supports FP8 quantization via the operator registry."""
    if not is_npu():
        return False
    try:
        from sgl_kernel_npu.operators.quant import dynamic_mx_quant
        from sglang.srt.hardware_backend.npu.utils import is_npu_op_supported

        return is_npu_op_supported(dynamic_mx_quant)
    except Exception:
        return False


def npu_comm_quant_mode_supported(mode: str, device: torch.device) -> bool:
    """Whether ``mode`` is supported for low-bit communication on ``device``."""
    if mode not in SUPPORTED_COMM_QUANT_MODES:
        return False
    if getattr(device, "type", None) != "npu":
        return False
    if mode == "int8":
        return True
    # FP8 requires torch.float8_e4m3fn and NPU FP8 quantization operator support.
    if not hasattr(torch, "float8_e4m3fn") or not _npu_fp8_quant_supported():
        logger.warning_once(
            "NPU FP8 communication quantization requires torch.float8_e4m3fn and "
            "FP8 NPU operator support; falling back to 16-bit exchanges."
        )
        return False
    return True


def _try_npu_dynamic_quant(
    flat: torch.Tensor, mode: str
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run ``sgl_kernel_npu.operators.quant.dynamic_quant`` on NPU if available."""
    if flat.device.type != "npu" or not is_npu():
        return None
    try:
        from sgl_kernel_npu.operators.quant import dynamic_quant
    except Exception:
        return None

    dst_type = torch.float8_e4m3fn if mode == "fp8" else torch.int8
    try:
        q, scale = dynamic_quant(flat, dst_type=dst_type)
    except Exception:
        return None
    return q.contiguous().view(torch.uint8), scale.reshape(-1).to(torch.float32)


def _quantize_rows(
    flat: torch.Tensor, mode: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row dynamic quantization returning ``(payload_u8 [M, D], scale_fp32 [M])``."""
    if mode not in SUPPORTED_COMM_QUANT_MODES:
        raise ValueError(
            f"Unsupported comm quantization mode {mode!r}; "
            f"expected one of {SUPPORTED_COMM_QUANT_MODES}"
        )

    npu_out = _try_npu_dynamic_quant(flat, mode)
    if npu_out is not None:
        return npu_out

    x_fp32 = flat.float()
    amax = x_fp32.abs().amax(dim=-1, keepdim=True)
    max_val = _FP8_MAX if mode == "fp8" else _INT8_MAX
    scale = torch.where(amax > 0, amax / max_val, torch.ones_like(amax))
    scaled = (x_fp32 / scale).clamp(-max_val, max_val)
    if mode == "fp8":
        payload_u8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8)
    else:
        payload_u8 = scaled.round().to(torch.int8).view(torch.uint8)
    return payload_u8, scale.squeeze(-1).to(torch.float32)


def quantize_pack_records(
    tensors: Sequence[torch.Tensor],
    mode: str,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantize ``tensors`` per row and pack into contiguous ``uint8`` records.

    All tensors must share shape ``(*leading_dims, head_dim)`` with
    ``head_dim % 4 == 0``. Returns a ``uint8`` tensor of shape
    ``(*leading_dims, record_bytes(len(tensors), head_dim))``.
    """
    if not tensors:
        raise ValueError("tensors must be non-empty")
    num_tensors = len(tensors)
    ref_shape = tensors[0].shape
    head_dim = ref_shape[-1]
    if head_dim % 4 != 0:
        raise ValueError(f"head_dim must be a multiple of 4, got {head_dim}")
    leading_dims = ref_shape[:-1]

    if num_tensors == 1:
        stacked = tensors[0].unsqueeze(-2)
    else:
        stacked = torch.stack(tuple(tensors), dim=-2)
    flat = stacked.contiguous().reshape(-1, head_dim)
    payload_u8, scale_fp32 = _quantize_rows(flat, mode)

    payload_bytes = num_tensors * head_dim
    payload = payload_u8.reshape(*leading_dims, payload_bytes)
    scales = (
        scale_fp32.contiguous()
        .reshape(*leading_dims, num_tensors)
        .view(torch.uint8)
    )

    if out is None:
        return torch.cat((payload, scales), dim=-1)

    expected_shape = (*leading_dims, record_bytes(num_tensors, head_dim))
    if out.shape != expected_shape or out.dtype != torch.uint8:
        raise ValueError(
            f"out must have shape {expected_shape} and dtype uint8, "
            f"got shape {tuple(out.shape)} and dtype {out.dtype}"
        )
    out[..., :payload_bytes].copy_(payload)
    out[..., payload_bytes:].copy_(scales)
    return out


def dequantize_unpack_records(
    records: torch.Tensor,
    num_tensors: int,
    head_dim: int,
    dtype: torch.dtype,
    mode: str,
) -> tuple[torch.Tensor, ...]:
    """Unpack ``uint8`` records and dequantize back to ``num_tensors`` tensors."""
    if mode not in SUPPORTED_COMM_QUANT_MODES:
        raise ValueError(
            f"Unsupported comm quantization mode {mode!r}; "
            f"expected one of {SUPPORTED_COMM_QUANT_MODES}"
        )
    expected_width = record_bytes(num_tensors, head_dim)
    if records.dtype != torch.uint8 or records.shape[-1] != expected_width:
        raise ValueError(
            f"records must be uint8 with trailing dim {expected_width}, "
            f"got dtype={records.dtype}, shape={tuple(records.shape)}"
        )

    leading_dims = records.shape[:-1]
    payload_bytes = num_tensors * head_dim
    payload_u8 = records[..., :payload_bytes].contiguous()
    scales_u8 = records[..., payload_bytes:].contiguous()

    if mode == "fp8":
        q_fp32 = payload_u8.view(torch.float8_e4m3fn).to(torch.float32)
    else:
        q_fp32 = payload_u8.view(torch.int8).to(torch.float32)

    q_fp32 = q_fp32.reshape(*leading_dims, num_tensors, head_dim)
    scales = scales_u8.view(torch.float32).reshape(*leading_dims, num_tensors, 1)
    deq = (q_fp32 * scales).to(dtype)
    return tuple(deq.unbind(dim=-2))


class NpuLowBitExchangeFormat(UlyssesQKVFormat):
    """Bidirectional low-bit (FP8 / INT8) Ulysses exchange for 16-bit attention on NPU.

    Both the Q/K/V input exchange and the attention output exchange travel as
    contiguous ``uint8`` records (``N * (D + 4)`` bytes per token-head row,
    ~51.56% of BF16 at ``D=128``), while the attention kernel itself runs on
    the dequantized 16-bit operands.
    """

    def __init__(
        self, attend, world: int, head_dim: int, mode: str = "int8"
    ) -> None:
        if mode not in SUPPORTED_COMM_QUANT_MODES:
            raise ValueError(
                f"Unsupported mode {mode!r}; expected one of {SUPPORTED_COMM_QUANT_MODES}"
            )
        logger.info_once(
            "Ulysses exchanges carried in NPU %s (ulysses_comm_quantization=%r)",
            mode.upper(),
            mode,
        )
        self._attend = attend
        self.world = world
        self.head_dim = head_dim
        self.mode = mode
        self.record_bytes = record_bytes(3, head_dim)
        self._dtype: torch.dtype | None = None

    @staticmethod
    def supports(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        world: int,
        mode: str,
        group=None,
    ) -> bool:
        """Whether ``[B, S_local, H, D]`` shards can take the NPU low-bit exchange."""
        if (
            mode not in SUPPORTED_COMM_QUANT_MODES
            or world <= 1
            or q.ndim != 4
            or q.dtype not in (torch.bfloat16, torch.float16)
            or q.shape != k.shape
            or k.shape != v.shape
            or q.dtype != k.dtype
            or k.dtype != v.dtype
            or q.shape[1] <= 0
            or q.shape[2] % world != 0
            or q.shape[3] <= 0
            or q.shape[3] % 4 != 0
            or is_stream_capturing(q.device)
        ):
            return False

        local_ok = npu_comm_quant_mode_supported(mode, q.device)
        if group is not None:
            return ulysses_group_agrees(
                f"npu_comm_quant_{mode}", local_ok, q.device
            )
        return local_ok

    def encode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        self._dtype = q.dtype
        batch, rows, heads, head_dim = q.shape
        local_heads = heads // self.world
        sharded = tuple(
            t.reshape(batch * rows, self.world, local_heads, head_dim).transpose(0, 1)
            for t in (q, k, v)
        )
        quantize_pack_records(sharded, self.mode, out=out)

    def attend(self, received: torch.Tensor) -> torch.Tensor:
        assert self._dtype is not None
        q, k, v = dequantize_unpack_records(
            received,
            num_tensors=3,
            head_dim=self.head_dim,
            dtype=self._dtype,
            mode=self.mode,
        )
        return self._attend(q, k, v)

    def exchange_output(self, output: torch.Tensor) -> torch.Tensor | None:
        batch, tokens, local_heads, head_dim = output.shape
        if tokens % self.world != 0:
            return None
        rows = tokens // self.world
        out_sharded = (
            output.reshape(batch, self.world, rows, local_heads, head_dim)
            .permute(1, 0, 2, 3, 4)
            .reshape(self.world, batch * rows, local_heads, head_dim)
        )
        send = _a2a_staging_buffer(
            "usp_npu_output_src",
            (self.world, batch * rows, local_heads, record_bytes(1, head_dim)),
            torch.uint8,
            output.device,
        )
        quantize_pack_records((out_sharded,), self.mode, out=send)
        received = _usp_all_to_all_single(send, role="usp_npu_output_recv")
        (deq_out,) = dequantize_unpack_records(
            received,
            num_tensors=1,
            head_dim=head_dim,
            dtype=output.dtype,
            mode=self.mode,
        )
        return (
            deq_out.reshape(self.world, batch, rows, local_heads, head_dim)
            .permute(1, 2, 0, 3, 4)
            .reshape(batch, rows, self.world * local_heads, head_dim)
        )
