"""Narrow compatibility guard for PyTorch SDPA on consumer Blackwell GPUs.

PyTorch's CUDA SDPA default order currently tries the math backend before
cuDNN on SM120.  When FlashAttention and memory-efficient attention reject a
grouped-query-attention (GQA) shape, a supported cuDNN kernel is therefore
skipped.  This module implements a deliberately conservative user-space guard:
only validated inference-like SM120 GQA inputs move cuDNN ahead of math while
keeping FlashAttention and memory-efficient attention ahead of both. All other
inputs retain upstream dispatch.

This is an upstream bug-fix prototype, not a generic autotuner.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any


MIN_CUDNN_VERSION = 91_501
MAX_VALIDATED_HEAD_DIM = 128


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - only when torch extra is absent
        raise RuntimeError("SDPA guard requires the optional 'torch' dependency") from exc
    return torch


@lru_cache(maxsize=None)
def _cuda_compute_capability(device_index: int) -> tuple[int, int]:
    """Cache immutable device metadata outside per-token dispatch."""

    torch = _torch()
    major, minor = torch.cuda.get_device_capability(device_index)
    return int(major), int(minor)


@lru_cache(maxsize=1)
def _runtime_cudnn_version() -> int | None:
    """Cache the process-wide cuDNN runtime version."""

    version = _torch().backends.cudnn.version()
    return int(version) if version is not None else None


@dataclass(frozen=True)
class SDPAMetadata:
    device_type: str
    compute_capability: tuple[int, int] | None
    cudnn_version: int | None
    dtype: str
    query_shape: tuple[int, ...]
    key_shape: tuple[int, ...]
    value_shape: tuple[int, ...]
    query_last_stride: int
    key_last_stride: int
    value_last_stride: int
    enable_gqa: bool
    is_causal: bool
    plan_is_warm: bool
    priority_order: tuple[int, ...]
    dropout_p: float
    has_attention_mask: bool
    requires_grad: bool


@dataclass(frozen=True)
class SDPAGuardDecision:
    prioritize_cudnn: bool
    reason: str


def decide_sm120_gqa_cudnn(metadata: SDPAMetadata) -> SDPAGuardDecision:
    """Return whether a request belongs to the narrow validated fast path."""

    if metadata.device_type != "cuda":
        return SDPAGuardDecision(False, "not_cuda")
    if metadata.compute_capability != (12, 0):
        return SDPAGuardDecision(False, "not_sm120")
    if metadata.cudnn_version is None or metadata.cudnn_version < MIN_CUDNN_VERSION:
        return SDPAGuardDecision(False, "cudnn_too_old")
    if metadata.dtype not in {"float16", "bfloat16"}:
        return SDPAGuardDecision(False, "dtype_not_validated")
    if metadata.dropout_p != 0.0:
        return SDPAGuardDecision(False, "dropout_not_zero")
    if metadata.has_attention_mask:
        return SDPAGuardDecision(False, "attention_mask_not_validated")
    if metadata.requires_grad:
        return SDPAGuardDecision(False, "backward_not_validated")
    if metadata.priority_order != (1, 2, 0, 3, 4):
        return SDPAGuardDecision(False, "custom_priority_preserved")
    if not metadata.enable_gqa:
        return SDPAGuardDecision(False, "gqa_not_enabled")
    if not (
        len(metadata.query_shape)
        == len(metadata.key_shape)
        == len(metadata.value_shape)
        == 4
    ):
        return SDPAGuardDecision(False, "rank_not_four")
    if metadata.query_shape[0] != metadata.key_shape[0] or metadata.query_shape[0] != metadata.value_shape[0]:
        return SDPAGuardDecision(False, "batch_mismatch")

    query_heads = metadata.query_shape[-3]
    key_heads = metadata.key_shape[-3]
    value_heads = metadata.value_shape[-3]
    if query_heads == key_heads == value_heads:
        return SDPAGuardDecision(False, "mha_keeps_upstream_priority")
    if key_heads != value_heads or key_heads < 1 or query_heads % key_heads != 0:
        return SDPAGuardDecision(False, "invalid_gqa_head_ratio")

    if not metadata.is_causal or metadata.query_shape[-2] != metadata.key_shape[-2]:
        return SDPAGuardDecision(False, "dynamic_decode_or_cross_attention")
    if not metadata.plan_is_warm:
        return SDPAGuardDecision(False, "cudnn_plan_not_prewarmed")

    query_head_dim = metadata.query_shape[-1]
    if (
        query_head_dim != metadata.key_shape[-1]
        or query_head_dim != metadata.value_shape[-1]
        or query_head_dim < 8
        or query_head_dim > MAX_VALIDATED_HEAD_DIM
        or query_head_dim % 8 != 0
    ):
        return SDPAGuardDecision(False, "head_dim_not_validated")
    if min(metadata.query_shape[-2], metadata.key_shape[-2], metadata.value_shape[-2]) < 1:
        return SDPAGuardDecision(False, "zero_sequence_length")
    if (
        metadata.query_last_stride != 1
        or metadata.key_last_stride != 1
        or metadata.value_last_stride != 1
    ):
        return SDPAGuardDecision(False, "last_dimension_not_contiguous")
    return SDPAGuardDecision(True, "sm120_gqa_cudnn_fast_path")


def ordered_enabled_backend_names(
    *,
    flash: bool,
    efficient: bool,
    cudnn: bool,
    math: bool,
    overrideable: bool = False,
) -> tuple[str, ...]:
    """Reorder only backends that an enclosing policy has left enabled."""

    enabled = (
        ("flash", flash),
        ("efficient", efficient),
        ("cudnn", cudnn),
        ("math", math),
        ("overrideable", overrideable),
    )
    return tuple(name for name, is_enabled in enabled if is_enabled)


def metadata_from_tensors(
    query: Any,
    key: Any,
    value: Any,
    *,
    attn_mask: Any | None,
    dropout_p: float,
    enable_gqa: bool,
    is_causal: bool,
    plan_is_warm: bool,
) -> SDPAMetadata:
    """Extract dispatcher inputs without synchronizing the GPU."""

    torch = _torch()
    device_type = query.device.type
    device_index = query.device.index
    if device_type == "cuda" and device_index is None:
        device_index = torch.cuda.current_device()
    capability = (
        _cuda_compute_capability(device_index)
        if device_type == "cuda" and device_index is not None and torch.cuda.is_available()
        else None
    )
    dtype = str(query.dtype).removeprefix("torch.")
    requires_grad = bool(query.requires_grad or key.requires_grad or value.requires_grad)
    return SDPAMetadata(
        device_type=device_type,
        compute_capability=capability,
        cudnn_version=_runtime_cudnn_version(),
        dtype=dtype,
        query_shape=tuple(query.shape),
        key_shape=tuple(key.shape),
        value_shape=tuple(value.shape),
        query_last_stride=int(query.stride(-1)),
        key_last_stride=int(key.stride(-1)),
        value_last_stride=int(value.stride(-1)),
        enable_gqa=enable_gqa,
        is_causal=is_causal,
        plan_is_warm=plan_is_warm,
        priority_order=tuple(torch._C._get_sdp_priority_order()),
        dropout_p=dropout_p,
        has_attention_mask=attn_mask is not None,
        requires_grad=requires_grad,
    )


def guarded_scaled_dot_product_attention(
    query: Any,
    key: Any,
    value: Any,
    attn_mask: Any | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: float | None = None,
    enable_gqa: bool = False,
    plan_is_warm: bool = False,
    return_decision: bool = False,
) -> Any:
    """Call upstream SDPA, applying cuDNN-first priority only to guarded inputs.

    The order preserves faster Flash and efficient kernels. If they reject a
    GQA shape, cuDNN is tried before the otherwise-selected math backend.
    Backends disabled by an enclosing ``sdpa_kernel`` policy remain disabled.

    This per-call Python wrapper is diagnostic and eager-only. For
    ``torch.compile(fullgraph=True)`` use an outer priority context or the
    proposed C++ dispatcher change; metadata extraction is a graph break.
    PyTorch's backend-priority context mutates process-global state, so this
    prototype is not safe as a transparent wrapper in concurrent serving.
    ``plan_is_warm`` must only be set after an out-of-band cuDNN warmup for the
    exact shape. This prevents 100--300 ms plan builds on dynamic-cache decode.
    """

    torch = _torch()
    kwargs = {
        "attn_mask": attn_mask,
        "dropout_p": dropout_p,
        "is_causal": is_causal,
        "scale": scale,
        "enable_gqa": enable_gqa,
    }

    # Most model calls are not candidates.  Keep their hot path as close as
    # possible to upstream SDPA and avoid querying cuDNN/global priority state.
    # ``return_decision`` intentionally takes the diagnostic path so callers
    # still receive the precise rejection reason.
    obvious_rejection = (
        query.device.type != "cuda"
        or key.device != query.device
        or value.device != query.device
        or query.dtype != key.dtype
        or query.dtype != value.dtype
        or not enable_gqa
        or not is_causal
        or not plan_is_warm
        or attn_mask is not None
        or dropout_p != 0.0
        or query.requires_grad
        or key.requires_grad
        or value.requires_grad
        or query.ndim != 4
        or key.ndim != 4
        or value.ndim != 4
        or query.shape[-2] != key.shape[-2]
        or key.shape[-2] != value.shape[-2]
    )
    if obvious_rejection and not return_decision:
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, **kwargs
        )

    query_device_index = query.device.index
    if query.device.type == "cuda" and query_device_index is None:
        query_device_index = torch.cuda.current_device()
    if (
        query_device_index is not None
        and _cuda_compute_capability(query_device_index) != (12, 0)
        and not return_decision
    ):
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, **kwargs
        )

    priority_api_available = all(
        (
            hasattr(torch._C, "_get_sdp_priority_order"),
            hasattr(torch._C, "_get_overrideable_sdp_enabled"),
            hasattr(torch.backends.cuda, "cudnn_sdp_enabled"),
        )
    )
    if not priority_api_available:
        output = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, **kwargs
        )
        decision = SDPAGuardDecision(False, "priority_api_unavailable")
        return (output, decision) if return_decision else output

    from torch.nn.attention import SDPBackend, sdpa_kernel

    metadata = metadata_from_tensors(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        enable_gqa=enable_gqa,
        is_causal=is_causal,
        plan_is_warm=plan_is_warm,
    )
    decision = decide_sm120_gqa_cudnn(metadata)
    if decision.prioritize_cudnn:
        enabled_names = ordered_enabled_backend_names(
            flash=torch.backends.cuda.flash_sdp_enabled(),
            efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
            cudnn=torch.backends.cuda.cudnn_sdp_enabled(),
            math=torch.backends.cuda.math_sdp_enabled(),
            overrideable=torch._C._get_overrideable_sdp_enabled(),
        )
        if "cudnn" not in enabled_names:
            output = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, **kwargs
            )
            decision = SDPAGuardDecision(False, "cudnn_disabled")
            return (output, decision) if return_decision else output
        backend_by_name = {
            "flash": SDPBackend.FLASH_ATTENTION,
            "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "cudnn": SDPBackend.CUDNN_ATTENTION,
            "math": SDPBackend.MATH,
            "overrideable": SDPBackend.OVERRIDEABLE,
        }
        with sdpa_kernel(
            [backend_by_name[name] for name in enabled_names],
            set_priority=True,
        ):
            output = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, **kwargs
            )
    else:
        output = torch.nn.functional.scaled_dot_product_attention(query, key, value, **kwargs)
    return (output, decision) if return_decision else output
