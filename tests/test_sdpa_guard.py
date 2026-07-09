from __future__ import annotations

from dataclasses import replace

from locality.sdpa_guard import (
    SDPAMetadata,
    decide_sm120_gqa_cudnn,
    guarded_scaled_dot_product_attention,
    ordered_enabled_backend_names,
)


def _valid_metadata() -> SDPAMetadata:
    return SDPAMetadata(
        device_type="cuda",
        compute_capability=(12, 0),
        cudnn_version=91_900,
        dtype="float16",
        query_shape=(1, 28, 2048, 128),
        key_shape=(1, 4, 2048, 128),
        value_shape=(1, 4, 2048, 128),
        query_last_stride=1,
        key_last_stride=1,
        value_last_stride=1,
        enable_gqa=True,
        is_causal=True,
        plan_is_warm=True,
        priority_order=(1, 2, 0, 3, 4),
        dropout_p=0.0,
        has_attention_mask=False,
        requires_grad=False,
    )


def test_sm120_inference_gqa_prioritizes_cudnn() -> None:
    decision = decide_sm120_gqa_cudnn(_valid_metadata())

    assert decision.prioritize_cudnn
    assert decision.reason == "sm120_gqa_cudnn_fast_path"


def test_mha_keeps_upstream_priority_to_avoid_known_regressions() -> None:
    metadata = replace(
        _valid_metadata(),
        key_shape=(1, 28, 2048, 128),
        value_shape=(1, 28, 2048, 128),
    )

    decision = decide_sm120_gqa_cudnn(metadata)

    assert not decision.prioritize_cudnn
    assert decision.reason == "mha_keeps_upstream_priority"


def test_non_sm120_gpu_keeps_upstream_priority() -> None:
    decision = decide_sm120_gqa_cudnn(
        replace(_valid_metadata(), compute_capability=(8, 9))
    )

    assert not decision.prioritize_cudnn
    assert decision.reason == "not_sm120"


def test_guard_rejects_unvalidated_correctness_features() -> None:
    cases = [
        (replace(_valid_metadata(), has_attention_mask=True), "attention_mask_not_validated"),
        (replace(_valid_metadata(), requires_grad=True), "backward_not_validated"),
        (replace(_valid_metadata(), dropout_p=0.1), "dropout_not_zero"),
        (replace(_valid_metadata(), cudnn_version=91_500), "cudnn_too_old"),
        (replace(_valid_metadata(), dtype="float32"), "dtype_not_validated"),
        (replace(_valid_metadata(), plan_is_warm=False), "cudnn_plan_not_prewarmed"),
        (
            replace(_valid_metadata(), priority_order=(0, 3, 1, 2, 4)),
            "custom_priority_preserved",
        ),
    ]

    for metadata, expected_reason in cases:
        decision = decide_sm120_gqa_cudnn(metadata)
        assert not decision.prioritize_cudnn
        assert decision.reason == expected_reason


def test_guard_validates_gqa_head_ratio_and_layout() -> None:
    invalid_ratio = replace(_valid_metadata(), query_shape=(1, 30, 1, 128))
    invalid_stride = replace(_valid_metadata(), key_last_stride=2)

    assert decide_sm120_gqa_cudnn(invalid_ratio).reason == "invalid_gqa_head_ratio"
    assert decide_sm120_gqa_cudnn(invalid_stride).reason == "last_dimension_not_contiguous"


def test_guard_rejects_sm120_head_dimension_above_cudnn_limit() -> None:
    metadata = replace(
        _valid_metadata(),
        query_shape=(1, 28, 2048, 256),
        key_shape=(1, 4, 2048, 256),
        value_shape=(1, 4, 2048, 256),
    )

    decision = decide_sm120_gqa_cudnn(metadata)

    assert not decision.prioritize_cudnn
    assert decision.reason == "head_dim_not_validated"


def test_priority_order_never_reenables_an_outer_disabled_backend() -> None:
    assert ordered_enabled_backend_names(
        flash=False,
        efficient=False,
        cudnn=False,
        math=True,
        overrideable=False,
    ) == ("math",)
    assert ordered_enabled_backend_names(
        flash=True,
        efficient=True,
        cudnn=False,
        math=True,
        overrideable=True,
    ) == ("flash", "efficient", "math", "overrideable")


def test_dynamic_decode_is_not_promoted_even_when_a_different_shape_was_warm() -> None:
    metadata = replace(
        _valid_metadata(),
        is_causal=False,
        query_shape=(1, 28, 1, 128),
        key_shape=(1, 4, 4096, 128),
        value_shape=(1, 4, 4096, 128),
    )

    decision = decide_sm120_gqa_cudnn(metadata)

    assert not decision.prioritize_cudnn
    assert decision.reason == "dynamic_decode_or_cross_attention"


def test_obvious_cpu_rejection_preserves_upstream_result() -> None:
    import pytest

    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(7)
    query = torch.randn(1, 2, 4, 8, generator=generator)
    key = torch.randn(1, 2, 4, 8, generator=generator)
    value = torch.randn(1, 2, 4, 8, generator=generator)

    expected = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, is_causal=True
    )
    actual = guarded_scaled_dot_product_attention(
        query, key, value, is_causal=True, plan_is_warm=True
    )
    diagnostic, decision = guarded_scaled_dot_product_attention(
        query,
        key,
        value,
        is_causal=True,
        plan_is_warm=True,
        return_decision=True,
    )

    assert torch.equal(actual, expected)
    assert torch.equal(diagnostic, expected)
    assert decision.reason == "not_cuda"


def test_disabled_cudnn_is_never_reenabled() -> None:
    import pytest

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires the validated SM120 CUDA path")
    generator = torch.Generator(device="cuda").manual_seed(11)
    query = torch.randn(
        1, 28, 8, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    key = torch.randn(
        1, 4, 8, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    value = torch.randn(
        1, 4, 8, 128, generator=generator, device="cuda", dtype=torch.float16
    )
    was_enabled = torch.backends.cuda.cudnn_sdp_enabled()
    try:
        torch.backends.cuda.enable_cudnn_sdp(False)
        output, decision = guarded_scaled_dot_product_attention(
            query,
            key,
            value,
            is_causal=True,
            enable_gqa=True,
            plan_is_warm=True,
            return_decision=True,
        )
    finally:
        torch.backends.cuda.enable_cudnn_sdp(was_enabled)

    assert torch.isfinite(output).all()
    assert not decision.prioritize_cudnn
    assert decision.reason == "cudnn_disabled"
