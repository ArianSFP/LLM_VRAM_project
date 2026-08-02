from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR))

from src.two_layer_replay import (  # noqa: E402
    ArithmeticContract,
    AuthenticatedAttentionContext,
    AuthenticatedAttentionMask,
    AuthenticatedRoPEInputs,
    LAYER38_GDN_ROLES,
    LAYER39_ATTN_ROLES,
    MissingReplayBoundaryError,
    ReplayError,
    TraceBoundaryRef,
    TraceBoundaryStore,
    TraceBoundaryValue,
    compare_captured_boundary,
    controlled_float32_float64_operation_metrics,
    full_attention_post_update_kv_float64,
    gated_delta_net_float64,
    gated_delta_net_scalar_float32_reference,
    gdn_captured_state_to_logical_float64,
    gdn_logical_state_to_captured_float64,
    replay_layer38_gdn_from_trace,
    replay_layer39_attention_from_trace,
    replay_array_content_sha256,
)


SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def _trace_store(
    *, token: int, layer: int, arrays: dict[str, np.ndarray], roles: tuple[str, ...]
) -> tuple[TraceBoundaryStore, dict[str, TraceBoundaryRef]]:
    graph_nodes = 64
    refs = {
        role: TraceBoundaryRef(token, layer, role, ordinal)
        for ordinal, role in enumerate(roles)
    }
    records = [
        TraceBoundaryValue(
            ref=refs[role],
            callback_ask_ordinal=token * graph_nodes + ordinal,
            name=f"controlled_{role}",
            operation="CONTROLLED",
            value=arrays[role],
        )
        for ordinal, role in enumerate(roles)
    ]
    return TraceBoundaryStore(records, graph_node_count=graph_nodes), refs


def _pinned_transposed_gdn_reference(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    log_decay: np.ndarray,
    beta: np.ndarray,
    captured_state_ji: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent scalar fixture using pinned ``stored[j,i] = S[i,j]``."""

    q = query.astype(np.float32)
    k = key.astype(np.float32)
    v = value.astype(np.float32)
    g = log_decay.astype(np.float32)
    b = beta.astype(np.float32)
    stored = captured_state_ji.astype(np.float32).copy()
    tokens, _, width = q.shape
    output = np.empty_like(v, dtype=np.float32)
    scale = np.float32(1.0 / np.sqrt(np.float32(width)))
    for token in range(tokens):
        for head in range(v.shape[1]):
            decay = np.float32(np.exp(g[token, head]))
            for column_j in range(width):
                for row_i in range(width):
                    stored[head, column_j, row_i] = np.float32(
                        stored[head, column_j, row_i] * decay
                    )
            delta = np.empty(width, dtype=np.float32)
            for column_j in range(width):
                predicted = np.float32(0.0)
                for row_i in range(width):
                    predicted = np.float32(
                        predicted
                        + np.float32(
                            k[token, 0, row_i] * stored[head, column_j, row_i]
                        )
                    )
                delta[column_j] = np.float32(
                    np.float32(v[token, head, column_j] - predicted) * b[token, head]
                )
            for column_j in range(width):
                for row_i in range(width):
                    stored[head, column_j, row_i] = np.float32(
                        stored[head, column_j, row_i]
                        + np.float32(k[token, 0, row_i] * delta[column_j])
                    )
            for column_j in range(width):
                total = np.float32(0.0)
                for row_i in range(width):
                    total = np.float32(
                        total
                        + np.float32(
                            q[token, 0, row_i] * stored[head, column_j, row_i]
                        )
                    )
                output[token, head, column_j] = np.float32(total * scale)
    return output, stored


def test_gdn_captured_state_transpose_matches_pinned_nonsymmetric_scalar_order() -> None:
    logical_state = np.array([[[1.0, 2.5], [-3.0, 4.25]]], dtype=np.float32)
    captured_state = np.swapaxes(logical_state, -1, -2).copy()
    assert not np.array_equal(logical_state, captured_state)
    assert np.array_equal(
        gdn_captured_state_to_logical_float64(captured_state), logical_state
    )
    assert np.array_equal(
        gdn_logical_state_to_captured_float64(logical_state), captured_state
    )

    query = np.array([[[0.25, -0.75]]], dtype=np.float32)
    key = np.array([[[0.6, 0.2]]], dtype=np.float32)
    value = np.array([[[-1.5, 2.0]]], dtype=np.float32)
    log_decay = np.array([[-0.125]], dtype=np.float32)
    beta = np.array([[0.65]], dtype=np.float32)
    expected_output, expected_captured_final = _pinned_transposed_gdn_reference(
        query, key, value, log_decay, beta, captured_state
    )
    replayed = gated_delta_net_scalar_float32_reference(
        query,
        key,
        value,
        log_decay,
        beta,
        gdn_captured_state_to_logical_float64(captured_state),
    )
    assert np.array_equal(replayed.output, expected_output)
    assert np.array_equal(
        gdn_logical_state_to_captured_float64(replayed.final_state),
        expected_captured_final,
    )
    wrong_orientation = gated_delta_net_scalar_float32_reference(
        query, key, value, log_decay, beta, captured_state
    )
    assert not np.array_equal(wrong_orientation.output, expected_output)


def test_layer38_trace_entry_converts_captured_state_before_matrix_replay() -> None:
    logical_state = np.array([[[1.0, 3.0], [-2.0, 5.0]]])
    arrays = {
        "query_predelta": np.array([[[0.5, -0.25]]]),
        "key_predelta": np.array([[[0.75, 0.1]]]),
        "value_predelta": np.array([[[1.25, -0.5]]]),
        "log_decay": np.array([[-0.2]]),
        "beta_sigmoid": np.array([[0.4]]),
        "state_before": np.swapaxes(logical_state, -1, -2).copy(),
    }
    store, refs = _trace_store(token=2, layer=38, arrays=arrays, roles=LAYER38_GDN_ROLES)
    traced = replay_layer38_gdn_from_trace(store, refs)
    direct = gated_delta_net_float64(
        arrays["query_predelta"],
        arrays["key_predelta"],
        arrays["value_predelta"],
        arrays["log_decay"],
        arrays["beta_sigmoid"],
        logical_state,
    )
    assert np.array_equal(traced.output, direct.output)
    assert np.array_equal(traced.final_state, direct.final_state)


def _post_update_fixture() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    AuthenticatedAttentionContext,
    AuthenticatedAttentionMask,
]:
    query = np.array([[1.0, 0.0], [0.0, 1.0]])
    current_key = np.array([[0.0, 1.0]])
    current_value = np.array([[0.0, 4.0]])
    key_cache = np.array(
        [[[1.0, 0.0], [0.5, 0.5], [0.0, 1.0], [9.0, 9.0]]],
        dtype=np.float16,
    )
    value_cache = np.array(
        [[[2.0, 0.0], [1.0, 1.0], [0.0, 4.0], [9.0, 9.0]]],
        dtype=np.float16,
    )
    context = AuthenticatedAttentionContext(
        absolute_position=2,
        context_length=3,
        cache_capacity=4,
        storage_cache_capacity=4,
        write_index=2,
        active_cache_indices=(0, 1, 2),
        context_length_input=np.array([3], dtype=np.int64),
        context_length_input_content_sha256=replay_array_content_sha256(
            np.array([3], dtype=np.int64)
        ),
        key_cache_write_indices=np.array([2], dtype=np.int64),
        key_cache_write_indices_content_sha256=replay_array_content_sha256(
            np.array([2], dtype=np.int64)
        ),
        value_cache_write_indices=np.array([2, 6], dtype=np.int64),
        value_cache_write_indices_content_sha256=replay_array_content_sha256(
            np.array([2, 6], dtype=np.int64)
        ),
        source_sha256=SHA_A,
    )
    mask_values = np.array([0.0, 0.0, 0.0, -np.inf])
    mask = AuthenticatedAttentionMask(
        absolute_position=2,
        values=mask_values,
        values_content_sha256=replay_array_content_sha256(mask_values),
        source_sha256=SHA_C,
    )
    return query, current_key, current_value, key_cache, value_cache, context, mask


def test_post_update_attention_never_appends_and_authenticates_current_write_row() -> None:
    query, key, value, key_cache, value_cache, context, mask = _post_update_fixture()
    result = full_attention_post_update_kv_float64(
        query,
        key,
        value,
        key_cache,
        value_cache,
        context=context,
        scale=1.0,
        additive_mask=mask,
    )
    assert result.key_cache.shape == key_cache.shape
    assert result.value_cache.shape == value_cache.shape
    assert np.array_equal(result.key_cache, key_cache.astype(np.float64))
    assert np.array_equal(result.value_cache, value_cache.astype(np.float64))
    assert np.array_equal(result.probabilities[:, 3], np.zeros(2))
    assert np.allclose(np.sum(result.probabilities, axis=1), 1.0)

    wrong_key = key.copy()
    wrong_key[0, 0] = 0.25
    with pytest.raises(ReplayError, match="current K"):
        full_attention_post_update_kv_float64(
            query,
            wrong_key,
            value,
            key_cache,
            value_cache,
            context=context,
            scale=1.0,
            additive_mask=mask,
        )


def test_post_update_attention_context_and_mask_fail_closed() -> None:
    query, key, value, key_cache, value_cache, context, mask = _post_update_fixture()
    with pytest.raises(MissingReplayBoundaryError, match="authenticated additive mask"):
        full_attention_post_update_kv_float64(
            query,
            key,
            value,
            key_cache,
            value_cache,
            context=context,
            scale=1.0,
            additive_mask=None,
        )
    unmasked_values = mask.values.copy()
    unmasked_values[-1] = 0.0
    unmasked_inactive = AuthenticatedAttentionMask(
        absolute_position=mask.absolute_position,
        values=unmasked_values,
        values_content_sha256=replay_array_content_sha256(unmasked_values),
        source_sha256=mask.source_sha256,
    )
    with pytest.raises(ReplayError, match="inactive cache slot"):
        full_attention_post_update_kv_float64(
            query,
            key,
            value,
            key_cache,
            value_cache,
            context=context,
            scale=1.0,
            additive_mask=unmasked_inactive,
        )
    wrong_position_mask = AuthenticatedAttentionMask(
        absolute_position=1,
        values=mask.values,
        values_content_sha256=mask.values_content_sha256,
        source_sha256=mask.source_sha256,
    )
    with pytest.raises(ReplayError, match="attention-mask position"):
        full_attention_post_update_kv_float64(
            query,
            key,
            value,
            key_cache,
            value_cache,
            context=context,
            scale=1.0,
            additive_mask=wrong_position_mask,
        )
    wrong_capacity = replace(context, cache_capacity=5)
    with pytest.raises(ReplayError, match="capacity"):
        full_attention_post_update_kv_float64(
            query,
            key,
            value,
            key_cache,
            value_cache,
            context=wrong_capacity,
            scale=1.0,
            additive_mask=mask,
        )
    for invalid_context, message in (
        (
            replace(context, context_length_input=np.array([2], dtype=np.int64)),
            "context-length input",
        ),
        (
            replace(context, key_cache_write_indices=np.array([1], dtype=np.int64)),
            "K-cache write index",
        ),
        (
            replace(
                context,
                value_cache_write_indices=np.array([2, 7], dtype=np.int64),
            ),
            "V-cache write indices",
        ),
    ):
        with pytest.raises(ReplayError, match=message):
            full_attention_post_update_kv_float64(
                query,
                key,
                value,
                key_cache,
                value_cache,
                context=invalid_context,
                scale=1.0,
                additive_mask=mask,
            )
    tampered_mask = replace(
        mask,
        values=np.array([-0.25, 0.0, 0.0, -np.inf]),
    )
    with pytest.raises(ReplayError, match="content hash mismatch"):
        full_attention_post_update_kv_float64(
            query,
            key,
            value,
            key_cache,
            value_cache,
            context=context,
            scale=1.0,
            additive_mask=tampered_mask,
        )


def test_layer39_trace_path_requires_position_bound_rope_mask_and_post_update_context() -> None:
    query, _, value, key_cache, value_cache, context, mask = _post_update_fixture()
    # 90-degree factors rotate [1,0] -> [0,1], which is the cache write row.
    arrays = {
        "query_pre_rope": query,
        "key_pre_rope": np.array([[1.0, 0.0]]),
        "value_current": value,
        "key_cache_after": key_cache,
        "value_cache_after": value_cache,
    }
    store, refs = _trace_store(token=2, layer=39, arrays=arrays, roles=LAYER39_ATTN_ROLES)
    rope = AuthenticatedRoPEInputs(
        absolute_position=2,
        position_input=np.array([2, 2, 2, 2], dtype=np.int32),
        cache_position_coordinate=0,
        position_input_content_sha256=replay_array_content_sha256(
            np.array([2, 2, 2, 2], dtype=np.int32)
        ),
        pair_indices=np.array([[0, 1]], dtype=np.int64),
        cosine=np.array([0.0]),
        sine=np.array([1.0]),
        source_sha256=SHA_B,
    )
    result = replay_layer39_attention_from_trace(
        store,
        refs,
        scale=1.0,
        rope_inputs=rope,
        context=context,
        additive_mask=mask,
    )
    assert result.key_cache.shape == key_cache.shape
    assert np.array_equal(result.probabilities[:, 3], np.zeros(2))

    wrong_position_rope = AuthenticatedRoPEInputs(
        absolute_position=1,
        position_input=np.array([1, 1, 1, 1], dtype=np.int32),
        cache_position_coordinate=0,
        position_input_content_sha256=replay_array_content_sha256(
            np.array([1, 1, 1, 1], dtype=np.int32)
        ),
        pair_indices=rope.pair_indices,
        cosine=rope.cosine,
        sine=rope.sine,
        source_sha256=SHA_B,
    )
    with pytest.raises(ReplayError, match="RoPE position"):
        replay_layer39_attention_from_trace(
            store,
            refs,
            scale=1.0,
            rope_inputs=wrong_position_rope,
            context=context,
            additive_mask=mask,
        )
    with pytest.raises(MissingReplayBoundaryError, match="authenticated additive mask"):
        replay_layer39_attention_from_trace(
            store,
            refs,
            scale=1.0,
            rope_inputs=rope,
            context=context,
            additive_mask=None,
        )


def test_boundary_comparison_reports_distributions_and_float32_ulps() -> None:
    captured = np.array([0.0, 1.0, -1.0, 2.0], dtype=np.float32)
    replayed = captured.copy()
    replayed[1] = np.nextafter(replayed[1], np.float32(np.inf), dtype=np.float32)
    replayed[2] = np.nextafter(replayed[2], np.float32(-np.inf), dtype=np.float32)
    replayed[3] = np.nextafter(replayed[3], np.float32(np.inf), dtype=np.float32)
    replayed[3] = np.nextafter(replayed[3], np.float32(np.inf), dtype=np.float32)
    comparison = compare_captured_boundary(
        captured,
        replayed,
        replay_contract=ArithmeticContract.CONTINUOUS_FLOAT64,
    )
    ulps = np.array([0, 1, 1, 2], dtype=np.uint64)
    assert comparison.exact_match_fraction == 0.25
    assert comparison.float32_ulp_p50 == pytest.approx(np.percentile(ulps, 50))
    assert comparison.float32_ulp_p90 == pytest.approx(np.percentile(ulps, 90))
    assert comparison.float32_ulp_p99 == pytest.approx(np.percentile(ulps, 99))
    assert comparison.float32_ulp_max == 2
    assert comparison.absolute_error_p50 <= comparison.absolute_error_p90
    assert comparison.absolute_error_p90 <= comparison.absolute_error_p99
    assert comparison.absolute_error_p99 <= comparison.absolute_error_max
    assert comparison.relative_error_p50 <= comparison.relative_error_max
    assert comparison.max_absolute_error == comparison.absolute_error_max
    assert comparison.max_relative_error == comparison.relative_error_max
    captured64 = captured.astype(np.float64)
    replayed64 = replayed.astype(np.float64)
    error = replayed64 - captured64
    assert comparison.element_count == 4
    assert comparison.captured_absolute_max == 2.0
    assert comparison.replayed_absolute_max == float(np.max(np.abs(replayed64)))
    assert comparison.captured_l2_norm == pytest.approx(np.linalg.norm(captured64))
    assert comparison.replayed_l2_norm == pytest.approx(np.linalg.norm(replayed64))
    assert comparison.error_l2_norm == pytest.approx(np.linalg.norm(error))
    assert comparison.captured_root_mean_square == pytest.approx(
        np.linalg.norm(captured64) / 2.0
    )
    assert comparison.replayed_root_mean_square == pytest.approx(
        np.linalg.norm(replayed64) / 2.0
    )
    assert comparison.error_root_mean_square == pytest.approx(np.linalg.norm(error) / 2.0)
    assert comparison.normalized_root_mean_square_error == pytest.approx(
        (np.linalg.norm(error) / 2.0) / max(1.0, np.linalg.norm(captured64) / 2.0)
    )
    assert comparison.relative_l2_error_defined is True
    assert comparison.relative_l2_error == pytest.approx(
        np.linalg.norm(error) / np.linalg.norm(captured64)
    )
    assert comparison.max_error_over_max_one_captured_absolute_max == pytest.approx(
        comparison.absolute_error_max / 2.0
    )

    signed_zero = compare_captured_boundary(
        np.array([-0.0], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        replay_contract=ArithmeticContract.SCALAR_ORDER_FLOAT32_REFERENCE,
    )
    assert signed_zero.float32_ulp_max == 0
    assert signed_zero.captured_l2_norm == 0.0
    assert signed_zero.error_root_mean_square == 0.0
    assert signed_zero.normalized_root_mean_square_error == 0.0
    assert signed_zero.relative_l2_error is None
    assert signed_zero.relative_l2_error_defined is False

    zero_reference = compare_captured_boundary(
        np.zeros(3, dtype=np.float32),
        np.asarray([0.0, 0.25, -0.5], dtype=np.float64),
        replay_contract=ArithmeticContract.CONTINUOUS_FLOAT64,
    )
    assert zero_reference.error_l2_norm == pytest.approx(np.sqrt(0.3125))
    assert zero_reference.error_root_mean_square == pytest.approx(
        np.sqrt(0.3125 / 3.0)
    )
    assert zero_reference.normalized_root_mean_square_error == pytest.approx(
        zero_reference.error_root_mean_square
    )
    assert zero_reference.relative_l2_error is None
    assert zero_reference.relative_l2_error_defined is False
    assert zero_reference.max_error_over_max_one_captured_absolute_max == 0.5

    large = compare_captured_boundary(
        np.asarray([1e30, -1e30], dtype=np.float32),
        np.asarray([1e30, -1e30], dtype=np.float64),
        replay_contract=ArithmeticContract.CONTINUOUS_FLOAT64,
    )
    assert np.isfinite(large.captured_l2_norm)
    assert large.captured_l2_norm == pytest.approx(np.sqrt(2.0) * 1e30, rel=1e-7)


def test_controlled_float32_float64_operation_metrics_are_deterministic_and_non_authorizing() -> None:
    first = controlled_float32_float64_operation_metrics()
    second = controlled_float32_float64_operation_metrics()
    assert [item.operation for item in first] == [
        "scalar_order_matvec", "rmsnorm", "softmax", "swiglu"
    ]
    assert [item.to_mapping() for item in first] == [item.to_mapping() for item in second]
    for item in first:
        mapping = item.to_mapping()
        assert mapping["evidence"] == "controlled_math_only_not_genuine_replay"
        assert mapping["gate_a_threshold_selected"] is False
        assert mapping["used_for_gate_a"] is False
        assert mapping["element_count"] > 0
        assert np.isfinite(mapping["captured_l2_norm"])
        assert np.isfinite(mapping["replayed_l2_norm"])
        assert np.isfinite(mapping["error_l2_norm"])
        assert np.isfinite(mapping["normalized_root_mean_square_error"])
