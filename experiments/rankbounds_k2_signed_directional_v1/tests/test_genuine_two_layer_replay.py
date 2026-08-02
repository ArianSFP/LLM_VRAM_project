"""Deterministic contract tests; no fixture is scientific replay evidence."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parents[1]
sys.path.insert(0, str(WORK_DIR))

from src.gguf_tensor_reader import read_gguf_index  # noqa: E402
import src.genuine_two_layer_replay as replay_module  # noqa: E402
from src.genuine_two_layer_replay import (  # noqa: E402
    ArithmeticMetadata,
    BoundaryAudit,
    BOUNDARY_SEMANTIC_SENTINELS,
    EXPECTED_CAPTURE_MAP_JSON_SHA256,
    EXPECTED_CAPTURE_MAP_SHA256,
    EXPECTED_GRAPH_SHA256,
    GenuineReplayError,
    GenuineReplayResult,
    RouteDiagnostic,
    EXPECTED_BOUNDARY_AUDIT_ROLES,
    ORDINAL_ROLES,
    UnsupportedOrdinalError,
    _fixed_route_moe,
    attention_qk_scores_float64,
    authenticate_arithmetic_metadata,
    authenticate_ordinal_roles,
    ggml_attention_probabilities,
    ggml_attention_scores,
    ggml_gdn_state,
    ggml_heads,
    ggml_layer39_key_cache,
    ggml_layer39_value_cache,
    ggml_ne1_singleton_vector,
    replay_requested_output_rows,
    split_layer39_joint_q_gate,
    validate_semantic_sentinel_inventory,
    validate_genuine_result,
    semantic_sentinel_boundary_audit,
    softmax_ext_from_exact_operand_float64,
    verify_observed_rope_semantics,
    write_genuine_result,
)
from src.k2_trace_adapter import OrdinalTensorIdentity, TensorMetadataRecord  # noqa: E402
from src.two_layer_replay import (  # noqa: E402
    ArithmeticContract,
    AuthenticatedRoPEInputs,
    BoundaryComparison,
    compare_captured_boundary,
    replay_array_content_sha256,
)


def _metadata() -> ArithmeticMetadata:
    return ArithmeticMetadata(
        architecture="qwen35moe",
        hidden_width=2048,
        vocabulary_rows=248_320,
        expert_count=256,
        selected_experts=8,
        expert_width=512,
        query_heads=16,
        kv_heads=2,
        attention_head_width=256,
        attention_scale=0.0625,
        attention_scale_source="authenticated_absent_or_zero_override_inverse_sqrt_key_length",
        rms_epsilon=float(np.float32(1e-6)),
        rope_dimension_count=64,
        rope_dimension_sections=(11, 11, 10, 0),
        rope_frequency_base=10_000_000.0,
        gdn_key_heads=16,
        gdn_value_heads=32,
        gdn_head_width=128,
        gdn_conv_kernel=4,
        gdn_l2_epsilon=float(np.float32(1e-6)),
        gguf_access="read_only_file_backed_mmap_bounded_rows",
        q8_dequantization="ggml_q8_0_fp16_scale_times_signed_int8_code",
        continuous_accumulation="numpy_float64_matvec_not_backend_rounding_model",
        empirical_backend="captured_llama_cpp_float32_boundaries",
    )


def _comparison(*, absolute_error_max: float = 0.0) -> BoundaryComparison:
    """Create a finite controlled comparison for writer-gate tests."""

    return compare_captured_boundary(
        np.asarray([0.0], dtype=np.float32),
        np.asarray([absolute_error_max], dtype=np.float64),
        replay_contract=ArithmeticContract.CONTINUOUS_FLOAT64,
    )


def _inventory() -> tuple[BoundaryAudit, ...]:
    rows: list[BoundaryAudit] = []
    for role in EXPECTED_BOUNDARY_AUDIT_ROLES:
        if role == "l39_attention_probs_exact_captured_operand_operation_check":
            ordinal, layer, operation = 3720, 39, "SOFT_MAX"
        elif role == "final_logits_requested_rows":
            spec = ORDINAL_ROLES["final_logits"]
            ordinal, layer, operation = spec.ordinal, spec.layer, spec.operation
        else:
            spec = ORDINAL_ROLES[role]
            ordinal, layer, operation = spec.ordinal, spec.layer, spec.operation
        rows.append(semantic_sentinel_boundary_audit(
            role=role,
            ordinal=ordinal,
            layer=layer,
            operation=operation,
            comparison=_comparison(),
        ))
    return tuple(rows)


def _route_diagnostics() -> tuple[RouteDiagnostic, ...]:
    captured = tuple(range(8))
    return (
        RouteDiagnostic(
            layer=38,
            captured_route=captured,
            continuous_ranked_route=captured,
            route_set_matches=True,
            route_order_matches=True,
            captured_order_continuous_logits=tuple(float(8 - value) for value in captured),
            authenticated_captured_route_weights=(0.125,) * 8,
            continuous_route_weights=(0.125,) * 8,
            membership_gap=0.5,
        ),
        RouteDiagnostic(
            layer=39,
            captured_route=captured,
            continuous_ranked_route=(1, 0, 2, 3, 4, 5, 6, 7),
            route_set_matches=True,
            route_order_matches=False,
            captured_order_continuous_logits=(7.9, 8.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0),
            authenticated_captured_route_weights=(0.125,) * 8,
            continuous_route_weights=(0.125,) * 8,
            membership_gap=0.5,
        ),
    )


def _valid_partial_result() -> GenuineReplayResult:
    return GenuineReplayResult(
        schema=replay_module.REPLAY_SCHEMA,
        status="partial_output_head_semantic_diagnostic",
        scientific_use_authorized=False,
        input_authentication_passed=True,
        semantic_sentinel_passed=True,
        gate_a_replay_agreement_passed=False,
        complete_final_logits=False,
        model_reverified_after_replay=True,
        evidence_grade=replay_module.EVIDENCE_GRADE,
        token_position=0,
        model_sha256=replay_module.EXPECTED_MODEL_SHA256,
        manifest_sha256="1" * 64,
        graph_sha256=EXPECTED_GRAPH_SHA256,
        capture_map_sha256=EXPECTED_CAPTURE_MAP_SHA256,
        llama_cpp_commit=replay_module.EXPECTED_LLAMA_CPP_COMMIT,
        arithmetic_metadata=_metadata(),
        requested_output_rows=(0,),
        replayed_logits=(1.25,),
        captured_logits=(1.0,),
        route_diagnostics=_route_diagnostics(),
        boundary_audits=_inventory(),
        _seal=replay_module._RESULT_SEAL,
    )


def test_frozen_ordinal_registry_is_unique_and_pins_decisive_boundaries() -> None:
    assert EXPECTED_GRAPH_SHA256 == "0710daae69e4065fc41a54040b2e8bd79377b22af68b754272062941f2d0560d"
    assert EXPECTED_CAPTURE_MAP_SHA256 == "2c91822a951bbc7d5f54a83e0d6b7257320724c64e061a7d2e1c9a819b43045b"
    assert EXPECTED_CAPTURE_MAP_JSON_SHA256 == "af586ef6fec38ae61bcac5599d07b26d6e6f04f56d801af6426c7cbd21353909"
    roles = tuple(ORDINAL_ROLES.values())
    assert len({item.role for item in roles}) == len(roles)
    assert len({item.ordinal for item in roles}) == len(roles)
    assert ORDINAL_ROLES["suffix_entrance"].ordinal == 3593
    assert ORDINAL_ROLES["l38_state_before"].ordinal == 3634
    assert ORDINAL_ROLES["l38_state_after"].ordinal == 3636
    assert ORDINAL_ROLES["l39_query_post_rope"].ordinal == 3699
    assert ORDINAL_ROLES["l39_key_cache_after"].ordinal == 3715
    assert ORDINAL_ROLES["l39_attention_scores"].ordinal == 3719
    assert ORDINAL_ROLES["l39_attention_scores"].graph_identity_sha256 == (
        "a3f6a3fcd1055196476581431f637f708dda248c5072ebcafecaea325027b170"
    )
    assert ORDINAL_ROLES["final_logits"].ordinal == 3776
    assert all(len(item.graph_identity_sha256) == 64 for item in roles)


def test_ggml_axis_adapters_do_not_use_c_order_flattening() -> None:
    heads_raw = np.arange(3 * 2, dtype=np.float32).reshape(3, 2, 1, 1)
    assert np.array_equal(
        ggml_heads(heads_raw, role="heads"),
        np.array([[0, 2, 4], [1, 3, 5]], dtype=np.float32),
    )

    state_raw = np.arange(2 * 2 * 3, dtype=np.float32).reshape(2, 2, 3, 1)
    state = ggml_gdn_state(state_raw, role="state")
    assert state.shape == (3, 2, 2)
    assert state[2, 1, 0] == state_raw[0, 1, 2, 0]

    probs_raw = np.arange(5 * 1 * 3, dtype=np.float32).reshape(5, 1, 3, 1)
    probabilities = ggml_attention_probabilities(probs_raw, role="probs")
    assert probabilities.shape == (3, 5)
    assert probabilities[2, 4] == probs_raw[4, 0, 2, 0]


def test_layer39_key_and_value_cache_views_use_distinct_authenticated_strides() -> None:
    write_index = 22
    current = np.arange(512, dtype=np.float16).reshape(2, 256)

    # Ordinal 3715: ne0=width, ne1=head, ne2=token.
    key_raw = np.zeros((256, 2, 256, 1), dtype=np.float16)
    key_raw[:, :, write_index, 0] = current.T
    key_cache = ggml_layer39_key_cache(
        key_raw,
        role="l39_key_cache_after",
        byte_strides=(2, 512, 1024, 524_288),
    )
    assert key_cache.shape == (2, 256, 256)
    assert np.array_equal(key_cache[:, write_index, :], current)

    # Ordinal 3713: ne0=token, ne1=head, ne2=width. Applying the key
    # transpose here would incorrectly produce [head,width,token].
    value_raw = np.zeros((256, 2, 256, 1), dtype=np.float16)
    value_raw[write_index, :, :, 0] = current
    value_cache = ggml_layer39_value_cache(
        value_raw,
        role="l39_value_cache_after",
        byte_strides=(2, 262_144, 1024, 524_288),
    )
    assert value_cache.shape == (2, 256, 256)
    assert np.array_equal(value_cache[:, write_index, :], current)

    with pytest.raises(GenuineReplayError, match="byte strides differ"):
        ggml_layer39_value_cache(
            value_raw,
            role="l39_value_cache_after",
            byte_strides=(2, 512, 1024, 524_288),
        )


def test_exact_operand_softmax_is_separate_from_continuous_qk_accumulation() -> None:
    query = np.asarray(
        [[1.0, 2.0], [-1.0, 0.5], [0.25, -2.0], [1.5, 1.0]],
        dtype=np.float64,
    )
    keys = np.asarray(
        [
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            [[-1.0, 0.5], [2.0, -1.0], [0.5, 0.5]],
        ],
        dtype=np.float16,
    )
    scores = attention_qk_scores_float64(query, keys)
    expected_scores = np.vstack(
        [keys[0].astype(np.float64) @ query[index] for index in range(2)]
        + [keys[1].astype(np.float64) @ query[index] for index in range(2, 4)]
    )
    assert np.array_equal(scores, expected_scores)

    raw_scores = np.transpose(scores, (1, 0)).reshape(3, 1, 4, 1).astype(np.float32)
    assert np.array_equal(
        ggml_attention_scores(raw_scores, role="l39_attention_scores"),
        scores.astype(np.float32),
    )
    mask = np.asarray([0.0, 0.0, -np.inf], dtype=np.float32)
    probabilities = softmax_ext_from_exact_operand_float64(
        scores.astype(np.float32), mask, scale=0.5
    )
    logits = scores.astype(np.float32).astype(np.float64) * 0.5 + mask
    expected_exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    expected_probabilities = expected_exp / np.sum(
        expected_exp, axis=1, keepdims=True
    )
    assert np.allclose(probabilities, expected_probabilities, rtol=0.0, atol=0.0)
    assert np.all(probabilities[:, 2] == 0.0)
    assert BOUNDARY_SEMANTIC_SENTINELS[
        "l39_attention_probs_exact_captured_operand_operation_check"
    ].maximum_absolute_error == 2.0e-5


def test_ne1_singleton_vector_decodes_exact_beta_layout_only() -> None:
    beta_raw = np.arange(32, dtype=np.float32).reshape(1, 32, 1, 1)
    decoded = ggml_ne1_singleton_vector(beta_raw, role="l38_beta")
    assert decoded.shape == (32,)
    assert np.array_equal(decoded, np.arange(32, dtype=np.float32))

    for ambiguous in (
        np.zeros((2, 32, 1, 1), dtype=np.float32),
        np.zeros((1, 32, 2, 1), dtype=np.float32),
        np.zeros((1, 32), dtype=np.float32),
        np.zeros((32, 1, 1, 1), dtype=np.float32),
    ):
        with pytest.raises(GenuineReplayError, match=r"exact GGML \[1,N,1,1\]"):
            ggml_ne1_singleton_vector(ambiguous, role="l38_beta")


def test_layer39_q_gate_split_uses_pinned_per_head_strided_views() -> None:
    joint = np.arange(24, dtype=np.float64)
    query, gate = split_layer39_joint_q_gate(joint, query_heads=3, head_width=4)
    per_head = joint.reshape(3, 2, 4)
    assert np.array_equal(query, per_head[:, 0, :])
    assert np.array_equal(gate, per_head[:, 1, :])
    assert np.array_equal(query[1], np.asarray([8, 9, 10, 11]))
    assert np.array_equal(gate[1], np.asarray([12, 13, 14, 15]))
    assert not np.array_equal(query, joint[:12].reshape(3, 4))
    with pytest.raises(GenuineReplayError, match="width differs"):
        split_layer39_joint_q_gate(joint[:-1], query_heads=3, head_width=4)


def _rope_contract() -> AuthenticatedRoPEInputs:
    position = np.asarray([2, 2, 2, 0], dtype=np.int32)
    return AuthenticatedRoPEInputs(
        absolute_position=2,
        position_input=position,
        cache_position_coordinate=0,
        position_input_content_sha256=replay_array_content_sha256(position),
        pair_indices=np.asarray([[0, 2], [1, 3]], dtype=np.int64),
        cosine=np.asarray([0.0, 1.0]),
        sine=np.asarray([1.0, 0.0]),
        source_sha256="a" * 64,
    )


def test_rope_operation_audit_accepts_pinned_result_and_fails_at_exact_ordinal() -> None:
    pre = np.asarray([[1.0, 2.0, 3.0, 4.0], [-2.0, 0.5, 1.5, -1.0]])
    # pair (0,2) rotates by 90 degrees; pair (1,3) is unchanged.
    post = np.asarray([[-3.0, 2.0, 1.0, 4.0], [-1.5, 0.5, -2.0, -1.0]])
    verify_observed_rope_semantics(
        pre, post, _rope_contract(), ordinal=3699, name="Qcur-39"
    )
    corrupt = post.copy()
    corrupt[0, 0] += 0.25
    with pytest.raises(UnsupportedOrdinalError, match=r"ordinal 3699.*ROPE") as failure:
        verify_observed_rope_semantics(
            pre, corrupt, _rope_contract(), ordinal=3699, name="Qcur-39"
        )
    assert failure.value.ordinal == 3699


class _ToyReader:
    def __init__(self) -> None:
        self.expert_calls: list[tuple[int, int, str]] = []
        self.row_calls: list[tuple[int, int]] = []
        self.router_route: np.ndarray | None = None
        self.router_logits: np.ndarray | None = None

    def matvec_chunked(
        self, tensor_name: str, input_value: object, *, rows_per_chunk: int,
        expert: int | None = None, dtype: object = np.float64,
    ) -> np.ndarray:
        x = np.asarray(input_value, dtype=np.float64)
        if tensor_name.endswith("ffn_gate_inp.weight"):
            if self.router_logits is not None:
                return self.router_logits.copy()
            assert self.router_route is not None
            logits = np.full(256, -100.0)
            for rank, expert in enumerate(self.router_route):
                logits[int(expert)] = 100.0 - rank
            return logits
        if tensor_name.endswith("ffn_gate_shexp.weight"):
            return np.asarray([x.sum(), x[0], -x[1]])
        if tensor_name.endswith("ffn_up_shexp.weight"):
            return np.asarray([x[0], x[1], x.sum()])
        if tensor_name.endswith("ffn_down_shexp.weight"):
            return np.asarray([x[0], x[1], x[2], x.sum()])
        raise AssertionError(tensor_name)

    def expert_matvec_chunked(
        self, layer: int, expert: int, projection: str, input_value: object,
        *, rows_per_chunk: int, dtype: object = np.float64,
    ) -> np.ndarray:
        self.expert_calls.append((layer, expert, projection))
        x = np.asarray(input_value, dtype=np.float64)
        if projection == "gate":
            return np.asarray([x[0] + expert, x[1] - expert, x.sum()])
        if projection == "up":
            return np.asarray([x[1], x[2], x[3]])
        if projection == "down":
            return np.asarray([x[0], x[1], x[2], x.sum()])
        raise AssertionError(projection)

    def read_vector(self, tensor_name: str, *, dtype: object = np.float64) -> np.ndarray:
        assert tensor_name.endswith("ffn_gate_inp_shexp.weight")
        return np.asarray([0.25, -0.5, 0.75, 1.0])

    def read_rows(
        self, tensor_name: str, start: int, stop: int, *,
        expert: int | None = None, dtype: object = np.float64,
    ) -> np.ndarray:
        assert tensor_name == "output.weight" and expert is None
        self.row_calls.append((start, stop))
        return np.stack(
            [np.asarray([row, row + 1, row + 2, row + 3], dtype=np.float64)
             for row in range(start, stop)]
        )


def test_fixed_route_moe_opens_only_declared_selected_experts() -> None:
    reader = _ToyReader()
    route = np.asarray([7, 1, 250, 9, 44, 8, 13, 99], dtype=np.int32)
    weights = np.linspace(1.0, 8.0, 8)
    weights /= weights.sum()
    reader.router_route = route.astype(np.int64)
    result = _fixed_route_moe(
        reader,
        layer=38,
        hidden=np.asarray([1.0, -2.0, 0.5, 3.0]),
        route=route,
        route_weights=weights,
        rows_per_chunk=2,
    )
    assert np.array_equal(result.route, route.astype(np.int64))
    assert np.array_equal(result.continuous_ranked_route, route.astype(np.int64))
    assert result.route_order_matches is True
    assert result.continuous_membership_gap > 0.0
    assert np.all(np.diff(result.captured_order_continuous_logits) < 0.0)
    assert result.routed_gate.shape == (8, 3)
    assert result.routed_down.shape == (8, 4)
    assert result.output.shape == (4,)
    assert np.sum(result.route_weights) == pytest.approx(1.0)
    assert not np.allclose(result.route_weights, weights)
    assert {expert for _, expert, _ in reader.expert_calls} == set(route.tolist())
    assert len(reader.expert_calls) == 8 * 3
    assert [expert for _, expert, projection in reader.expert_calls if projection == "gate"] == route.tolist()
    with pytest.raises(GenuineReplayError, match="duplicate"):
        _fixed_route_moe(
            reader,
            layer=38,
            hidden=np.ones(4),
            route=np.asarray([1, 1, 2, 3, 4, 5, 6, 7]),
            route_weights=np.ones(8) / 8,
            rows_per_chunk=2,
        )
    # Internal ARGSORT order is not route-set semantics. The captured order is
    # retained as the canonical expert axis when membership is unchanged.
    reader.router_route = route[::-1].copy()
    reader.expert_calls.clear()
    permuted = _fixed_route_moe(
        reader,
        layer=39,
        hidden=np.ones(4),
        route=route,
        route_weights=weights,
        rows_per_chunk=2,
    )
    assert np.array_equal(permuted.route, route.astype(np.int64))
    assert np.array_equal(permuted.continuous_ranked_route, route[::-1])
    assert permuted.route_order_matches is False
    assert np.all(np.diff(permuted.captured_order_continuous_logits) > 0.0)
    assert [
        expert for _, expert, projection in reader.expert_calls if projection == "gate"
    ] == route.tolist()

    # A real membership change remains an exact fail-closed route failure.
    changed_set = route[::-1].copy()
    changed_set[0] = 2
    reader.router_route = changed_set
    with pytest.raises(UnsupportedOrdinalError, match=r"ordinal 3736.*top-k set differs"):
        _fixed_route_moe(
            reader,
            layer=39,
            hidden=np.ones(4),
            route=route,
            route_weights=weights,
            rows_per_chunk=2,
        )


def test_fixed_route_moe_rejects_exact_eighth_ninth_membership_tie() -> None:
    reader = _ToyReader()
    route = np.asarray([7, 1, 250, 9, 44, 8, 13, 99], dtype=np.int32)
    logits = np.full(256, -100.0, dtype=np.float64)
    for rank, expert in enumerate(route[:-1]):
        logits[int(expert)] = 100.0 - rank
    logits[int(route[-1])] = 90.0
    logits[2] = 90.0
    reader.router_logits = logits
    with pytest.raises(
        UnsupportedOrdinalError,
        match=r"ordinal 3736.*exact tie at the top-k membership boundary",
    ) as failure:
        _fixed_route_moe(
            reader,
            layer=39,
            hidden=np.ones(4),
            route=route,
            route_weights=np.ones(8) / 8,
            rows_per_chunk=2,
        )
    assert failure.value.ordinal == 3736


def test_fixed_route_permutation_keeps_weights_bound_to_expert_ids() -> None:
    route = np.asarray([7, 1, 250, 9, 44, 8, 13, 99], dtype=np.int32)
    ranking = route[::-1].copy()
    hidden = np.asarray([1.0, -2.0, 0.5, 3.0])

    forward_reader = _ToyReader()
    forward_reader.router_route = ranking
    forward = _fixed_route_moe(
        forward_reader,
        layer=39,
        hidden=hidden,
        route=route,
        route_weights=np.linspace(1.0, 8.0, 8) / 36.0,
        rows_per_chunk=2,
    )
    reverse_reader = _ToyReader()
    reverse_reader.router_route = ranking
    reverse = _fixed_route_moe(
        reverse_reader,
        layer=39,
        hidden=hidden,
        route=route[::-1],
        route_weights=np.linspace(8.0, 1.0, 8) / 36.0,
        rows_per_chunk=2,
    )

    forward_by_expert = {
        int(expert): (float(weight), down)
        for expert, weight, down in zip(
            forward.route, forward.route_weights, forward.routed_down
        )
    }
    reverse_by_expert = {
        int(expert): (float(weight), down)
        for expert, weight, down in zip(
            reverse.route, reverse.route_weights, reverse.routed_down
        )
    }
    assert set(forward_by_expert) == set(reverse_by_expert) == set(route.tolist())
    for expert in route:
        forward_weight, forward_down = forward_by_expert[int(expert)]
        reverse_weight, reverse_down = reverse_by_expert[int(expert)]
        assert forward_weight == pytest.approx(reverse_weight, rel=0.0, abs=0.0)
        assert np.array_equal(forward_down, reverse_down)
    assert np.allclose(forward.routed_aggregate, reverse.routed_aggregate, rtol=1e-15, atol=1e-15)


def test_requested_output_rows_are_coalesced_without_reordering() -> None:
    reader = _ToyReader()
    hidden = np.asarray([1.0, 2.0, -1.0, 0.5])
    rows = (9, 2, 3, 4, 12, 13, 14, 15)
    logits = replay_requested_output_rows(
        reader, hidden, rows, rows_per_chunk=3
    )
    expected = tuple(
        float(np.asarray([row, row + 1, row + 2, row + 3]) @ hidden)
        for row in rows
    )
    assert logits == expected
    assert reader.row_calls == [(2, 5), (9, 10), (12, 15), (15, 16)]


def test_ordinal_authentication_fails_on_first_exact_identity_mismatch() -> None:
    first = ORDINAL_ROLES["suffix_entrance"]
    identity = OrdinalTensorIdentity(
        token_position=0,
        callback_ask_ordinal=first.ordinal,
        local_graph_ordinal=first.ordinal,
        name="wrong-entrance",
        operation=first.operation,
        dtype=first.dtype,
        shape=first.shape,
        byte_strides=(4, 8192, 8192, 8192),
        sources=(),
    )
    metadata = TensorMetadataRecord(
        identity=identity,
        sequence_id="controlled",
        semantic_role="raw",
        byte_count=8192,
        payload_file="tensors.bin",
        payload_offset=0,
        payload_length=8192,
        payload_sha256="0" * 64,
        layer=first.layer,
    )
    capture = SimpleNamespace(
        require_ordinal=lambda token, ordinal: SimpleNamespace(metadata=metadata)
    )
    with pytest.raises(UnsupportedOrdinalError, match=r"ordinal 3593"):
        authenticate_ordinal_roles(capture, 0)  # type: ignore[arg-type]


def test_controlled_or_blocked_result_cannot_emit_scientific_files(tmp_path: Path) -> None:
    result = GenuineReplayResult(
        schema="rankbounds-genuine-two-layer-replay-v2",
        status="controlled_fixture",
        scientific_use_authorized=False,
        input_authentication_passed=False,
        semantic_sentinel_passed=False,
        gate_a_replay_agreement_passed=False,
        complete_final_logits=False,
        model_reverified_after_replay=False,
        evidence_grade="controlled_math_only_not_genuine_replay",
        token_position=0,
        model_sha256="0" * 64,
        manifest_sha256="1" * 64,
        graph_sha256=EXPECTED_GRAPH_SHA256,
        capture_map_sha256=EXPECTED_CAPTURE_MAP_SHA256,
        llama_cpp_commit="test",
        arithmetic_metadata=_metadata(),
        requested_output_rows=(0,),
        replayed_logits=(0.0,),
        captured_logits=(0.0,),
        route_diagnostics=(),
        boundary_audits=(),
        _seal=object(),
    )
    output = tmp_path / "scientific"
    with pytest.raises(GenuineReplayError, match="not constructed"):
        write_genuine_result(result, output)
    assert not output.exists()


def test_frozen_semantic_sentinel_rejects_large_error_at_exact_ordinal() -> None:
    threshold = BOUNDARY_SEMANTIC_SENTINELS["l38_query"]
    with pytest.raises(
        UnsupportedOrdinalError,
        match=r"ordinal 3621.*exceeded the frozen gross semantic sentinel",
    ) as failure:
        semantic_sentinel_boundary_audit(
            role="l38_query",
            ordinal=ORDINAL_ROLES["l38_query"].ordinal,
            layer=38,
            operation=ORDINAL_ROLES["l38_query"].operation,
            comparison=_comparison(
                absolute_error_max=threshold.maximum_absolute_error + 1e-3
            ),
        )
    assert failure.value.ordinal == 3621


def test_semantic_sentinel_inventory_rejects_missing_and_nonfinite_audits() -> None:
    inventory = _inventory()
    validate_semantic_sentinel_inventory(inventory)
    with pytest.raises(GenuineReplayError, match="boundary inventory mismatch"):
        validate_semantic_sentinel_inventory(inventory[:-1])

    first = inventory[0]
    forged_comparison = replace(first.comparison, absolute_error_max=float("nan"))
    forged = (replace(first, comparison=forged_comparison), *inventory[1:])
    with pytest.raises(UnsupportedOrdinalError, match="NaN or infinity"):
        validate_semantic_sentinel_inventory(forged)

    inconsistent_comparison = replace(
        first.comparison,
        normalized_root_mean_square_error=(
            first.comparison.normalized_root_mean_square_error + 0.25
        ),
    )
    inconsistent = (replace(first, comparison=inconsistent_comparison), *inventory[1:])
    with pytest.raises(UnsupportedOrdinalError, match="scale-aware telemetry is inconsistent"):
        validate_semantic_sentinel_inventory(inconsistent)


def test_partial_writer_is_explicitly_partial_and_scientifically_unauthorized(
    tmp_path: Path,
) -> None:
    result = _valid_partial_result()
    validate_genuine_result(result)
    output = tmp_path / "partial-replay"
    write_genuine_result(result, output)
    assert (output / "summary.json").is_file()
    report = (output / "REPORT.md").read_text(encoding="utf-8")
    assert "Status: PARTIAL DIAGNOSTIC" in report
    assert "Gate-A replay agreement passed: false" in report
    status = (output / "STATUS.md").read_text(encoding="utf-8")
    assert "status: partial_output_head_semantic_diagnostic" in status
    assert "scientific_use_authorized: false" in status
    assert "semantic_sentinel_passed: true" in status
    assert "gate_a_replay_agreement_passed: false" in status
    assert "gate_a_threshold_selected: false" in status
    assert (output / "tables" / "replay_gross_semantic_sentinels.csv").is_file()
    assert (
        output / "tables" / "controlled_float32_float64_operation_metrics.csv"
    ).is_file()
    boundary_csv_header = (
        output / "tables" / "replay_gross_semantic_sentinels.csv"
    ).read_text(encoding="utf-8").splitlines()[0]
    assert "captured_l2_norm" in boundary_csv_header
    assert "normalized_root_mean_square_error" in boundary_csv_header
    assert "relative_l2_error_defined" in boundary_csv_header
    assert (output / "tables" / "router_order_diagnostics.csv").is_file()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    layer39 = summary["route_diagnostics"][1]
    assert layer39["captured_route"] == list(range(8))
    assert layer39["continuous_ranked_route"] == [1, 0, 2, 3, 4, 5, 6, 7]
    assert layer39["route_set_matches"] is True
    assert layer39["route_order_matches"] is False
    assert layer39["membership_gap"] == 0.5
    boundary = summary["boundary_audits"][0]
    for field in (
        "captured_absolute_max",
        "replayed_absolute_max",
        "captured_l2_norm",
        "replayed_l2_norm",
        "error_l2_norm",
        "error_root_mean_square",
        "normalized_root_mean_square_error",
        "relative_l2_error",
        "relative_l2_error_defined",
        "max_error_over_max_one_captured_absolute_max",
    ):
        assert field in boundary
    assert boundary["comparison_schema"] == "rankbounds-boundary-comparison-v2"
    telemetry = summary["scale_aware_boundary_telemetry_contract"]
    assert telemetry["gate_a_threshold_selected"] is False
    assert telemetry["used_for_gate_a"] is False
    controlled = summary["controlled_float32_float64_operation_metrics"]
    assert [item["operation"] for item in controlled] == [
        "scalar_order_matvec", "rmsnorm", "softmax", "swiglu"
    ]
    assert all(item["gate_a_threshold_selected"] is False for item in controlled)
    assert "Layer 39: set matches=true; order matches=false" in report


def test_result_validation_fails_closed_for_a_real_route_set_change() -> None:
    result = _valid_partial_result()
    layer39 = result.route_diagnostics[1]
    forged = replace(
        layer39,
        continuous_ranked_route=(1, 0, 2, 3, 4, 5, 6, 99),
        route_set_matches=False,
    )
    with pytest.raises(GenuineReplayError, match="does not preserve fixed-route membership"):
        validate_genuine_result(replace(result, route_diagnostics=(result.route_diagnostics[0], forged)))


def test_forged_full_coverage_cannot_upgrade_sampled_output_rows() -> None:
    forged = replace(
        _valid_partial_result(),
        status="full_output_head_semantic_diagnostic",
        complete_final_logits=True,
    )
    with pytest.raises(GenuineReplayError, match="full-output-head declaration"):
        validate_genuine_result(forged)


def test_even_declared_full_rows_cannot_authorize_under_sentinel_only_policy() -> None:
    vocabulary_rows = _metadata().vocabulary_rows
    full_diagnostic = replace(
        _valid_partial_result(),
        status="full_output_head_semantic_diagnostic",
        complete_final_logits=True,
        requested_output_rows=tuple(range(vocabulary_rows)),
        replayed_logits=(0.0,) * vocabulary_rows,
        captured_logits=(0.0,) * vocabulary_rows,
    )
    validate_genuine_result(full_diagnostic)
    forged = replace(full_diagnostic, scientific_use_authorized=True)
    with pytest.raises(
        GenuineReplayError,
        match="sentinel-only replay cannot pass Gate A or authorize scientific use",
    ):
        validate_genuine_result(forged)


def test_transactional_writer_removes_staging_tree_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _valid_partial_result()
    output = tmp_path / "transaction-failure"

    def fail_after_partial_write(_result: GenuineReplayResult, staging: Path) -> None:
        (staging / "partial.txt").write_text("not publishable", encoding="utf-8")
        raise RuntimeError("controlled write failure")

    monkeypatch.setattr(replay_module, "_write_result_tree", fail_after_partial_write)
    with pytest.raises(RuntimeError, match="controlled write failure"):
        write_genuine_result(result, output)
    assert not output.exists()
    assert list(tmp_path.glob(".transaction-failure.staging-*")) == []


MODEL = REPO_ROOT / "Qwen3.6-35B-A3B-Q8_0.gguf"


@pytest.mark.skipif(not MODEL.is_file(), reason="authoritative GGUF is not present")
def test_authoritative_gguf_binds_expected_arithmetic_metadata_without_payload_decode() -> None:
    index = read_gguf_index(MODEL)
    metadata = authenticate_arithmetic_metadata(index)
    assert metadata.architecture == "qwen35moe"
    assert metadata.hidden_width == 2048
    assert metadata.attention_scale == 0.0625
    assert metadata.attention_scale_source == (
        "authenticated_absent_or_zero_override_inverse_sqrt_key_length"
    )
    assert metadata.rope_dimension_sections == (11, 11, 10, 0)
    assert metadata.gdn_value_heads == 32
    assert metadata.gdn_l2_epsilon == float(np.float32(1e-6))

    explicit_metadata = dict(index.metadata)
    explicit_metadata["qwen35moe.attention.scale"] = 0.125
    explicit = authenticate_arithmetic_metadata(
        replace(index, metadata=MappingProxyType(explicit_metadata))
    )
    assert explicit.attention_scale == 0.125
    assert explicit.attention_scale_source == "authenticated_explicit_gguf_override"

    zero_metadata = dict(index.metadata)
    zero_metadata["qwen35moe.attention.scale"] = 0.0
    zero = authenticate_arithmetic_metadata(
        replace(index, metadata=MappingProxyType(zero_metadata))
    )
    assert zero.attention_scale == 0.0625

    invalid_metadata = dict(index.metadata)
    invalid_metadata["qwen35moe.attention.scale"] = -0.125
    with pytest.raises(GenuineReplayError, match="finite and positive"):
        authenticate_arithmetic_metadata(
            replace(index, metadata=MappingProxyType(invalid_metadata))
        )
