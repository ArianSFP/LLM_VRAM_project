"""Model-free reader/replay tests; no captured-trace claim is made."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR))

from src.gguf_tensor_reader import (  # noqa: E402
    GGMLType,
    GGUFArraySummary,
    GGUFIndex,
    GGUFReadError,
    GGUFReadLimits,
    GGUFValueType,
    Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_ELEMENTS,
    QwenGeometryExpectations,
    ReadOnlyGGUFTensorReader,
    TensorDescriptor,
    read_gguf_index,
    validate_qwen35moe_geometry,
)
from src.two_layer_replay import (  # noqa: E402
    ArithmeticContract,
    LAYER38_GDN_ROLES,
    MissingReplayBoundaryError,
    ReplayError,
    TraceBoundaryRef,
    TraceBoundaryStore,
    TraceBoundaryValue,
    compare_captured_boundary,
    complete_moe_float64,
    depthwise_causal_conv1d_float64,
    apply_authenticated_rope_float64,
    final_head_logits_float64,
    full_attention_kv_step_float64,
    gated_delta_net_float64,
    gated_delta_net_scalar_float32_reference,
    gated_delta_postprocess_float64,
    prepare_full_attention_inputs_float64,
    prepare_gated_delta_inputs_float64,
    replay_layer38_gdn_from_trace,
    residual_add_float64,
    rmsnorm_float64,
    routed_moe_float64,
    router_topk_float64,
    shared_moe_float64,
    shared_moe_from_loader_float64,
    transformer_block_from_attention_float64,
)


ALIGNMENT = 32


def _string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _metadata(key: str, value_type: GGUFValueType, value: object) -> bytes:
    result = bytearray(_string(key))
    result += struct.pack("<I", int(value_type))
    if value_type == GGUFValueType.STRING:
        result += _string(str(value))
    elif value_type == GGUFValueType.UINT32:
        result += struct.pack("<I", int(value))
    elif value_type == GGUFValueType.ARRAY:
        element_type, values = value
        result += struct.pack("<IQ", int(element_type), len(values))
        for item in values:
            result += _string(str(item))
    else:  # pragma: no cover - fixture guard
        raise AssertionError(value_type)
    return bytes(result)


def _q8_payload(dimensions: tuple[int, ...], tensor_seed: int) -> bytes:
    input_width = dimensions[0]
    rows = dimensions[1]
    experts = dimensions[2] if len(dimensions) == 3 else 1
    result = bytearray()
    for expert in range(experts):
        for row in range(rows):
            for block in range(input_width // Q8_0_BLOCK_ELEMENTS):
                scale = np.float16(0.25 * (1 + (tensor_seed + expert + row + block) % 4))
                codes = np.asarray(
                    [
                        ((tensor_seed * 11 + expert * 7 + row * 5 + block * 3 + index) % 31) - 15
                        for index in range(Q8_0_BLOCK_ELEMENTS)
                    ],
                    dtype=np.int8,
                )
                result += scale.tobytes()
                result += codes.tobytes()
    return bytes(result)


def _write_tiny_gguf(path: Path) -> dict[str, np.ndarray]:
    metadata = [
        _metadata("general.architecture", GGUFValueType.STRING, "tiny"),
        _metadata("general.alignment", GGUFValueType.UINT32, ALIGNMENT),
        _metadata(
            "general.tags",
            GGUFValueType.ARRAY,
            (GGUFValueType.STRING, ("one", "two", "three")),
        ),
    ]
    vector = np.asarray([1.25, -2.0, 0.5, 3.0], dtype="<f4")
    matrix = np.asarray(
        [[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, 2.5, -3.0], [7.0, 8.0, 9.0, 10.0]],
        dtype="<f4",
    )
    definitions = [
        ("matrix.q8", (64, 3), int(GGMLType.Q8_0), _q8_payload((64, 3), 1)),
        ("experts.q8", (64, 2, 2), int(GGMLType.Q8_0), _q8_payload((64, 2, 2), 2)),
        ("vector.f32", (4,), int(GGMLType.F32), vector.tobytes()),
        ("matrix.f32", (4, 3), int(GGMLType.F32), matrix.tobytes()),
    ]
    tensor_records: list[tuple[str, tuple[int, ...], int, int, bytes]] = []
    payload = bytearray()
    for name, dimensions, type_id, encoded in definitions:
        padding = (-len(payload)) % ALIGNMENT
        payload += b"\x00" * padding
        tensor_records.append((name, dimensions, type_id, len(payload), encoded))
        payload += encoded
    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, len(tensor_records), len(metadata))
    for item in metadata:
        header += item
    for name, dimensions, type_id, offset, _ in tensor_records:
        header += _string(name)
        header += struct.pack("<I", len(dimensions))
        header += struct.pack("<" + "Q" * len(dimensions), *dimensions)
        header += struct.pack("<IQ", type_id, offset)
    header += b"\x00" * (-len(header) % ALIGNMENT)
    path.write_bytes(bytes(header + payload))
    return {"vector": vector.astype(np.float64), "matrix": matrix.astype(np.float64)}


def _expected_q8_rows(
    dimensions: tuple[int, ...], tensor_seed: int, expert: int, start: int, stop: int
) -> np.ndarray:
    rows = []
    for row in range(start, stop):
        values = []
        for block in range(dimensions[0] // 32):
            scale = float(np.float16(0.25 * (1 + (tensor_seed + expert + row + block) % 4)))
            codes = np.asarray(
                [((tensor_seed * 11 + expert * 7 + row * 5 + block * 3 + index) % 31) - 15 for index in range(32)],
                dtype=np.float64,
            )
            values.extend(codes * scale)
        rows.append(values)
    return np.asarray(rows, dtype=np.float64)


def test_read_only_mmap_index_and_bounded_q8_f32_payload_access(tmp_path: Path) -> None:
    path = tmp_path / "tiny.gguf"
    expected = _write_tiny_gguf(path)
    index = read_gguf_index(
        path,
        limits=GGUFReadLimits(max_materialized_array_elements=1),
    )
    assert index.access_mode == "read_only_file_backed_mmap"
    assert index.version == 3
    assert len(index.tensors) == 4
    tags = index.metadata["general.tags"]
    assert isinstance(tags, GGUFArraySummary)
    assert tags.length == 3 and tags.values is None

    reader = ReadOnlyGGUFTensorReader(index)
    q8_rows = reader.read_rows("matrix.q8", 1, 3)
    assert np.array_equal(q8_rows, _expected_q8_rows((64, 3), 1, 0, 1, 3))
    assert not q8_rows.flags.writeable
    expert = reader.read_rows("experts.q8", 0, 2, expert=1)
    assert np.array_equal(expert, _expected_q8_rows((64, 2, 2), 2, 1, 0, 2))
    assert np.array_equal(reader.read_vector("vector.f32"), expected["vector"])
    assert np.array_equal(reader.read_rows("matrix.f32", 0, 3), expected["matrix"])
    vector = np.array([0.5, -1.0, 2.0, 0.25])
    assert np.allclose(
        reader.matvec_chunked("matrix.f32", vector, rows_per_chunk=1),
        expected["matrix"] @ vector,
    )
    chunks = list(reader.iter_row_chunks("matrix.q8", rows_per_chunk=2))
    assert [(start, stop) for start, stop, _ in chunks] == [(0, 2), (2, 3)]
    assert np.array_equal(np.vstack([values for _, _, values in chunks]), _expected_q8_rows((64, 3), 1, 0, 0, 3))


def test_reader_fails_closed_on_bad_ranges_types_and_memory_limits(tmp_path: Path) -> None:
    path = tmp_path / "tiny.gguf"
    _write_tiny_gguf(path)
    reader = ReadOnlyGGUFTensorReader(
        path,
        limits=GGUFReadLimits(max_dequantized_bytes=100),
    )
    with pytest.raises(MemoryError, match="dequantized"):
        reader.read_rows("matrix.q8", 0, 1)
    with pytest.raises(IndexError, match="row range"):
        reader.read_rows("matrix.f32", 2, 4)
    with pytest.raises(ValueError, match="expert ID"):
        reader.read_rows("matrix.q8", 0, 1, expert=0)
    with pytest.raises(ValueError, match="requires an expert"):
        reader.read_rows("experts.q8", 0, 1)
    bad_magic = tmp_path / "bad.gguf"
    bad_magic.write_bytes(b"not a gguf")
    with pytest.raises(GGUFReadError, match="magic"):
        read_gguf_index(bad_magic)


def _encoded_bytes(type_id: int, dimensions: tuple[int, ...]) -> int:
    elements = int(np.prod(dimensions))
    if type_id == int(GGMLType.Q8_0):
        return elements // 32 * 34
    if type_id == int(GGMLType.F32):
        return elements * 4
    raise AssertionError(type_id)


def _synthetic_authoritative_index() -> GGUFIndex:
    expectations = QwenGeometryExpectations()
    tensors: list[TensorDescriptor] = []
    offset = 0

    def add(name: str, dimensions: tuple[int, ...], type_id: GGMLType) -> None:
        nonlocal offset
        encoded = _encoded_bytes(int(type_id), dimensions)
        tensors.append(
            TensorDescriptor(
                index=len(tensors),
                name=name,
                dimensions=dimensions,
                ggml_type=int(type_id),
                relative_offset=offset,
                absolute_offset=offset,
                encoded_bytes=encoded,
            )
        )
        offset += encoded

    h, i, e = expectations.hidden_width, expectations.expert_intermediate_width, expectations.experts
    for layer in range(expectations.layers):
        add(f"blk.{layer}.ffn_gate_exps.weight", (h, i, e), GGMLType.Q8_0)
        add(f"blk.{layer}.ffn_up_exps.weight", (h, i, e), GGMLType.Q8_0)
        add(f"blk.{layer}.ffn_down_exps.weight", (i, h, e), GGMLType.Q8_0)
    add("output.weight", (h, expectations.vocabulary_rows), GGMLType.Q8_0)
    add("output_norm.weight", (h,), GGMLType.F32)
    specs = {
        "blk.38.attn_norm.weight": ((h,), GGMLType.F32),
        "blk.38.attn_gate.weight": ((h, 4096), GGMLType.Q8_0),
        "blk.38.attn_qkv.weight": ((h, 8192), GGMLType.Q8_0),
        "blk.38.ssm_alpha.weight": ((h, 32), GGMLType.Q8_0),
        "blk.38.ssm_beta.weight": ((h, 32), GGMLType.Q8_0),
        "blk.38.ssm_conv1d.weight": ((4, 8192), GGMLType.F32),
        "blk.38.ssm_dt.bias": ((32,), GGMLType.F32),
        "blk.38.ssm_a": ((32,), GGMLType.F32),
        "blk.38.ssm_norm.weight": ((128,), GGMLType.F32),
        "blk.38.ssm_out.weight": ((4096, h), GGMLType.Q8_0),
        "blk.39.attn_norm.weight": ((h,), GGMLType.F32),
        "blk.39.attn_q.weight": ((h, 8192), GGMLType.Q8_0),
        "blk.39.attn_k.weight": ((h, 512), GGMLType.Q8_0),
        "blk.39.attn_v.weight": ((h, 512), GGMLType.Q8_0),
        "blk.39.attn_q_norm.weight": ((256,), GGMLType.F32),
        "blk.39.attn_k_norm.weight": ((256,), GGMLType.F32),
        "blk.39.attn_output.weight": ((4096, h), GGMLType.Q8_0),
    }
    for layer in (38, 39):
        specs.update(
            {
                f"blk.{layer}.post_attention_norm.weight": ((h,), GGMLType.F32),
                f"blk.{layer}.ffn_gate_inp.weight": ((h, e), GGMLType.F32),
                f"blk.{layer}.ffn_gate_inp_shexp.weight": ((h,), GGMLType.F32),
                f"blk.{layer}.ffn_gate_shexp.weight": ((h, i), GGMLType.Q8_0),
                f"blk.{layer}.ffn_up_shexp.weight": ((h, i), GGMLType.Q8_0),
                f"blk.{layer}.ffn_down_shexp.weight": ((i, h), GGMLType.Q8_0),
            }
        )
    for name, (dimensions, type_id) in specs.items():
        add(name, dimensions, type_id)
    metadata = {
        "general.architecture": expectations.architecture,
        "qwen35moe.block_count": expectations.layers,
        "qwen35moe.expert_count": expectations.experts,
        "qwen35moe.expert_used_count": expectations.selected_experts,
        "qwen35moe.embedding_length": expectations.hidden_width,
        "qwen35moe.expert_feed_forward_length": expectations.expert_intermediate_width,
    }
    return GGUFIndex(
        path=Path("synthetic-not-opened.gguf"),
        version=3,
        metadata=metadata,
        metadata_types={},
        tensors=tuple(tensors),
        data_offset=0,
        alignment=32,
        file_size=offset,
    )


def test_authoritative_qwen_geometry_validation_is_metadata_only_and_strict() -> None:
    index = _synthetic_authoritative_index()
    validation = validate_qwen35moe_geometry(index)
    assert validation.metadata_only
    assert validation.routed_tensor_count == 120
    assert validation.layer38_attention_kind == "GATED_DELTA_NET"
    assert validation.layer39_attention_kind == "FULL_ATTENTION_KV_CACHE"
    target = next(i for i, tensor in enumerate(index.tensors) if tensor.name == "blk.39.attn_k.weight")
    tensors = list(index.tensors)
    tensors[target] = replace(tensors[target], dimensions=(2048, 256))
    with pytest.raises(GGUFReadError, match="dimensions"):
        validate_qwen35moe_geometry(replace(index, tensors=tuple(tensors)))


def test_rmsnorm_residual_and_observed_ssm_convolution_primitives() -> None:
    value = np.array([1.0, -2.0, 3.0])
    gain = np.array([0.5, 1.0, -1.5])
    expected = value / np.sqrt(np.mean(value * value) + 1e-6) * gain
    assert np.allclose(rmsnorm_float64(value, gain, epsilon=1e-6), expected)
    assert np.array_equal(residual_add_float64(value, -value), np.zeros(3))
    history = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    kernel = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
    output = depthwise_causal_conv1d_float64(history, kernel)
    assert np.allclose(output[0], [1.0 + 4.0 + 9.0, -10.0 + 10.0 + 60.0])
    assert np.allclose(output[1], [2.0 + 6.0 + 12.0, -20.0 + 15.0 + 80.0])


def test_gated_delta_net_state_update_broadcast_and_snapshots() -> None:
    query = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
    key = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
    # Two value heads exercise the observed modulo broadcast from fewer Q/K heads.
    value = np.array(
        [
            [[2.0, 3.0], [1.0, -1.0]],
            [[4.0, 5.0], [-2.0, 2.0]],
        ]
    )
    gate = np.zeros((2, 2))
    beta = np.ones((2, 2))
    state = np.zeros((2, 2, 2))
    result = gated_delta_net_float64(
        query, key, value, gate, beta, state, snapshot_count=2
    )
    assert result.arithmetic_contract == ArithmeticContract.CONTINUOUS_FLOAT64
    assert result.output.shape == (2, 2, 2)
    assert np.allclose(result.output[0, 0], np.array([2.0, 3.0]) / np.sqrt(2.0))
    assert np.array_equal(result.newest_first_state_snapshots[0], result.final_state)
    assert result.newest_first_state_snapshots.shape == (2, 2, 2, 2)
    reference = gated_delta_net_scalar_float32_reference(
        query, key, value, gate, beta, state, snapshot_count=2
    )
    assert reference.arithmetic_contract == ArithmeticContract.SCALAR_ORDER_FLOAT32_REFERENCE
    assert np.allclose(reference.output, result.output, rtol=2e-6, atol=2e-6)


def test_observed_gdn_preparation_and_gated_postprocess_are_explicit() -> None:
    raw_convolution = np.array([[1.0, 2.0, -1.0, 0.5, 0.2, -0.3, 1.1, -0.7]])
    prepared = prepare_gated_delta_inputs_float64(
        raw_convolution,
        np.array([[0.2, -0.4]]),
        np.array([[1.0, -1.0]]),
        np.array([0.1, 0.3]),
        np.array([-0.5, -1.0]),
        key_heads=1,
        value_heads=2,
        head_width=2,
        l2_epsilon=1e-6,
    )
    assert prepared.query.shape == (1, 1, 2)
    assert prepared.key.shape == (1, 1, 2)
    assert prepared.value.shape == (1, 2, 2)
    assert np.allclose(np.linalg.norm(prepared.query, axis=-1), 1.0)
    assert np.all(prepared.log_decay < 0.0)
    assert np.all((prepared.beta > 0.0) & (prepared.beta < 1.0))
    core = np.array([[[0.5, -0.2], [0.1, 0.7]]])
    z = np.array([[[0.3, -0.4], [1.0, 0.2]]])
    projection = np.arange(12, dtype=np.float64).reshape(3, 4) / 10.0
    post = gated_delta_postprocess_float64(
        core, z, np.array([1.0, 0.8]), projection, epsilon=1e-6
    )
    assert post.normalized.shape == core.shape
    assert post.gated.shape == core.shape
    assert np.allclose(post.projected[0], projection @ post.gated[0].ravel())


def test_layer39_joint_query_gate_split_norm_and_authenticated_rope() -> None:
    joint = np.array([1.0, 2.0, 0.2, -0.4, -1.0, 0.5, 0.7, 0.1])
    prepared = prepare_full_attention_inputs_float64(
        joint,
        np.array([0.4, -0.3]),
        np.array([1.2, 0.8]),
        np.ones(2),
        np.ones(2),
        query_heads=2,
        kv_heads=1,
        head_width=2,
        rms_epsilon=1e-6,
    )
    assert prepared.query_pre_rope.shape == (2, 2)
    assert np.array_equal(prepared.query_gate, np.array([[0.2, -0.4], [0.7, 0.1]]))
    rotated = apply_authenticated_rope_float64(
        prepared.query_pre_rope,
        np.array([[0, 1]]),
        np.array([0.0]),
        np.array([1.0]),
    )
    assert np.allclose(rotated[:, 0], -prepared.query_pre_rope[:, 1])
    assert np.allclose(rotated[:, 1], prepared.query_pre_rope[:, 0])
    with pytest.raises(ValueError, match="disjoint"):
        apply_authenticated_rope_float64(
            prepared.query_pre_rope,
            np.array([[0, 1], [1, 0]]),
            np.ones(2),
            np.zeros(2),
        )


def test_full_attention_kv_cache_gqa_gate_mask_and_projection() -> None:
    query = np.array([[1.0, 0.0], [0.0, 1.0]])
    key = np.array([[0.0, 1.0]])
    value = np.array([[0.0, 4.0]])
    past_key = np.array([[[1.0, 0.0]]])
    past_value = np.array([[[2.0, 0.0]]])
    output_weight = np.eye(4)
    result = full_attention_kv_step_float64(
        query,
        key,
        value,
        past_key,
        past_value,
        scale=1.0,
        query_gate=np.zeros((2, 2)),
        additive_mask=np.array([0.0, 0.0]),
        output_weight=output_weight,
    )
    assert result.key_cache.shape == (1, 2, 2)
    assert np.allclose(np.sum(result.probabilities, axis=1), 1.0)
    assert np.allclose(result.gated_heads, 0.5 * result.pregate_heads)
    assert np.allclose(result.projected_output, result.gated_heads.ravel())
    masked = full_attention_kv_step_float64(
        query,
        key,
        value,
        past_key,
        past_value,
        scale=1.0,
        additive_mask=np.array([-np.inf, 0.0]),
    )
    assert np.array_equal(masked.probabilities[:, 0], np.zeros(2))
    with pytest.raises(ReplayError, match="fully masked"):
        full_attention_kv_step_float64(
            query,
            key,
            value,
            past_key,
            past_value,
            scale=1.0,
            additive_mask=np.array([-np.inf, -np.inf]),
        )


def test_router_routed_and_shared_moe_are_exact_and_projection_bounded() -> None:
    hidden = np.array([0.5, -1.0, 2.0])
    router = router_topk_float64(hidden, np.zeros((4, 3)), selected_count=2)
    assert np.array_equal(router.selected_experts, np.array([0, 1]))
    assert np.allclose(router.selected_weights, np.array([0.5, 0.5]))
    matrices = {
        (0, "gate"): np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        (0, "up"): np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        (0, "down"): np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]]),
        (1, "gate"): np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        (1, "up"): np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        (1, "down"): np.array([[0.5, 0.0], [0.0, -0.5], [1.0, 1.0]]),
    }
    calls: list[tuple[int, str]] = []

    def loader(expert: int, projection: str) -> np.ndarray:
        calls.append((expert, projection))
        return matrices[(expert, projection)]

    routed = routed_moe_float64(
        hidden,
        loader,
        selected_experts=np.array([0, 1]),
        routing_weights=np.array([0.6, 0.4]),
    )
    assert calls == [
        (0, "gate"), (0, "up"), (0, "down"),
        (1, "gate"), (1, "up"), (1, "down"),
    ]
    assert np.allclose(routed.aggregate, 0.6 * routed.down_outputs[0] + 0.4 * routed.down_outputs[1])
    shared = shared_moe_float64(
        hidden,
        np.array([0.2, -0.1, 0.3]),
        matrices[(0, "gate")],
        matrices[(0, "up")],
        matrices[(0, "down")],
    )
    shared_calls: list[str] = []

    def shared_loader(projection: str) -> np.ndarray:
        shared_calls.append(projection)
        return matrices[(0, projection)]

    shared_loaded = shared_moe_from_loader_float64(
        hidden,
        np.array([0.2, -0.1, 0.3]),
        shared_loader,
    )
    assert shared_calls == ["gate", "up", "down"]
    assert np.allclose(shared_loaded.gated_output, shared.gated_output)
    combined = complete_moe_float64(routed, shared)
    assert np.allclose(combined.output, routed.aggregate + shared.gated_output)


def _trace_value(
    token: int,
    layer: int,
    role: str,
    local_ordinal: int,
    value: np.ndarray,
    graph_nodes: int,
) -> TraceBoundaryValue:
    return TraceBoundaryValue(
        ref=TraceBoundaryRef(token, layer, role, local_ordinal),
        callback_ask_ordinal=token * graph_nodes + local_ordinal,
        name=f"controlled_{role}",
        operation="CONTROLLED",
        value=value,
    )


def test_ordinal_qualified_trace_store_drives_gdn_and_missing_roles_block() -> None:
    token = 3
    graph_nodes = 16
    arrays = {
        "query_predelta": np.array([[[1.0, 0.0]]]),
        "key_predelta": np.array([[[1.0, 0.0]]]),
        "value_predelta": np.array([[[2.0, 3.0]]]),
        "log_decay": np.array([[0.0]]),
        "beta_sigmoid": np.array([[1.0]]),
        "state_before": np.zeros((1, 2, 2)),
    }
    refs = {
        role: TraceBoundaryRef(token, 38, role, ordinal)
        for ordinal, role in enumerate(LAYER38_GDN_ROLES)
    }
    records = [
        _trace_value(token, 38, role, ordinal, arrays[role], graph_nodes)
        for ordinal, role in enumerate(LAYER38_GDN_ROLES)
    ]
    store = TraceBoundaryStore(records, graph_node_count=graph_nodes)
    result = replay_layer38_gdn_from_trace(store, refs)
    assert np.allclose(result.output[0, 0], np.array([2.0, 3.0]) / np.sqrt(2.0))
    missing_refs = dict(refs)
    missing_refs.pop("state_before")
    with pytest.raises(MissingReplayBoundaryError, match="missing"):
        replay_layer38_gdn_from_trace(store, missing_refs)
    duplicate = records + [records[0]]
    with pytest.raises(ValueError, match="duplicate"):
        TraceBoundaryStore(duplicate, graph_node_count=graph_nodes)


def test_block_final_head_and_empirical_comparison_remain_separate_contracts() -> None:
    layer_input = np.array([0.2, -0.4, 0.8])
    attention = np.array([0.1, 0.3, -0.2])
    norm_weight = np.array([1.0, 0.8, 1.2])
    block = transformer_block_from_attention_float64(
        layer_input,
        attention,
        norm_weight,
        lambda normalized: 0.25 * normalized,
        epsilon=1e-6,
    )
    assert np.allclose(block.layer_output, block.attention_residual + block.moe_output)
    head_rows = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, -1.0, 0.5], [-0.2, 0.3, 0.7]]
    )
    calls: list[tuple[int, int]] = []

    def rows(start: int, stop: int) -> np.ndarray:
        calls.append((start, stop))
        return head_rows[start:stop]

    normalized, logits = final_head_logits_float64(
        block.layer_output,
        np.ones(3),
        rows,
        vocabulary_rows=5,
        rows_per_chunk=2,
        epsilon=1e-6,
    )
    assert calls == [(0, 2), (2, 4), (4, 5)]
    assert np.allclose(logits, head_rows @ normalized)
    comparison = compare_captured_boundary(
        logits.astype(np.float32),
        logits,
        replay_contract=ArithmeticContract.CONTINUOUS_FLOAT64,
    )
    assert comparison.replay_contract == ArithmeticContract.CONTINUOUS_FLOAT64
    assert comparison.evidence == "empirical_boundary_comparison_not_universal_bound"


def test_replay_shape_and_state_failures_never_become_zeros() -> None:
    with pytest.raises(ValueError, match="multiple"):
        gated_delta_net_float64(
            np.zeros((1, 2, 2)),
            np.zeros((1, 2, 2)),
            np.zeros((1, 3, 2)),
            np.zeros((1, 3)),
            np.ones((1, 3)),
            np.zeros((3, 2, 2)),
        )
    with pytest.raises(MissingReplayBoundaryError, match="requires"):
        routed_moe_float64(np.ones(3), lambda _expert, _projection: np.eye(3))
    with pytest.raises(ValueError, match="cache geometry"):
        full_attention_kv_step_float64(
            np.ones((2, 2)),
            np.ones((1, 2)),
            np.ones((1, 2)),
            np.ones((2, 1, 2)),
            np.ones((2, 1, 2)),
            scale=1.0,
        )
