from __future__ import annotations

import json
import shutil
import struct
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src import genuine_oracle_factory as factory
from src.common import canonical_json_sha256, sha256_file


WORK_DIR = Path(__file__).resolve().parents[1]
ALIGNMENT = 32
INPUT_WIDTH = 32
OUTPUT_WIDTH = 4
EXPERT_COUNT = 2
SELECTED_EXPERTS = 2
IMPLEMENTATION_COMMIT = "1" * 40
SOURCE_COMMIT = "2" * 40
TRACE_SHA = "3" * 64
GRAPH_SHA = "4" * 64
LLAMA_COMMIT = "5" * 40
CODEC_DIGEST = "6" * 64
CANDIDATE = 11
COMPETITOR = 1528
SEQUENCE = "controlled-sequence-01"


def _string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _metadata_string(key: str, value: str) -> bytes:
    # GGUF value type 8 is STRING.
    return _string(key) + struct.pack("<I", 8) + _string(value)


def _metadata_u32(key: str, value: int) -> bytes:
    # GGUF value type 4 is UINT32.
    return _string(key) + struct.pack("<II", 4, value)


def _align(value: int) -> int:
    return value + (-value % ALIGNMENT)


def _expert_payload(layer: int, expert: int) -> bytes:
    result = bytearray()
    for row in range(OUTPUT_WIDTH):
        # INPUT_WIDTH is one Q8_0 block per row.
        scale_bits = (0x3400, 0x3800, 0x3C00, 0x4000)[
            (layer + expert + row) % 4
        ]
        codes = np.asarray(
            [((layer * 7 + expert * 11 + row * 3 + index) % 63) - 31 for index in range(32)],
            dtype=np.int8,
        )
        result += struct.pack("<H", scale_bits)
        result += codes.tobytes()
    return bytes(result)


def _write_tiny_gguf(path: Path) -> None:
    metadata = [
        _metadata_string("general.architecture", "fixturemoe"),
        _metadata_u32("general.alignment", ALIGNMENT),
    ]
    definitions: list[tuple[str, tuple[int, int, int], int, bytes]] = []
    next_offset = 0
    for layer in factory.LAYERS:
        payload = b"".join(
            _expert_payload(layer, expert) for expert in range(EXPERT_COUNT)
        )
        definitions.append(
            (
                f"blk.{layer}.ffn_down_exps.weight",
                (INPUT_WIDTH, OUTPUT_WIDTH, EXPERT_COUNT),
                next_offset,
                payload,
            )
        )
        next_offset = _align(next_offset + len(payload))

    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, len(definitions), len(metadata))
    for item in metadata:
        header += item
    for name, dimensions, relative_offset, _payload in definitions:
        header += _string(name)
        header += struct.pack("<I", len(dimensions))
        header += struct.pack("<" + "Q" * len(dimensions), *dimensions)
        # GGML type 8 is Q8_0.
        header += struct.pack("<IQ", 8, relative_offset)
    header += b"\x00" * (-len(header) % ALIGNMENT)

    data = bytearray(next_offset)
    for _name, _dimensions, relative_offset, payload in definitions:
        data[relative_offset : relative_offset + len(payload)] = payload
    path.write_bytes(bytes(header) + bytes(data))


def _record_arrays() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(2026080217)
    arrays: dict[str, np.ndarray] = {
        "competitor_ids": np.asarray([COMPETITOR, 77], dtype=np.int32),
        "base_margins": np.asarray([2.0, 3.0], dtype=np.float64),
    }
    for layer, weights in (
        (38, np.asarray([0.25, 0.75], dtype=np.float64)),
        (39, np.asarray([0.60, 0.40], dtype=np.float64)),
    ):
        q_aggregate = rng.normal(size=(2, OUTPUT_WIDTH)).astype(np.float64)
        arrays[f"layer{layer}_expert_ids"] = np.asarray([0, 1], dtype=np.int32)
        arrays[f"layer{layer}_routing_weights"] = weights
        arrays[f"layer{layer}_x_down"] = rng.normal(
            size=(SELECTED_EXPERTS, INPUT_WIDTH)
        ).astype(np.float32)
        arrays[f"layer{layer}_q_moe_aggregate"] = q_aggregate
        arrays[f"layer{layer}_q_selected_down_output"] = np.multiply(
            q_aggregate[:, None, :], weights[None, :, None], dtype=np.float64
        )
    return arrays


def _identity(model_sha: str) -> dict[str, object]:
    return {
        "source_commit": SOURCE_COMMIT,
        "implementation_commit": IMPLEMENTATION_COMMIT,
        "model_sha256": model_sha,
        "trace_manifest_sha256": TRACE_SHA,
        "graph_sha256": GRAPH_SHA,
        "llama_cpp_commit": LLAMA_COMMIT,
        "sequence_id": SEQUENCE,
        "token_position": 0,
        "candidate": CANDIDATE,
        "competitor": COMPETITOR,
        "base_model_codec_digest": CODEC_DIGEST,
    }


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class FixtureBundle:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.model = root / "tiny.gguf"
        _write_tiny_gguf(self.model)
        self.model_sha = sha256_file(self.model)
        self.identity = _identity(self.model_sha)
        self.arrays = _record_arrays()
        self.record = root / "record.npz"
        np.savez(self.record, **self.arrays)
        self.array_hashes = {
            name: factory.array_sha256(array) for name, array in self.arrays.items()
        }
        common_identity = dict(self.identity)
        self.a0_document = {
            "schema": factory.GATE_A0_SCHEMA,
            "gate_a0_pass": True,
            "exact_check_failures": [],
            "negative_control_failures": [],
            "route_audit_failures": [],
            "held_out_status": "closed",
            **common_identity,
            "record_exact_input_array_sha256": {
                name: self.array_hashes[name]
                for name in factory.EXACT_INPUT_ARRAY_NAMES
            },
        }
        self.a1_document = {
            "schema": factory.GATE_A1_SCHEMA,
            "gate_a1_pass": True,
            "failed_boundary_count": 0,
            "negative_controls_all_rejected": True,
            "heldout_opened": False,
            "source_commit": SOURCE_COMMIT,
        }
        self.cache_document = {
            "schema": factory.CACHE_ALIGNMENT_SCHEMAS[0],
            "status": "pass",
            "cache_forward_alignment_pass": True,
            "f0_nominal_surrogate_aligned_for_vjp": True,
            "literal_fp16_cast_derivative_claimed": False,
            "straight_through_estimator_used": False,
            "heldout_opened": False,
            **common_identity,
        }
        self.vjp_document = {
            "schema": factory.VJP_AUTHORIZATION_SCHEMA,
            "status": "pass",
            "gate_a2_pass": True,
            "thresholds_enabled": True,
            "scientific_prerequisites": True,
            "scientific_use_authorized": True,
            "inventory_missing": [],
            "inventory_unexpected": [],
            "nonfinite_count": 0,
            "boundary_count": 6,
            "random_direction_count_per_boundary": 16,
            "sampled_coordinate_count_per_boundary": 16,
            "literal_fp16_cast_derivative_claimed": False,
            "straight_through_estimator_used": False,
            "held_out_status": "closed",
            **common_identity,
            "record_oracle_array_sha256": {
                name: self.array_hashes[name] for name in factory.VJP_ARRAY_NAMES
            },
        }
        self.documents = {
            "gate_a0": self.a0_document,
            "gate_a1": self.a1_document,
            "cache_alignment": self.cache_document,
            "vjp_authorization": self.vjp_document,
        }
        self.paths: dict[str, Path] = {}
        for name, document in self.documents.items():
            path = root / f"{name}.json"
            _write_json(path, document)
            self.paths[name] = path
        projection_bindings = [
            factory.derive_gguf_projection_binding(self.model, layer, expert)
            for layer in factory.LAYERS
            for expert in range(EXPERT_COUNT)
        ]
        self.manifest_document = {
            "schema": factory.MANIFEST_SCHEMA,
            "evidence_grade": factory.EVIDENCE_GRADE,
            "heldout_opened": False,
            "complete_vocabulary_status": factory.COMPLETE_VOCABULARY_STATUS,
            "q_boundary_contract": factory.Q_BOUNDARY_CONTRACT,
            "q_selected_contract": factory.Q_SELECTED_CONTRACT,
            "x_down_contract": factory.X_DOWN_CONTRACT,
            "identity": dict(self.identity),
            "prerequisite_artifacts": {
                name: {"sha256": sha256_file(path)} for name, path in self.paths.items()
            },
            "record": {
                "payload_file": self.record.name,
                "payload_sha256": sha256_file(self.record),
                "array_sha256": dict(self.array_hashes),
            },
            "gguf_projection_bindings": projection_bindings,
        }
        self.manifest = root / "manifest.json"
        self.write_manifest()

    def write_manifest(self) -> None:
        _write_json(self.manifest, self.manifest_document)

    def rewrite_record(self) -> None:
        np.savez(self.record, **self.arrays)
        self.array_hashes = {
            name: factory.array_sha256(array) for name, array in self.arrays.items()
        }
        record = self.manifest_document["record"]
        assert isinstance(record, dict)
        record["payload_sha256"] = sha256_file(self.record)
        record["array_sha256"] = dict(self.array_hashes)
        self.write_manifest()

    def policy(self) -> factory._FactoryPolicy:
        return factory._FactoryPolicy(
            model_path=self.model,
            expected_model_sha256=self.model_sha,
            expected_model_bytes=self.model.stat().st_size,
            expected_source_commit=SOURCE_COMMIT,
            expected_trace_sha256=TRACE_SHA,
            expected_graph_sha256=GRAPH_SHA,
            expected_llama_cpp_commit=LLAMA_COMMIT,
            expected_sequence_id=SEQUENCE,
            expected_token_position=0,
            expected_candidate=CANDIDATE,
            expected_competitor=COMPETITOR,
            output_width=OUTPUT_WIDTH,
            down_width=INPUT_WIDTH,
            selected_experts=SELECTED_EXPERTS,
            experts_per_layer=EXPERT_COUNT,
            genuine=False,
            confine_artifacts_to_work_dir=False,
        )

    def authorize(self) -> factory.GenuineK2OracleToken:
        return factory._authorize_controlled_fixture(
            manifest_path=self.manifest,
            expected_manifest_sha256=sha256_file(self.manifest),
            prerequisite_paths=self.paths,
            policy=self.policy(),
        )


@pytest.fixture()
def bundle() -> FixtureBundle:
    test_tmp_root = WORK_DIR / "tmp" / "oracle_factory_tests"
    test_tmp_root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="case-", dir=test_tmp_root))
    try:
        yield FixtureBundle(directory)
    finally:
        shutil.rmtree(directory)


def test_happy_path_binds_dtypes_arrays_prerequisites_and_gguf(bundle: FixtureBundle) -> None:
    token = bundle.authorize()
    audit = factory.token_audit(token, allow_controlled_test=True)
    record = factory.open_authorized_record(token, allow_controlled_test=True)
    assert audit["authorization_status"] == "controlled_factory_token_not_scientific"
    assert audit["scientific_record_access_authorized"] is False
    assert audit["projection_binding_count"] == 4
    assert audit["q_selected_recomputed_bit_exact"] is True
    assert audit["route_weight_application_count"] == 1
    assert record.competitor_ids.dtype == np.int32
    assert record.base_margins.dtype == np.float64
    for layer in factory.LAYERS:
        assert record.expert_ids[layer].dtype == np.int32
        assert record.routing_weights[layer].dtype == np.float64
        assert record.x_down[layer].dtype == np.float32
        assert record.q_aggregate[layer].dtype == np.float64
        assert record.q_selected[layer].dtype == np.float64
        assert not record.x_down[layer].flags.writeable


def test_q_selected_must_equal_route_weight_times_q_aggregate_bit_exact(bundle: FixtureBundle) -> None:
    altered = np.array(bundle.arrays["layer38_q_selected_down_output"], copy=True)
    altered[0, 0, 0] = np.nextafter(altered[0, 0, 0], np.inf)
    bundle.arrays["layer38_q_selected_down_output"] = altered
    bundle.rewrite_record()
    # Keep VJP inventory coherent with the altered caller payload.  The
    # arithmetic identity itself must still reject it.
    bundle.vjp_document["record_oracle_array_sha256"][
        "layer38_q_selected_down_output"
    ] = bundle.array_hashes["layer38_q_selected_down_output"]
    _write_json(bundle.paths["vjp_authorization"], bundle.vjp_document)
    bundle.manifest_document["prerequisite_artifacts"]["vjp_authorization"][
        "sha256"
    ] = sha256_file(bundle.paths["vjp_authorization"])
    bundle.write_manifest()
    with pytest.raises(factory.OracleFactoryError, match="q_selected"):
        bundle.authorize()


def test_route_weight_applied_twice_is_rejected(bundle: FixtureBundle) -> None:
    q = bundle.arrays["layer39_q_moe_aggregate"]
    weights = bundle.arrays["layer39_routing_weights"]
    bundle.arrays["layer39_q_selected_down_output"] = (
        q[:, None, :] * weights[None, :, None] * weights[None, :, None]
    ).astype(np.float64)
    bundle.rewrite_record()
    bundle.vjp_document["record_oracle_array_sha256"][
        "layer39_q_selected_down_output"
    ] = bundle.array_hashes["layer39_q_selected_down_output"]
    _write_json(bundle.paths["vjp_authorization"], bundle.vjp_document)
    bundle.manifest_document["prerequisite_artifacts"]["vjp_authorization"][
        "sha256"
    ] = sha256_file(bundle.paths["vjp_authorization"])
    bundle.write_manifest()
    with pytest.raises(factory.OracleFactoryError, match="exactly once"):
        bundle.authorize()


def test_captured_x_down_substitution_is_rejected_by_gate_a0_hash(bundle: FixtureBundle) -> None:
    replacement = np.array(bundle.arrays["layer38_x_down"], copy=True)
    replacement[0, 0] += np.float32(1.0)
    bundle.arrays["layer38_x_down"] = replacement
    bundle.rewrite_record()
    # The attacker can coherently alter its own record and manifest, but cannot
    # alter the already authenticated Gate-A0 exact-input binding.
    with pytest.raises(factory.ArtifactAuthenticationError, match="captured materialized x_down"):
        bundle.authorize()


def test_token_is_noncaller_constructible_and_object_new_is_not_accepted(bundle: FixtureBundle) -> None:
    with pytest.raises(factory.TokenAuthenticationError, match="no caller-accessible constructor"):
        factory.GenuineK2OracleToken()
    forged = object.__new__(factory.GenuineK2OracleToken)
    with pytest.raises(factory.TokenAuthenticationError, match="live factory registry"):
        factory.open_authorized_record(forged, allow_controlled_test=True)


def test_gguf_projection_offset_and_source_binding_are_rederived(bundle: FixtureBundle) -> None:
    bindings = bundle.manifest_document["gguf_projection_bindings"]
    assert isinstance(bindings, list)
    bindings[0] = dict(bindings[0])
    bindings[0]["expert_absolute_offset"] += 34
    bindings[0]["binding_sha256"] = canonical_json_sha256(
        {key: value for key, value in bindings[0].items() if key != "binding_sha256"}
    )
    bundle.write_manifest()
    with pytest.raises(factory.ProjectionBindingError, match="offset"):
        bundle.authorize()


def test_missing_identity_fails_before_record_is_opened(bundle: FixtureBundle) -> None:
    del bundle.manifest_document["identity"]["trace_manifest_sha256"]
    # Make the record path unusable.  The reported failure must still be the
    # missing identity because identity preflight precedes record access.
    bundle.manifest_document["record"]["payload_file"] = "absent.npz"
    bundle.write_manifest()
    with pytest.raises(factory.OracleFactoryError, match="identity is incomplete"):
        bundle.authorize()


def test_caller_supplied_base_or_residual_decomposition_is_rejected(bundle: FixtureBundle) -> None:
    bundle.manifest_document["residuals"] = [{"layer": 38, "expert": 0}]
    bundle.write_manifest()
    with pytest.raises(factory.OracleFactoryError, match="decomposition is forbidden"):
        bundle.authorize()


def test_target_label_field_is_rejected_before_oracle_access(bundle: FixtureBundle) -> None:
    bundle.manifest_document["target_label"] = CANDIDATE
    bundle.write_manifest()
    with pytest.raises(factory.OracleFactoryError, match="target-labelled"):
        bundle.authorize()


def test_controlled_token_cannot_be_promoted_to_genuine_access(bundle: FixtureBundle) -> None:
    token = bundle.authorize()
    with pytest.raises(factory.TokenAuthenticationError, match="controlled token"):
        factory.open_authorized_record(token)


def test_caller_policy_cannot_flip_controlled_authorization_to_genuine(bundle: FixtureBundle) -> None:
    forged_policy = replace(bundle.policy(), genuine=True)
    with pytest.raises(factory.TokenAuthenticationError, match="hard-pinned factory policy"):
        factory._authorize(
            manifest_path=bundle.manifest,
            expected_manifest_sha256=sha256_file(bundle.manifest),
            prerequisite_paths=bundle.paths,
            policy=forged_policy,
        )


def test_genuine_path_rejects_caller_wrapper_substitution(bundle: FixtureBundle) -> None:
    canonical = bundle.paths["gate_a0"]
    substitute = bundle.root / "coherent_gate_a0_wrapper.json"
    _write_json(substitute, bundle.a0_document)
    with pytest.raises(factory.ArtifactAuthenticationError, match="fixed canonical path"):
        factory._require_exact_genuine_path(substitute, canonical, "gate_a0")


def test_genuine_path_rejects_independent_cache_substitution(bundle: FixtureBundle) -> None:
    canonical = bundle.paths["cache_alignment"]
    substitute = bundle.root / "caller_cache_authorization.json"
    _write_json(substitute, bundle.cache_document)
    with pytest.raises(factory.ArtifactAuthenticationError, match="fixed canonical path"):
        factory._require_exact_genuine_path(
            substitute, canonical, "cache_authorization"
        )


def test_coherent_alternative_record_fails_authoritative_reconstruction(
    bundle: FixtureBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    authoritative = {
        name: np.ascontiguousarray(value) for name, value in bundle.arrays.items()
    }
    alternative = {
        name: np.array(value, copy=True, order="C") for name, value in authoritative.items()
    }
    # The attacker coherently updates both payload and its own declared hash.
    alternative["base_margins"][0] = np.nextafter(
        alternative["base_margins"][0], np.inf
    )
    record = factory._AuthenticatedRecord(
        arrays=alternative,
        payload_sha256="a" * 64,
        array_sha256={
            name: factory.array_sha256(value) for name, value in alternative.items()
        },
    )
    monkeypatch.setattr(
        factory,
        "_reconstruct_genuine_record_arrays",
        lambda **_kwargs: authoritative,
    )
    with pytest.raises(
        factory.ArtifactAuthenticationError,
        match="differs from authoritative trace/F0/model reconstruction",
    ):
        factory._verify_genuine_record_reconstruction(
            record, implementation_commit=IMPLEMENTATION_COMMIT
        )
