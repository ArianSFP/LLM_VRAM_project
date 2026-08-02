from __future__ import annotations

import json
from pathlib import Path
import sys


WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from trace_capability import (  # noqa: E402
    CANONICAL_CAPABILITIES,
    build_capability_matrix,
    inspect_corpus_metadata,
)


EXACT_FAIL_CLOSED_INPUT_CAPABILITIES = (
    "exact_rope_position_input",
    "exact_k_cache_write_indices",
    "exact_v_cache_write_indices",
    "exact_attention_kq_mask",
    "exact_attention_context_length",
)

EXPECTED_REQUIRED_CAPABILITIES = (
    "residual_stream_input",
    "pre_attention_or_gdn_norm_input",
    "attention_or_gdn_input",
    "every_recurrent_or_ssm_state",
    "attention_or_gdn_output",
    "residual_additions",
    "pre_moe_norm_input",
    "normalized_moe_input",
    "router_logits",
    "selected_expert_ids",
    "routing_weights",
    "gate_up_input",
    "gate_output",
    "up_output",
    "materialized_swiglu_down_input",
    "individual_down_outputs",
    "routed_aggregate",
    "moe_output",
    "layer_output",
    "final_rmsnorm_input_output",
    "final_logits",
    "exact_target_token",
    *EXACT_FAIL_CLOSED_INPUT_CAPABILITIES,
    "complete_offline_replay_state",
    "reverse_vjp_representation",
)


def _config() -> dict[str, object]:
    return json.loads((WORK_DIR / "config" / "trace_capture.json").read_text(encoding="utf-8"))


def _by_key(rows: list[dict[str, object]]) -> dict[tuple[int, str], dict[str, object]]:
    return {(int(row["layer"]), str(row["capability"])): row for row in rows}


def test_capability_matrix_marks_missing_arrays_and_never_promotes_k2() -> None:
    names = {
        "l_out-38",
        "attn_output-39",
        "attn_residual-39",
        "attn_post_norm-39",
        "ffn_moe_logits-39",
        "ffn_moe_topk-39",
        "ffn_moe_weights_norm-39",
        "ffn_moe_gate-39",
        "ffn_moe_up-39",
        "ffn_moe_swiglu-39",
        "ffn_moe_down-39",
        "ffn_moe_out-39",
        "ffn_out-39",
        "l_out-39",
        "norm",
        "h_nextn",
        "result_norm",
        "result_output",
    }
    rows = build_capability_matrix(
        names,
        final_logits_available=True,
        exact_target_metadata_available=True,
    )
    keyed = _by_key(rows)
    assert len(rows) == 2 * len(CANONICAL_CAPABILITIES)
    assert keyed[(38, "layer_output")]["status"] == "present"
    assert keyed[(38, "router_logits")]["status"] == "absent"
    assert keyed[(38, "residual_additions")]["status"] == "partial"
    assert keyed[(39, "router_logits")]["status"] == "present"
    assert keyed[(39, "attention_or_gdn_input")]["status"] == "absent"
    assert keyed[(39, "every_recurrent_or_ssm_state")]["status"] == "absent"
    assert keyed[(39, "complete_offline_replay_state")]["status"] == "absent"
    assert keyed[(38, "reverse_vjp_representation")]["status"] == "absent"
    assert keyed[(39, "reverse_vjp_representation")]["status"] == "absent"
    assert all(row["usable_as_genuine_k2_evidence"] == "false" for row in rows)
    assert all(row["scientific_payload_opened"] == "false" for row in rows)


def test_real_corpus_metadata_counts_hashes_and_closed_test_policy() -> None:
    summary = inspect_corpus_metadata(repo_root=REPO_ROOT, config=_config())
    assert summary["status"] == "pass"
    assert summary["trace_verdict"] == "PARTIAL"
    assert summary["capture_set_sha256"] == "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"
    assert summary["capture_map_sha256"] == "2eb969a5e5079bc89dc6bb23c15d81e01b47fcf68d788e686ef23161dd1d5b06"
    assert summary["sequences"] == 16
    assert summary["positions"] == 128
    assert summary["split_sequence_counts"] == {"test": 4, "train": 8, "validation": 4}
    assert summary["split_position_counts"] == {"test": 32, "train": 64, "validation": 32}
    assert summary["declared_tensor_records"] == 3584
    assert summary["declared_full_logits_records"] == 128
    assert summary["verified_non_test_tensor_records"] == 2688
    assert summary["ordinal_adapter_validated_shards"] == 12
    assert summary["ordinal_adapter_validated_records"] == 2688
    assert summary["verified_non_test_dropped_records"] == 0
    assert summary["test_tensor_records_not_opened"] == 896
    assert summary["test_metadata_files_opened"] == []
    assert summary["scientific_payload_files_opened"] == []
    assert summary["test_payload_opened"] is False
    assert summary["heldout_opened"] is False
    assert summary["global_dropped_record_count"] is None
    assert summary["vjp_arrays_available"] is False
    assert summary["genuine_layer38_to39_trace_available"] is False
    assert summary["inherited_corpus_usable_as_genuine_k2_evidence"] is False
    assert all(
        part["metadata_opened"] is False and part["scientific_payload_opened"] is False
        for part in summary["part_audit"]
        if part["split"] == "test"
    )


def test_config_requires_exact_fail_closed_inventory() -> None:
    config = _config()
    assert tuple(config["required_capabilities"]) == EXPECTED_REQUIRED_CAPABILITIES
    assert tuple(
        capability
        for capability in EXPECTED_REQUIRED_CAPABILITIES
        if capability not in EXACT_FAIL_CLOSED_INPUT_CAPABILITIES
    ) == CANONICAL_CAPABILITIES
    assert config["inherited_corpus_promotion_allowed"] is False
    assert config["open_source_test_payloads"] is False
    assert config["open_tensor_or_logit_payloads_during_capability_audit"] is False
