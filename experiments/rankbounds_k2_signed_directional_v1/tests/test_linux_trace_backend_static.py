from __future__ import annotations

import json
from pathlib import Path


WORK_DIR = Path(__file__).resolve().parents[1]
BACKEND = WORK_DIR / "src" / "llama_ranktrace_k2"


def test_linux_floating_point_and_resource_contract_is_explicit() -> None:
    source = (BACKEND / "llama-ranktrace.cpp").read_text(encoding="utf-8")
    assert "defined(__linux__)" in source
    assert "_mm_getcsr" in source and "_mm_setcsr" in source
    assert "MXCSR_DAZ | MXCSR_ROUNDING_CONTROL | MXCSR_FTZ" in source
    assert "FE_TONEAREST" in source
    assert "__builtin_cpu_supports(\"avx2\")" in source
    assert "__builtin_cpu_supports(\"fma\")" in source
    assert "::sysinfo" in source
    assert "::getrusage" in source
    assert '"/proc/meminfo"' in source
    assert '"/proc/self/status"' in source
    assert '"/proc/self/io"' in source


def test_capture_is_ordinal_qualified_and_name_only_cli_is_absent() -> None:
    source = (BACKEND / "llama-ranktrace.cpp").read_text(encoding="utf-8")
    assert 'argument == "--capture-map"' in source
    assert 'argument == "--capture-name"' not in source
    assert 'argument == "--capture"' not in source
    assert "ordinal % state.graph_node_count" in source
    assert "capture_identity_mismatch" in source
    assert "sources_identity_sha256" in source
    assert "expected_name_multiplicity" in source
    assert "ordinal-qualified capture multiplicity failure" in source


def test_backend_build_is_pinned_cpu_only_and_isolated() -> None:
    cmake = (BACKEND / "CMakeLists.txt").read_text(encoding="utf-8")
    script = (WORK_DIR / "scripts" / "build_trace_backend.ps1").read_text(
        encoding="utf-8"
    )
    patch = (
        WORK_DIR / "patches" / "trace_backend" / "llama_ranktrace_k2.patch"
    ).read_text(encoding="utf-8")
    retained_patch = (
        WORK_DIR
        / "patches"
        / "trace_backend"
        / "retained_output_hook.patch"
    ).read_text(encoding="utf-8")
    assert "set(TARGET llama-ranktrace-k2)" in cmake
    assert "0e4a0362239713ea95a6864a17a8de4b0ad90d62" in script
    assert 'vendor="$work/vendor/llama.cpp"' in script
    assert 'retained_patch="$work/patches/trace_backend/retained_output_hook.patch"' in script
    assert "vendor_modified_files" in script
    assert "scheduler_or_allocator_source_modified" in script
    assert "GGML_CUDA=OFF" in script
    assert "GGML_NATIVE=OFF" in script
    assert "GGML_AVX=ON" in script
    assert "GGML_CPU_REPACK=OFF" in script
    assert "GGML_AVX_VNNI=OFF" in script
    assert "GGML_AVX512=OFF" in script
    assert "GGML_AVX512_VBMI=OFF" in script
    assert "GGML_AVX512_VNNI=OFF" in script
    assert "GGML_AVX512_BF16=OFF" in script
    assert "GGML_BLAS=OFF" in script
    assert "GGML_OPENMP=ON" in script
    assert "--self-test" in script
    assert patch.count("diff --git ") == 1
    assert "a/examples/CMakeLists.txt b/examples/CMakeLists.txt" in patch
    assert retained_patch.count("diff --git ") == 4
    for path in (
        "include/llama.h",
        "src/llama-cparams.h",
        "src/llama-context.h",
        "src/llama-context.cpp",
    ):
        assert f"a/{path} b/{path}" in retained_patch
    assert "cb_retained_output" in retained_patch
    assert "ggml_set_output(retained)" in retained_patch
    assert "retained = retained->view_src" in retained_patch
    assert "ggml_backend_sched_synchronize(sched.get())" in retained_patch
    assert "ggml_backend_sched_alloc_graph" not in retained_patch.split(
        "diff --git a/src/llama-context.cpp", 1
    )[0]
    assert "ggml-backend.cpp" not in retained_patch
    assert "ggml-alloc.c" not in retained_patch
    assert "rankbounds_token_certification_v1" not in script
    assert "rankbounds_nvme_sealing_v1" not in script


def test_trace_configuration_has_safe_tensor_limit_and_contract() -> None:
    config = json.loads(
        (WORK_DIR / "config" / "trace_capture.json").read_text(encoding="utf-8")
    )
    smoke = config["future_smoke_capture"]
    assert smoke["max_tensor_bytes"] >= 4 * 1024 * 1024
    assert smoke["threads"] == 1
    assert smoke["enforce_q8_avx2_contract"] is True
    assert smoke["backend_platform"] == "linux_x86_64"
    assert smoke["name_only_selection_allowed"] is False


def test_remote_scripts_require_tmux_and_long_run_approval() -> None:
    enumeration = (WORK_DIR / "scripts" / "enumerate_k2_graph.ps1").read_text(
        encoding="utf-8"
    )
    capture = (WORK_DIR / "scripts" / "capture_k2_smoke.ps1").read_text(
        encoding="utf-8"
    )
    for source in (enumeration, capture):
        assert "ExpectedHours -gt 2" in source
        assert "ApproveLongRun" in source
        assert "tmux new-session -d" in source
        assert "--threads 1 --enforce-q8-avx2-contract" in source
        assert "--max-tensor-bytes 8388608" in source
        assert "--teacher-file" in source
        assert "--teacher-token-id" not in source
    assert "--mode enumerate" in enumeration
    assert "scientific_capture_launched: false" in enumeration
    assert "validate-map" in capture
    assert "--capture-map" in capture
    assert "--mode disabled" in capture
    assert "--mode capture" in capture
    assert capture.count("--max-committed-tokens 1") == 2
    assert capture.count('--capture-map "$map_tsv"') == 2
    assert 'retained_reference/tensors.jsonl' in (
        BACKEND / "llama-ranktrace.cpp"
    ).read_text(encoding="utf-8")
    assert capture.count("--write-final-logits") == 2
    assert "retained_output_equivalence.py" in capture
    assert "retained_equivalence_exit_code" in capture
    assert "replay_inputs.jsonl" in capture
    assert "replay_inputs.bin" in capture
    assert "raw_replay_input_sidecars_complete_pending_fail_closed_assembly" in capture
    assert "scientific_use_authorized: false" in capture


def test_retained_equivalence_remote_integration_is_fail_closed() -> None:
    script = (
        WORK_DIR / "scripts" / "check_retained_output_equivalence.ps1"
    ).read_text(encoding="utf-8")
    assert "RemoteWorkDir must remain below /workspace/projects" in script
    assert "PYTHONDONTWRITEBYTECODE=1" in script
    assert 'test ! -e "$output"' in script
    assert "retained_output_equivalence.py" in script
    assert "scientific_use_authorized" in script
    assert "retained-output-equivalence-pass" in script


def test_retained_reference_is_independent_six_role_fail_closed_capture() -> None:
    source = (BACKEND / "llama-ranktrace.cpp").read_text(encoding="utf-8")
    for role in (
        "layer38_recurrent_state_before",
        "layer38_recurrent_state_after",
        "layer38_routed_aggregate",
        "layer39_routed_aggregate",
        "final_hidden_state",
        "final_logits",
    ):
        assert role in source
    assert "callback.retained_active =" in source
    assert "callback.retained_token_index = index" in source
    assert "state.retained_token_index * state.graph_node_count" in source
    assert "self_test_global_ordinals.size() != 12" in source
    assert "retained two-token ordinal collision" in source
    assert "retained-output six-role multiplicity failure" in source
    assert "retained_writer->finish" in source
    assert "retained_stats.records_written" in source
    assert "retained_reference/tensors.bin" in source
    assert "require_no_partial_files(opts.output_directory)" in source
    assert source.count("require_no_partial_files(opts.output_directory)") == 2
    assert "retained_graph_output_v1" in source
    assert "post_graph_full_scheduler_sync" in source
