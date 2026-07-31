"""Fail-closed operational gates for the signed-dual experiment.

This module deliberately does not import trace readers or scientific kernels.
It validates already-produced manifests, controls the one-way validation/test
gate, and writes only administrative run records below the supplied WORK_DIR.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Mapping, Sequence


MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
FROZEN_SCHEMA = "rankbounds-signed-dual-frozen-operating-point-v1"
GATE_SCHEMA = "rankbounds-signed-dual-validation-gate-v1"
REQUIRED_OPERATING_POINT_FIELDS = (
    "code_tree_hash",
    "source_trace_hashes",
    "model_hash",
    "selected_candidate_source",
    "selected_proof_cascade",
    "selected_dual_encoding",
    "selected_block_sizes",
    "selected_codebook",
    "selected_atlas",
    "selected_vocabulary_tree",
    "selected_database_layout",
    "selected_stopping_thresholds",
    "validation_table_hashes",
    "software_environment_hashes",
)


class OperationalRefusal(RuntimeError):
    """A deliberate fail-closed refusal, suitable for a CLI error."""


def _root(work_dir: str | Path) -> Path:
    root = Path(work_dir).resolve()
    if not root.is_dir():
        raise OperationalRefusal(f"WORK_DIR does not exist: {root}")
    return root


def _child(root: Path, *parts: str) -> Path:
    candidate = root.joinpath(*parts).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise OperationalRefusal(
            f"path escapes WORK_DIR: {candidate}"
        ) from exc
    return candidate


def _run_id(value: str) -> str:
    if not RUN_ID_RE.fullmatch(value):
        raise OperationalRefusal(f"unsafe run ID: {value!r}")
    if "test" in value.lower():
        raise OperationalRefusal(
            "administrative run IDs may not contain 'test'"
        )
    return value


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise OperationalRefusal(f"required JSON is absent: {path}") from exc
    except json.JSONDecodeError as exc:
        raise OperationalRefusal(f"invalid JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise OperationalRefusal(f"JSON root must be an object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".operational.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    _atomic_bytes(
        path,
        (
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
            + "\n"
        ).encode("utf-8"),
    )


def _require_zero(value: Any, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OperationalRefusal(f"{label} must be numeric")
    if value != 0:
        raise OperationalRefusal(f"{label} is nonzero: {value}")


def _csv_has_closed_split(path: Path) -> bool:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split = (row.get("split") or "").strip().lower()
            sequence = (row.get("sequence") or "").strip().lower()
            if split == "test" or "_test_" in sequence:
                return True
    return False


def validate_dual_pilot(
    work_dir: str | Path, input_run_id: str
) -> dict[str, Any]:
    """Validate an existing dual-pilot run without reading any trace file."""

    root = _root(work_dir)
    run_id = _run_id(input_run_id)
    run_dir = _child(root, "runs", run_id)
    summary_path = _child(run_dir, "summary.json")
    summary = _read_json(summary_path)
    if summary.get("status") != "pass":
        raise OperationalRefusal(
            f"dual pilot {run_id!r} has non-pass status"
        )
    if summary.get("model_sha256") != MODEL_SHA256:
        raise OperationalRefusal("dual-pilot model SHA does not match")
    if summary.get("new_method_test_opened") is not False:
        raise OperationalRefusal("dual pilot did not keep test closed")
    soundness = summary.get("soundness")
    if not isinstance(soundness, dict):
        raise OperationalRefusal("dual-pilot soundness object is absent")
    for key in (
        "false_certificates",
        "hidden_containment_failures",
        "high_precision_audit_failures",
        "pair_containment_failures",
    ):
        _require_zero(soundness.get(key), f"soundness.{key}")

    required_tables = (
        "progressive_dual_precision.csv",
        "dual_precision_first_clear.csv",
    )
    declared = summary.get("outputs")
    if not isinstance(declared, dict):
        raise OperationalRefusal("dual-pilot output hash manifest is absent")
    tables: dict[str, dict[str, Any]] = {}
    for filename in required_tables:
        relative = f"tables/{filename}"
        table_path = _child(run_dir, "tables", filename)
        if not table_path.is_file():
            raise OperationalRefusal(f"required table is absent: {table_path}")
        expected = declared.get(relative)
        actual = _sha256(table_path)
        if expected != actual:
            raise OperationalRefusal(
                f"hash mismatch for {relative}: {actual} != {expected}"
            )
        if _csv_has_closed_split(table_path):
            raise OperationalRefusal(
                f"closed test split appears in {relative}"
            )
        tables[filename] = {
            "path": relative,
            "sha256": actual,
            "bytes": table_path.stat().st_size,
        }

    tokens = summary.get("tokens")
    if not isinstance(tokens, dict) or int(tokens.get("validation", 0)) <= 0:
        raise OperationalRefusal(
            "dual pilot contains no genuine validation token"
        )
    full_vocab = summary.get("full_vocabulary_status")
    return {
        "input_run_id": run_id,
        "input_summary_sha256": _sha256(summary_path),
        "model_sha256": MODEL_SHA256,
        "tokens": tokens,
        "tables": tables,
        "soundness": soundness,
        "evidence_grade": summary.get("evidence_grade"),
        "full_vocabulary_status": full_vocab,
        "grade_b2_certificate_claim": bool(
            summary.get("grade_b2_certificate_claim", False)
        ),
        "claim_scope": summary.get("claim_scope"),
        "new_method_test_opened": False,
    }


def extract_progressive_dual(
    work_dir: str | Path,
    input_run_id: str,
    output_run_id: str = "progressive_dual",
) -> dict[str, Any]:
    """Create a hash-linked administrative extraction of real pilot tables."""

    root = _root(work_dir)
    validation = validate_dual_pilot(root, input_run_id)
    output_id = _run_id(output_run_id)
    output_dir = _child(root, "runs", output_id)
    table_dir = _child(output_dir, "tables")
    for name in ("plots", "checkpoints", "logs", "failures"):
        directory = _child(output_dir, name)
        directory.mkdir(parents=True, exist_ok=True)
        readme = directory / "README.md"
        if not readme.exists():
            _atomic_bytes(
                readme,
                (
                    f"# {name}\n\n"
                    "No records were generated for this administrative "
                    "extraction.\n"
                ).encode("utf-8"),
            )
    table_dir.mkdir(parents=True, exist_ok=True)

    source_dir = _child(root, "runs", validation["input_run_id"], "tables")
    copied: dict[str, str] = {}
    for filename, record in validation["tables"].items():
        destination = _child(table_dir, filename)
        shutil.copyfile(_child(source_dir, filename), destination)
        copied[f"tables/{filename}"] = _sha256(destination)
        if copied[f"tables/{filename}"] != record["sha256"]:
            raise OperationalRefusal(
                f"copy verification failed for {filename}"
            )

    summary = {
        "schema": "rankbounds-progressive-dual-extraction-v1",
        "status": "pass",
        "run_id": output_id,
        "source_run_id": validation["input_run_id"],
        "source_summary_sha256": validation["input_summary_sha256"],
        "model_sha256": MODEL_SHA256,
        "tokens": validation["tokens"],
        "soundness": validation["soundness"],
        "evidence_grade": validation["evidence_grade"],
        "full_vocabulary_status": validation["full_vocabulary_status"],
        "grade_b2_certificate_claim": validation[
            "grade_b2_certificate_claim"
        ],
        "claim_scope": validation["claim_scope"],
        "new_method_test_opened": False,
        "outputs": copied,
        "interpretation": (
            "Validated extraction of existing dual-pilot measurements; "
            "no new scientific rows were generated."
        ),
    }
    resolved = {
        "schema": "rankbounds-progressive-dual-extraction-config-v1",
        "input_run_id": validation["input_run_id"],
        "output_run_id": output_id,
        "test_access": "forbidden",
    }
    provenance = {
        "schema": "rankbounds-progressive-dual-extraction-provenance-v1",
        "model_sha256": MODEL_SHA256,
        "source_summary_sha256": validation["input_summary_sha256"],
        "copied_table_sha256": copied,
    }
    _atomic_json(_child(output_dir, "resolved_config.json"), resolved)
    _atomic_json(_child(output_dir, "provenance.json"), provenance)
    _atomic_json(_child(output_dir, "summary.json"), summary)
    _atomic_bytes(
        _child(output_dir, "STATUS.md"),
        (
            "# Status\n\n"
            "Status: **PASS — ADMINISTRATIVE EXTRACTION**\n\n"
            f"Source run: `{validation['input_run_id']}`. "
            "New-method test remained closed.\n"
        ).encode("utf-8"),
    )
    _atomic_bytes(
        _child(output_dir, "REPORT.md"),
        (
            "# Progressive signed-dual extraction\n\n"
            "This run verifies and copies the source pilot's progressive "
            "precision tables byte-for-byte. It does not add samples, "
            "competitors, vocabulary coverage, or a certificate claim.\n\n"
            f"- Source run: `{validation['input_run_id']}`\n"
            f"- Full-vocabulary status: "
            f"`{validation['full_vocabulary_status']}`\n"
            f"- Grade-B2 claim: "
            f"`{validation['grade_b2_certificate_claim']}`\n"
            "- Test opened: `false`\n"
        ).encode("utf-8"),
    )
    return summary


def validation_gate_failures(gate: Mapping[str, Any]) -> list[str]:
    failures: list[str] = []
    if gate.get("schema") != GATE_SCHEMA:
        failures.append(f"schema must equal {GATE_SCHEMA}")
    if gate.get("status") != "pass":
        failures.append("status must equal pass")
    if gate.get("test_opened") is not False:
        failures.append("test_opened must be false")
    if gate.get("material_savings_before_exact_dual_fallback") is not True:
        failures.append(
            "material_savings_before_exact_dual_fallback must be true"
        )

    exact_zero = (
        "containment_failures",
        "false_certificates",
    )
    for key in exact_zero:
        value = gate.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            failures.append(f"{key} must be numeric")
        elif value != 0:
            failures.append(f"{key} must equal 0")

    minimums = {
        "top_two_continuous_clearance_rate": 0.95,
        "full_vocabulary_continuous_certification_rate": 0.80,
    }
    maximums = {
        "median_logical_proof_bytes_per_token": 256 * 1024,
        "p95_logical_proof_bytes_per_token": 2 * 1024 * 1024,
        "exact_dual_fallback_rate": 0.20,
        "expert_weight_fallback_rate": 0.10,
    }
    for key, threshold in minimums.items():
        value = gate.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            failures.append(f"{key} must be numeric")
        elif value < threshold:
            failures.append(f"{key} is below {threshold}")
    for key, threshold in maximums.items():
        value = gate.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            failures.append(f"{key} must be numeric")
        elif value > threshold:
            failures.append(f"{key} is above {threshold}")

    operating_point = gate.get("operating_point")
    if not isinstance(operating_point, dict):
        failures.append("operating_point must be an object")
    else:
        for key in REQUIRED_OPERATING_POINT_FIELDS:
            value = operating_point.get(key)
            if value is None or value == "" or value == [] or value == {}:
                failures.append(f"operating_point.{key} is required")
        if operating_point.get("model_hash") != MODEL_SHA256:
            failures.append("operating_point.model_hash does not match")
    return failures


def freeze_operating_point(
    work_dir: str | Path,
    gate_relative_path: str = "runs/combined_cascade/validation_gate.json",
) -> dict[str, Any]:
    root = _root(work_dir)
    gate_path = _child(root, *Path(gate_relative_path).parts)
    gate = _read_json(gate_path)
    failures = validation_gate_failures(gate)
    if failures:
        raise OperationalRefusal(
            "FREEZE REFUSED: validation gate failed: "
            + "; ".join(failures)
        )
    operating_point = dict(gate["operating_point"])
    frozen = {
        "schema": FROZEN_SCHEMA,
        "schema_version": 1,
        "frozen": True,
        "test_authorized": True,
        "test_opened": False,
        "single_open_contract": True,
        "model_sha256": MODEL_SHA256,
        "validation_gate_path": gate_relative_path.replace("\\", "/"),
        "validation_gate_sha256": _sha256(gate_path),
        "validation_gate_metrics": {
            key: gate[key]
            for key in (
                "containment_failures",
                "false_certificates",
                "top_two_continuous_clearance_rate",
                "full_vocabulary_continuous_certification_rate",
                "median_logical_proof_bytes_per_token",
                "p95_logical_proof_bytes_per_token",
                "exact_dual_fallback_rate",
                "expert_weight_fallback_rate",
                "material_savings_before_exact_dual_fallback",
            )
        },
        "operating_point": operating_point,
    }
    _atomic_json(
        _child(root, "config", "frozen_operating_point.json"), frozen
    )
    return frozen


def validate_frozen_operating_point(
    work_dir: str | Path,
) -> dict[str, Any]:
    root = _root(work_dir)
    frozen_path = _child(root, "config", "frozen_operating_point.json")
    frozen = _read_json(frozen_path)
    if frozen.get("schema") != FROZEN_SCHEMA:
        raise OperationalRefusal("FROZEN TEST REFUSED: invalid freeze schema")
    for key in ("frozen", "test_authorized", "single_open_contract"):
        if frozen.get(key) is not True:
            raise OperationalRefusal(
                f"FROZEN TEST REFUSED: {key} is not true"
            )
    if frozen.get("test_opened") is not False:
        raise OperationalRefusal(
            "FROZEN TEST REFUSED: test was already opened"
        )
    if frozen.get("model_sha256") != MODEL_SHA256:
        raise OperationalRefusal(
            "FROZEN TEST REFUSED: model SHA mismatch"
        )
    relative = frozen.get("validation_gate_path")
    expected_hash = frozen.get("validation_gate_sha256")
    if not isinstance(relative, str) or not isinstance(expected_hash, str):
        raise OperationalRefusal(
            "FROZEN TEST REFUSED: validation gate link is absent"
        )
    gate_path = _child(root, *Path(relative).parts)
    if _sha256(gate_path) != expected_hash:
        raise OperationalRefusal(
            "FROZEN TEST REFUSED: validation gate hash changed"
        )
    gate = _read_json(gate_path)
    failures = validation_gate_failures(gate)
    if failures:
        raise OperationalRefusal(
            "FROZEN TEST REFUSED: validation gate no longer passes: "
            + "; ".join(failures)
        )
    return frozen


def check_combined_prerequisites(
    work_dir: str | Path,
) -> dict[str, Any]:
    root = _root(work_dir)
    requirements = {
        "progressive_dual": ("pass",),
        "activation_codebooks": ("pass",),
        "scalar_lookup": ("pass",),
        "proof_atlas": ("pass",),
        "vocabulary_tree": ("pass",),
    }
    summaries: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for run_id, allowed in requirements.items():
        path = _child(root, "runs", run_id, "summary.json")
        try:
            summary = _read_json(path)
        except OperationalRefusal as exc:
            failures.append(str(exc))
            continue
        if summary.get("status") not in allowed:
            failures.append(f"{run_id} is not in status {allowed}")
        if summary.get("new_method_test_opened", False) is not False:
            failures.append(f"{run_id} opened test")
        containment = summary.get("containment_failures", 0)
        false_certificates = summary.get("false_certificates", 0)
        if containment != 0:
            failures.append(f"{run_id} has containment failures")
        if false_certificates != 0:
            failures.append(f"{run_id} has false certificates")
        summaries[run_id] = summary
    if failures:
        raise OperationalRefusal(
            "COMBINED CASCADE REFUSED: " + "; ".join(failures)
        )
    return {
        "status": "prerequisites_pass",
        "runs": sorted(summaries),
        "new_method_test_opened": False,
    }


def check_dynamic_authorization(
    work_dir: str | Path,
) -> dict[str, Any]:
    frozen = validate_frozen_operating_point(work_dir)
    rate = frozen["validation_gate_metrics"][
        "full_vocabulary_continuous_certification_rate"
    ]
    if rate < 0.80:
        raise OperationalRefusal(
            "DYNAMIC-Q8 REFUSED: continuous full-vocabulary result is weak"
        )
    return {
        "status": "authorization_gate_pass",
        "scope": "authorization_only_no_dynamic_q8_execution",
        "test_opened": False,
    }


def mark_mtp_unavailable(
    work_dir: str | Path,
    run_id: str = "mtp_prefetch_simulation",
) -> dict[str, Any]:
    root = _root(work_dir)
    safe_id = _run_id(run_id)
    run_dir = _child(root, "runs", safe_id)
    tables = _child(run_dir, "tables")
    for name in ("plots", "checkpoints", "logs", "failures"):
        directory = _child(run_dir, name)
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / "README.md").exists():
            _atomic_bytes(
                directory / "README.md",
                f"# {name}\n\nNo records.\n".encode("utf-8"),
            )
    tables.mkdir(parents=True, exist_ok=True)
    header = (
        "run_id,status,evidence_grade,test_opened,measurement_scope,"
        "page_prediction_hit_rate,useful_bytes,wasted_bytes,"
        "certificate_latency_without_prefetch_ms,"
        "certificate_latency_with_prefetch_ms\n"
    )
    _atomic_bytes(
        _child(tables, "mtp_proof_prefetch.csv"), header.encode("utf-8")
    )
    summary = {
        "schema": "rankbounds-mtp-proof-prefetch-status-v1",
        "status": "unavailable",
        "reason": (
            "No genuine MTP depth-one proof-page trace was established "
            "inside this experiment; no simulation measurement was made."
        ),
        "measurement_rows": 0,
        "evidence_grade": "unavailable",
        "new_method_test_opened": False,
        "certificate_claim": False,
    }
    _atomic_json(_child(run_dir, "summary.json"), summary)
    _atomic_json(
        _child(run_dir, "resolved_config.json"),
        {
            "schema": "rankbounds-mtp-prefetch-config-v1",
            "mode": "preliminary_if_genuine_mtp_trace_becomes_available",
            "current_action": "mark_unavailable_without_trace_access",
        },
    )
    _atomic_json(
        _child(run_dir, "provenance.json"),
        {
            "schema": "rankbounds-mtp-prefetch-provenance-v1",
            "trace_files_read": [],
            "test_opened": False,
        },
    )
    _atomic_bytes(
        _child(run_dir, "STATUS.md"),
        b"# Status\n\nStatus: **UNAVAILABLE**\n\nNo MTP trace was read.\n",
    )
    _atomic_bytes(
        _child(run_dir, "REPORT.md"),
        (
            "# MTP proof-page prefetch\n\n"
            "No genuine MTP depth-one proof-page trace was established. "
            "The required table therefore contains a header and zero "
            "measurement rows. No result is inferred or fabricated.\n"
        ).encode("utf-8"),
    )
    return summary


def check_resume_prerequisites(
    work_dir: str | Path,
) -> dict[str, Any]:
    root = _root(work_dir)
    failures: list[str] = []
    required = {
        "baseline_reproduction": ("pass",),
        "folded_head": ("pass",),
    }
    for run_id, allowed in required.items():
        try:
            summary = _read_json(
                _child(root, "runs", run_id, "summary.json")
            )
        except OperationalRefusal as exc:
            failures.append(str(exc))
            continue
        if summary.get("status") not in allowed:
            failures.append(f"{run_id} is not pass")
        if summary.get(
            "new_method_test_opened", summary.get("test_opened", False)
        ) is not False:
            failures.append(f"{run_id} opened test")
    try:
        model = _read_json(
            _child(root, "provenance", "model_verification.json")
        )
        if (
            model.get("status") != "verified"
            or model.get("sha256_match") is not True
            or model.get("sha256_observed") != MODEL_SHA256
        ):
            failures.append("model verification is not valid")
    except OperationalRefusal as exc:
        failures.append(str(exc))
    frozen = _read_json(
        _child(root, "config", "frozen_operating_point.json")
    )
    if frozen.get("test_opened") is not False:
        failures.append("test has already been opened")
    if failures:
        raise OperationalRefusal(
            "RESUME REFUSED: " + "; ".join(failures)
        )
    return {
        "status": "resume_prerequisites_pass",
        "next_run": "dual_pilot_k8",
        "maximum_k": 8,
        "k_values": [2, 8],
        "test_opened": False,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    progressive = subparsers.add_parser("progressive-extract")
    progressive.add_argument("--work-dir", required=True)
    progressive.add_argument("--input-run-id", default="dual_pilot_k8")
    progressive.add_argument("--output-run-id", default="progressive_dual")

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--work-dir", required=True)
    freeze.add_argument(
        "--gate",
        default="runs/combined_cascade/validation_gate.json",
    )

    frozen = subparsers.add_parser("check-frozen")
    frozen.add_argument("--work-dir", required=True)

    combined = subparsers.add_parser("check-combined")
    combined.add_argument("--work-dir", required=True)

    dynamic = subparsers.add_parser("check-dynamic")
    dynamic.add_argument("--work-dir", required=True)

    mtp = subparsers.add_parser("mark-mtp-unavailable")
    mtp.add_argument("--work-dir", required=True)
    mtp.add_argument("--run-id", default="mtp_prefetch_simulation")

    resume = subparsers.add_parser("check-resume")
    resume.add_argument("--work-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "progressive-extract":
            result = extract_progressive_dual(
                args.work_dir, args.input_run_id, args.output_run_id
            )
        elif args.command == "freeze":
            result = freeze_operating_point(args.work_dir, args.gate)
        elif args.command == "check-frozen":
            result = validate_frozen_operating_point(args.work_dir)
        elif args.command == "check-combined":
            result = check_combined_prerequisites(args.work_dir)
        elif args.command == "check-dynamic":
            result = check_dynamic_authorization(args.work_dir)
        elif args.command == "mark-mtp-unavailable":
            result = mark_mtp_unavailable(args.work_dir, args.run_id)
        elif args.command == "check-resume":
            result = check_resume_prerequisites(args.work_dir)
        else:  # pragma: no cover
            raise AssertionError(args.command)
    except OperationalRefusal as exc:
        print(str(exc))
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
