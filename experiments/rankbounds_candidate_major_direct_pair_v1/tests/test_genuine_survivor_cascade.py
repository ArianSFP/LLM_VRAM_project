from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import genuine_survivor_cascade as cascade_module  # noqa: E402

from genuine_survivor_cascade import (  # noqa: E402
    CoarseAuthenticationError,
    CoarseTokenSurvivors,
    CompetitorProofRows,
    MODEL_SHA,
    SOURCE_COMMIT,
    SanitizedDeploymentToken,
    RouteProofRow,
    V,
    W,
    _record_pages,
    audit_token_output,
    authenticate_coarse_run,
    construct_competitor_rows,
    execute_token_cascade,
    outward_scale_interval,
    sanitize_deployment_token,
)
from interval_dual_cache import EXPECTED_SHA256 as G_SHA  # noqa: E402
from progressive_direct_d import (  # noqa: E402
    OracleInputError,
    build_nested_direct_d_row,
)
from sparse_direct_d import build_sparse_record  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _coarse_fixture(tmp_path: Path) -> tuple[Path, Path]:
    work = tmp_path / "work"
    run = work / "runs" / "coarse"
    tables = run / "tables"
    checkpoint = run / "checkpoints"
    checkpoint.mkdir(parents=True)
    selection = [
        (f"validation_{sequence}", position)
        for sequence in "abcd"
        for position in range(8)
    ]
    scan_rows = []
    for ordinal, (sequence, position) in enumerate(selection):
        scan_rows.append(
            {
                "source_commit": SOURCE_COMMIT,
                "model_sha": MODEL_SHA,
                "split": "validation",
                "sequence": sequence,
                "token_position": position,
                "trace_sha": f"{ordinal + 1:064x}",
                "candidate": 7,
                "evidence_grade": "GRADE_B2_deployable_continuous_full_vocabulary_certificate",
                "block_width": 1,
                "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
                "containment_status": "contained",
                "containment_failures": 0,
                "test_opened": False,
                "survivors": 2 if ordinal == 0 else 0,
                "logical_bytes": 1234,
                "pages_4k": 1,
                "survivor_checksum": f"{ordinal + 100:064x}",
            }
        )
    survivor_rows = [
        {
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "split": "validation",
            "sequence": "validation_a",
            "token_position": 0,
            "trace_sha": f"{1:064x}",
            "candidate": 7,
            "competitor": competitor,
            "evidence_grade": "GRADE_B2_deployable_continuous_full_vocabulary_certificate",
            "block_width": 1,
            "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
            "containment_status": "contained",
            "test_opened": False,
            "survivor": True,
        }
        for competitor in (11, 9)
    ]
    _write_csv(tables / "full_vocabulary_scan.csv", scan_rows)
    _write_csv(tables / "full_vocabulary_survivors.csv", survivor_rows)
    summary = {
        "schema": "rankbounds-candidate-major-genuine-stage-v1",
        "status": "complete",
        "stage": "validation",
        "positions": 32,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "folded_g_sha256": G_SHA,
        "test_opened": False,
        "containment_failures": 0,
        "false_certificates": 0,
        "continuation_gate_passed": True,
        "pilot_stop_rule_triggered": False,
        "best_block_width": 1,
        "table_hashes": {
            name: _sha(tables / name)
            for name in ("full_vocabulary_scan.csv", "full_vocabulary_survivors.csv")
        },
    }
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run / "resolved_config.json").write_text(
        json.dumps(
            {
                "schema": "rankbounds-candidate-major-genuine-run-config-v1",
                "stage": "validation",
                "selection": [list(value) for value in selection],
                "test_opened": False,
            }
        ),
        encoding="utf-8",
    )
    (run / "provenance.json").write_text(
        json.dumps(
            {
                "schema": "rankbounds-candidate-major-run-provenance-v1",
                "source_commit": SOURCE_COMMIT,
                "model_sha256": MODEL_SHA,
                "folded_g_sha256": G_SHA,
                "test_opened": False,
                "source_tensor_hashes": {"3": "3" * 64},
            }
        ),
        encoding="utf-8",
    )
    (checkpoint / "run_complete.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "summary_sha256": _sha(run / "summary.json"),
                "test_opened": False,
            }
        ),
        encoding="utf-8",
    )
    return work, tables / "full_vocabulary_survivors.csv"


def test_authenticate_coarse_run_binds_tables_and_sorts_survivors(tmp_path: Path) -> None:
    work, survivors = _coarse_fixture(tmp_path)
    authenticated = authenticate_coarse_run(work, "coarse")
    assert authenticated.best_block_width == 1
    assert authenticated.tokens[0].survivor_ids == (9, 11)
    survivors.write_text(survivors.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(CoarseAuthenticationError, match="hash mismatch"):
        authenticate_coarse_run(work, "coarse")


def test_authentication_rejects_partial_or_nonvalidation_run(tmp_path: Path) -> None:
    work, _ = _coarse_fixture(tmp_path)
    run = work / "runs" / "coarse"
    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["stage"] = "pilot_b"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    resolved_path = run / "resolved_config.json"
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    resolved["stage"] = "pilot_b"
    resolved_path.write_text(json.dumps(resolved), encoding="utf-8")
    checkpoint = run / "checkpoints" / "run_complete.json"
    checkpoint.write_text(
        json.dumps(
            {
                "status": "complete",
                "summary_sha256": _sha(summary_path),
                "test_opened": False,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CoarseAuthenticationError, match="complete 32-position validation"):
        authenticate_coarse_run(work, "coarse")


@dataclass
class _UnsafeDeployment:
    split: str
    sequence: str
    position: int
    trace_sha: str
    candidate: int
    selected_experts: np.ndarray
    routing_weights: np.ndarray
    activations: np.ndarray
    base_scores: np.ndarray
    base_error: np.ndarray
    correction_hidden: np.ndarray


def test_sanitization_rejects_any_oracle_field() -> None:
    source = _UnsafeDeployment(
        "validation",
        "v",
        0,
        "1" * 64,
        0,
        np.arange(8),
        np.ones(8),
        np.zeros((8, W)),
        np.zeros(V),
        np.zeros(V),
        np.zeros(2048),
    )
    with pytest.raises(Exception, match="forbidden"):
        sanitize_deployment_token(source)  # type: ignore[arg-type]
    with pytest.raises(OracleInputError):
        build_nested_direct_d_row([1.0], deployment_inputs={"correction_hidden": [0.0]})


def test_competitor_construction_batches_one_matrix_product_per_expert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = _token()
    calls: list[tuple[int, tuple[int, ...]]] = []

    def fake_seed(_candidate_row, _residual, *, candidate: int, expert: int):
        return SimpleNamespace(
            candidate=candidate,
            expert=expert,
            centre=np.zeros(W),
            radius=np.zeros(W),
        )

    def fake_build(rows, _residual, seed, *, start: int):
        matrix = np.asarray(rows)
        calls.append((int(seed.expert), matrix.shape))
        count = matrix.shape[0]
        return SimpleNamespace(
            centre=np.zeros((count, W)),
            radius=np.zeros((count, W)),
            arithmetic_method="controlled_outward",
            record_checksum=hashlib.sha256(
                f"{seed.expert}:{count}:{start}".encode()
            ).hexdigest(),
        )

    monkeypatch.setattr(cascade_module, "candidate_seed", fake_seed)
    monkeypatch.setattr(cascade_module, "build_direct_pair_chunk", fake_build)

    class FakeG:
        def __getitem__(self, key):
            if np.isscalar(key):
                return np.zeros(2048)
            ids = np.asarray(key)
            return np.zeros((ids.size, 2048))

    records: dict[Path, object] = {}

    class Interval:
        def __init__(self, centre, radius, method):
            self.center = np.asarray(centre)
            self.radius = np.asarray(radius)
            self.lower = self.center - self.radius
            self.upper = self.center + self.radius
            self.method = method

    class Provenance:
        def __init__(self, **values):
            self.__dict__.update(values)

    class Identity:
        def __init__(self, kind, expert, token_id, candidate, competitor):
            self.kind = kind
            self.expert_id = expert
            self.token_id = token_id
            self.candidate_id = candidate
            self.competitor_id = competitor

    def write(path, identity, provenance, interval, *, extra):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"record")
        checksum = hashlib.sha256(str(destination).encode()).hexdigest()
        stored = SimpleNamespace(
            identity=identity,
            provenance=provenance,
            interval=interval,
            header={"record_checksum_sha256": checksum, "extra": dict(extra)},
        )
        records[destination] = stored
        return stored, True

    backend = SimpleNamespace(
        IntervalVector=Interval,
        DualRowProvenance=Provenance,
        DualRowIdentity=Identity,
        write_dual_row=write,
        read_dual_row=lambda path: records[Path(path)],
    )
    residual = np.zeros((2048, W), dtype=np.float64)
    result = construct_competitor_rows(
        token=token,
        competitors=(2, 1),
        g=FakeG(),  # type: ignore[arg-type]
        residuals={expert: residual for expert in range(8)},
        expert_hashes={expert: f"{expert + 1:064x}" for expert in range(8)},
        database_root=tmp_path / "db",
        backend=backend,
    )
    assert len(calls) == 8
    assert all(shape == (2, 2048) for _, shape in calls)
    assert set(result) == {1, 2}
    assert all(len(value.routes) == 8 for value in result.values())


def _token() -> SanitizedDeploymentToken:
    scores = np.full(V, -100.0, dtype=np.float64)
    scores[0] = 0.0
    scores[1] = 0.2       # Base margin -0.2; direct-D clears at D4.
    scores[2] = -0.05     # Base margin +0.05; sparse signed row is needed.
    scores[3] = 0.0       # Exact equality remains unresolved.
    experts = np.arange(8, dtype=np.int64)
    weights = np.zeros(8, dtype=np.float64)
    weights[0] = 1.0
    activations = np.zeros((8, W), dtype=np.float64)
    activations[0, :4] = 1.0
    return SanitizedDeploymentToken(
        "validation",
        "validation_a",
        0,
        "1" * 64,
        0,
        experts,
        weights,
        activations,
        scores,
        np.zeros(V, dtype=np.float64),
    )


def _route(expert: int, slot: int, row: np.ndarray, order: tuple[int, ...] | None = None) -> RouteProofRow:
    progressive = build_nested_direct_d_row(row)
    sparse = build_sparse_record(progressive, order=order)
    return RouteProofRow(
        slot=slot,
        expert=expert,
        progressive=progressive,
        sparse=sparse,
        record_checksum=f"record-{expert}-{slot}",
        reference_checksum=hashlib.sha256(f"reference-{expert}-{slot}".encode()).hexdigest(),
        static_bytes=12288,
    )


def _proof(competitor: int, first_row: np.ndarray, order: tuple[int, ...] | None = None) -> CompetitorProofRows:
    routes = [_route(0, 0, first_row, order)]
    for slot in range(1, 8):
        routes.append(_route(slot, slot, np.zeros(W)))
    return CompetitorProofRows(competitor, tuple(routes))


def test_genuine_stage_executor_is_monotone_and_stops_at_exact() -> None:
    token = _token()
    row_d4 = np.zeros(W)
    row_d4[0] = 1.0
    row_sparse = np.zeros(W)
    row_sparse[:4] = (0.49, -0.49, 1.51, -1.51)
    order = (2, 3, 0, 1, *range(4, W))
    rows = {
        1: _proof(1, row_d4),
        2: _proof(2, row_sparse, order),
        3: _proof(3, np.zeros(W)),
    }
    coarse = CoarseTokenSurvivors(
        "validation_a", 0, "1" * 64, 0, (1, 2, 3), 1000, 1, "2" * 64
    )
    output = execute_token_cascade(
        token=token,
        coarse=coarse,
        proof_rows=rows,
        sparse_counts=(4,),
    )
    survivor_counts = [int(row["survivors_remaining"]) for row in output.cascade_rows]
    assert survivor_counts == sorted(survivor_counts, reverse=True)
    assert output.cascade_rows[1]["stage"] == "D4"
    assert output.cascade_rows[1]["survivors_remaining"] == 2
    assert output.cascade_rows[2]["stage"] == "DS4"
    assert output.cascade_rows[2]["survivors_remaining"] == 1
    assert output.cascade_rows[-1]["stage"] == "DEXACT"
    assert output.final_survivors == (3,)
    assert output.cumulative_logical_bytes > coarse.coarse_logical_bytes
    stage_pages = {row["stage"]: row["incremental_pages_4k"] for row in output.cascade_rows}
    assert stage_pages["D4"] == 3 * 8
    assert stage_pages["DS4"] == 2 * 8
    assert stage_pages["D6"] == 1 * 8
    assert stage_pages["DEXACT"] == 1 * 8 * 2
    assert output.cumulative_pages_4k == sum(
        int(row["incremental_pages_4k"]) for row in output.cascade_rows
    )
    assert output.cascade_rows[-1]["cumulative_direct_D_records_fetched"] == sum(
        int(row["direct_D_records_fetched"]) for row in output.cascade_rows
    )
    assert all(
        int(row["direct_D_records_fetched"])
        == int(row["survivors_entering"]) * 8
        for row in output.cascade_rows[1:]
    )


def test_executor_computes_complete_base_margin_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _token()
    rows = {
        1: _proof(1, np.zeros(W)),
        2: _proof(2, np.zeros(W)),
        3: _proof(3, np.zeros(W)),
    }
    coarse = CoarseTokenSurvivors(
        "validation_a", 0, "1" * 64, 0, (1, 2, 3), 1000, 1, "2" * 64
    )
    original = cascade_module.base_margin_interval
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(cascade_module, "base_margin_interval", counted)
    execute_token_cascade(
        token=token,
        coarse=coarse,
        proof_rows=rows,
        sparse_counts=(4,),
        diagnostic_sparse_counts=(),
    )
    assert calls == 1


def test_record_page_rounding_is_per_record_not_aggregate() -> None:
    assert _record_pages(1) == 1
    assert _record_pages(PAGE_BYTES := 4096) == 1
    assert _record_pages(PAGE_BYTES + 1) == 2
    assert 8 * _record_pages(80) == 8
    assert _record_pages(8 * 80) == 1


def test_d6_remains_reachable_after_selected_sparse_cap() -> None:
    scores = np.full(V, -100.0, dtype=np.float64)
    scores[0] = 0.0
    scores[1] = 0.185
    weights = np.zeros(8)
    weights[0] = 1.0
    activations = np.zeros((8, W))
    activations[0, 100] = 1.0
    token = SanitizedDeploymentToken(
        "validation",
        "validation_a",
        0,
        "1" * 64,
        0,
        np.arange(8),
        weights,
        activations,
        scores,
        np.zeros(V),
    )
    row = np.zeros(W)
    row[0] = 1.0
    row[100] = 0.2
    first = tuple(range(1, 33))
    order = (*first, *(index for index in range(W) if index not in set(first)))
    proof = {1: _proof(1, row, order)}
    coarse = CoarseTokenSurvivors(
        "validation_a", 0, "1" * 64, 0, (1,), 1000, 1, "2" * 64
    )
    output = execute_token_cascade(token=token, coarse=coarse, proof_rows=proof)
    stages = [str(value["stage"]) for value in output.cascade_rows]
    assert stages[:6] == ["D0", "D4", "DS4", "DS8", "DS16", "DS32"]
    assert "D6" in stages
    assert all("DS64" not in stage for stage in stages)
    assert output.diagnostic_sparse_rows
    assert all(
        row["deployment_role"] == "diagnostic_branch_not_pruning"
        for row in output.diagnostic_sparse_rows
    )
    assert output.final_survivors == ()


def test_outward_weight_scaling_handles_negative_coefficients() -> None:
    lower, upper = outward_scale_interval((1.0, 2.0), -3.0)
    assert lower <= -6.0
    assert upper >= -3.0


@dataclass
class _Audit:
    sequence: str
    position: int
    exact_target: int
    exact_scores: np.ndarray
    exact_score_error: np.ndarray
    exact_margin_from_candidate: np.ndarray


def test_posthoc_audit_is_separate_and_contains_reference() -> None:
    token = _token()
    row = np.zeros(W)
    rows = {3: _proof(3, row)}
    coarse = CoarseTokenSurvivors(
        "validation_a", 0, "1" * 64, 0, (3,), 10, 1, "2" * 64
    )
    output = execute_token_cascade(
        token=token, coarse=coarse, proof_rows=rows, sparse_counts=(4,)
    )
    scores = np.copy(token.base_scores)
    audit = _Audit(
        "validation_a",
        0,
        0,
        scores,
        np.zeros(V),
        scores[0] - scores,
    )
    audited = audit_token_output(token, output, audit)  # type: ignore[arg-type]
    assert audited.containment_failures == 0
    assert not audited.false_certificate
    assert all(row["exact_margin_contained"] for row in audited.precision_rows)


def test_posthoc_audit_requires_full_reference_interval_containment() -> None:
    token = _token()
    rows = {3: _proof(3, np.zeros(W))}
    coarse = CoarseTokenSurvivors(
        "validation_a", 0, "1" * 64, 0, (3,), 10, 1, "2" * 64
    )
    output = execute_token_cascade(
        token=token,
        coarse=coarse,
        proof_rows=rows,
        sparse_counts=(4,),
        diagnostic_sparse_counts=(),
    )
    scores = np.copy(token.base_scores)
    error = np.zeros(V)
    error[0] = 1.0
    error[3] = 1.0
    audit = _Audit(
        "validation_a",
        0,
        0,
        scores,
        error,
        scores[0] - scores,
    )
    audited = audit_token_output(token, output, audit)  # type: ignore[arg-type]
    assert audited.containment_failures > 0
    assert any(
        not row["audit_interval_fully_contained"] for row in audited.precision_rows
    )
