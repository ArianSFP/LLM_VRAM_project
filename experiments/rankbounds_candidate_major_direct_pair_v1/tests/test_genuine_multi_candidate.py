from __future__ import annotations

import csv
import hashlib
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SRC = WORK_DIR / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import genuine_multi_candidate as multi  # noqa: E402
from genuine_inputs import AuditToken  # noqa: E402
from genuine_multi_candidate import (  # noqa: E402
    COMPLETE_STATUS,
    GRADE_B2,
    MODEL_SHA,
    SOURCE_COMMIT,
    AuthenticatedTopOneChain,
    CandidateScreenResult,
    MultiCandidateError,
    RankTwoDeploymentOutput,
    TopOneAuthenticationError,
    audit_rank_two_output,
    authenticate_top_one_chain,
    deployment_api_has_no_audit_or_target_inputs,
    derive_rank_two_token,
)
from genuine_survivor_cascade import (  # noqa: E402
    AuthenticatedCoarseRun,
    CoarseTokenSurvivors,
    SanitizedDeploymentToken,
    TokenCascadeOutput,
)
from interval_dual_cache import EXPECTED_SHA256 as G_SHA  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _token(*, candidate: int = 0) -> SanitizedDeploymentToken:
    scores = np.full(multi.V, -10.0, dtype=np.float64)
    scores[0] = 4.0
    scores[1] = 3.0
    scores[2] = 3.0
    return SanitizedDeploymentToken(
        split="validation",
        sequence="instruction_val_01",
        position=0,
        trace_sha="1" * 64,
        candidate=candidate,
        selected_experts=np.arange(8, dtype=np.int64),
        routing_weights=np.zeros(8, dtype=np.float64),
        activations=np.zeros((8, multi.W), dtype=np.float64),
        base_scores=scores,
        base_error=np.zeros(multi.V, dtype=np.float64),
    )


def test_rank_two_comes_only_from_base_scores_with_lowest_id_ties() -> None:
    pair, rank_two = derive_rank_two_token(_token())
    assert pair == (0, 1)
    assert rank_two.candidate == 1
    assert not rank_two.base_scores.flags.writeable
    with pytest.raises(MultiCandidateError, match="top-one candidate"):
        derive_rank_two_token(_token(candidate=2))


def test_deployment_api_has_no_audit_target_or_width_tuning_input() -> None:
    assert deployment_api_has_no_audit_or_target_inputs()
    for function in (
        multi.derive_rank_two_token,
        multi.screen_rank_two_width512,
        multi.execute_rank_two_cascades,
    ):
        parameters = set(inspect.signature(function).parameters)
        assert not parameters.intersection(
            {"audit", "audits", "target", "targets", "exact_target"}
        )
    assert "width" not in inspect.signature(multi.screen_rank_two_width512).parameters
    assert multi.WIDTH == 512
    screen_source = inspect.getsource(multi.screen_rank_two_width512)
    assert "interval_dot_rows" not in screen_source
    assert "exact_target" not in screen_source
    assert "exact_margin" not in screen_source


def test_rank_two_screen_covers_every_id_and_keeps_equality_unresolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, token = derive_rank_two_token(_token())
    vocabulary_rows = 5
    monkeypatch.setattr(multi, "V", vocabulary_rows)
    monkeypatch.setattr(multi, "candidate_seed", lambda *_args, **_kwargs: object())

    def fake_t(g_chunk: np.ndarray, *_args: object, **_kwargs: object) -> object:
        return SimpleNamespace(
            rows=len(g_chunk), centre_checksum="a" * 64, radius_checksum="b" * 64
        )

    def fake_pair(t: object, _seed: object) -> object:
        rows = int(getattr(t, "rows"))
        zeros = np.zeros((rows, multi.WIDTH), dtype=np.float64)
        return SimpleNamespace(
            centre=zeros,
            radius=zeros,
            absolute_upper=zeros,
            centre_checksum="c" * 64,
            radius_checksum="d" * 64,
            arithmetic_method="controlled_exact_zero_pair",
        )

    monkeypatch.setattr(multi, "build_expert_t_chunk", fake_t)
    monkeypatch.setattr(multi, "direct_pair_from_t_chunk", fake_pair)
    monkeypatch.setattr(multi, "up", lambda value: np.asarray(value, dtype=np.float64))
    residual = np.zeros((2048, multi.WIDTH), dtype=np.float64)
    bundle = multi.screen_rank_two_width512(
        tokens=(token,),
        g=np.zeros((vocabulary_rows, 2048), dtype=np.float64),
        residuals={expert: residual for expert in range(8)},
        expert_hashes={expert: f"{expert + 1:064x}" for expert in range(8)},
        chunk_rows=2,
    )
    result = bundle.results[0]
    assert result.chunk_ranges == ((0, 2), (2, 4), (4, 5))
    assert len(result.chunk_checksums) == 3
    assert result.lower.shape == (vocabulary_rows,)
    assert result.upper.shape == (vocabulary_rows,)
    assert result.survivor_ids == (0, 2)
    assert result.candidate not in result.survivor_ids
    assert len(bundle.route_soundness_rows) == 8 * 3
    assert all(
        row["signed_direct_D_dot_evaluated"] is False
        for row in bundle.route_soundness_rows
    )
    expected_logical = vocabulary_rows * (8 * 4 + 16)
    expected_pages = 8 * 1 + 1
    assert result.logical_bytes == expected_logical
    assert result.pages_4k == expected_pages


def _screen(token: SanitizedDeploymentToken) -> CandidateScreenResult:
    lower = np.full(multi.V, 0.5, dtype=np.float64)
    lower[token.candidate] = -np.inf
    upper = np.full(multi.V, np.inf, dtype=np.float64)
    return CandidateScreenResult(
        sequence=token.sequence,
        position=token.position,
        trace_sha=token.trace_sha,
        candidate=token.candidate,
        survivor_ids=(),
        lower=lower,
        upper=upper,
        chunk_ranges=((0, multi.V),),
        chunk_checksums=("2" * 64,),
        scan_manifest_sha="3" * 64,
        logical_bytes=1024,
        pages_4k=1,
        minimum_lower_margin=-1.0,
        largest_upper_margin=1.0,
    )


def test_candidate_screen_fails_closed_on_omitted_survivor_or_page_undercount() -> None:
    _, token = derive_rank_two_token(_token())
    lower = np.ones(multi.V, dtype=np.float64)
    lower[token.candidate] = -1.0
    lower[7] = -0.25
    upper = np.full(multi.V, 2.0, dtype=np.float64)
    common = dict(
        sequence=token.sequence,
        position=token.position,
        trace_sha=token.trace_sha,
        candidate=token.candidate,
        lower=lower,
        upper=upper,
        chunk_ranges=((0, multi.V),),
        chunk_checksums=("2" * 64,),
        scan_manifest_sha="3" * 64,
        logical_bytes=4097,
        minimum_lower_margin=-0.25,
        largest_upper_margin=2.0,
    )
    with pytest.raises(ValueError, match="complete strict scan"):
        CandidateScreenResult(survivor_ids=(), pages_4k=2, **common)
    with pytest.raises(ValueError, match="page count"):
        CandidateScreenResult(survivor_ids=(7,), pages_4k=1, **common)


def test_empty_stage_rows_retain_required_scientific_identity_columns() -> None:
    row = multi._empty_table_row(
        run_id="controlled",
        table="exact_d_fallback.csv",
        stage="not_needed",
        bound_family="rank2_exact_interval_complete_direct_D",
    )
    required = {
        "run_id",
        "source_commit",
        "model_sha",
        "trace_sha",
        "split",
        "sequence",
        "token_position",
        "candidate",
        "candidate_rank",
        "competitor",
        "expert",
        "evidence_grade",
        "bound_family",
        "block_width",
        "norm_encoding",
        "direct_D_stage",
        "correction_count",
        "complete_vocabulary_status",
        "containment_status",
    }
    assert required <= set(row)
    assert row["status"] == "no_rows"


def test_authenticated_survivor_id_parser_rejects_noncanonical_order() -> None:
    assert multi._parse_ids("2;7;19") == (2, 7, 19)
    with pytest.raises(TopOneAuthenticationError, match="invalid final survivor IDs"):
        multi._parse_ids("7;2;19")


def _cascade(token: SanitizedDeploymentToken) -> TokenCascadeOutput:
    return TokenCascadeOutput(
        sequence=token.sequence,
        position=token.position,
        candidate=token.candidate,
        initial_survivors=(),
        final_survivors=(),
        cascade_rows=(
            {
                "stage": "D0",
                "survivors_remaining": 0,
                "incremental_logical_bytes": 1024,
                "cumulative_logical_bytes": 1024,
            },
        ),
        precision_rows=(),
        sparse_rows=(),
        diagnostic_sparse_rows=(),
        exact_rows=(),
        cumulative_logical_bytes=1024,
        cumulative_pages_4k=1,
        cumulative_macs=0,
    )


def test_rank_two_audit_rebases_margin_posthoc_and_flags_wrong_certificate() -> None:
    _, token = derive_rank_two_token(_token())
    scores = np.full(multi.V, -2.0, dtype=np.float64)
    scores[0] = 1.0
    scores[1] = 2.0
    # This stored field is deliberately based on rank one. The post-hoc helper
    # must replace it before calling the shared cascade audit.
    rank_one_margin = scores[0] - scores
    audit = AuditToken(
        sequence=token.sequence,
        position=token.position,
        exact_target=1,
        exact_scores=scores,
        exact_score_error=np.zeros(multi.V),
        exact_margin_from_candidate=rank_one_margin,
    )
    deployment = RankTwoDeploymentOutput(token, _screen(token), _cascade(token))
    result = audit_rank_two_output(deployment, audit)
    assert result.candidate_correct
    assert not result.false_certificate
    assert result.screen_containment_failures == 0

    wrong = AuditToken(
        sequence=token.sequence,
        position=token.position,
        exact_target=0,
        exact_scores=scores,
        exact_score_error=np.zeros(multi.V),
        exact_margin_from_candidate=rank_one_margin,
    )
    assert audit_rank_two_output(deployment, wrong).false_certificate


def _selection() -> tuple[tuple[str, int], ...]:
    return tuple(
        (sequence, position)
        for sequence in (
            "instruction_val_01",
            "math_val_01",
            "prose_val_01",
            "structured_val_01",
        )
        for position in range(8)
    )


def _top_one_fixture(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    work = root / "work"
    coarse_run = work / "runs" / "validation"
    coarse_tables = coarse_run / "tables"
    selection = _selection()
    coarse_tokens: list[CoarseTokenSurvivors] = []
    scan_rows: list[dict[str, object]] = []
    for index, key in enumerate(selection):
        trace = f"{index + 1:064x}"
        candidate = 100 + index
        coarse_tokens.append(
            CoarseTokenSurvivors(
                key[0], key[1], trace, candidate, (), 1000, 1, f"{index + 40:064x}"
            )
        )
        scan_rows.append(
            {
                "sequence": key[0],
                "token_position": key[1],
                "trace_sha": trace,
                "candidate": candidate,
                "block_width": 512,
                "rows_covered": multi.V,
                "competitor_rows_covered": multi.V - 1,
                "evidence_grade": GRADE_B2,
                "complete_vocabulary_status": COMPLETE_STATUS,
                "containment_status": "contained",
                "containment_failures": 0,
                "test_opened": False,
            }
        )
    _write_csv(coarse_tables / "full_vocabulary_scan.csv", scan_rows)
    _write_csv(
        coarse_tables / "full_vocabulary_survivors.csv",
        [{"status": "no_survivors"}],
    )
    coarse_summary = {
        "schema": "rankbounds-candidate-major-genuine-stage-v1",
        "stage": "validation",
        "status": "complete",
    }
    coarse_run.mkdir(parents=True, exist_ok=True)
    (coarse_run / "summary.json").write_text(json.dumps(coarse_summary), encoding="utf-8")
    (coarse_run / "provenance.json").write_text("{}\n", encoding="utf-8")
    (coarse_run / "resolved_config.json").write_text("{}\n", encoding="utf-8")
    coarse_checkpoint = coarse_run / "checkpoints" / "run_complete.json"
    coarse_checkpoint.parent.mkdir(parents=True)
    coarse_checkpoint.write_text("{}\n", encoding="utf-8")
    coarse_hashes = {
        "full_vocabulary_scan.csv": _sha(coarse_tables / "full_vocabulary_scan.csv"),
        "full_vocabulary_survivors.csv": _sha(
            coarse_tables / "full_vocabulary_survivors.csv"
        ),
    }
    coarse = AuthenticatedCoarseRun(
        run_id="validation",
        run_dir=coarse_run,
        source_commit=SOURCE_COMMIT,
        model_sha=MODEL_SHA,
        folded_g_sha=G_SHA,
        stage="validation",
        best_block_width=1,
        selection=selection,
        tokens=tuple(coarse_tokens),
        summary_sha=_sha(coarse_run / "summary.json"),
        table_hashes=coarse_hashes,
        source_tensor_hashes={0: "a" * 64},
    )
    monkeypatch.setattr(multi, "authenticate_coarse_run", lambda *_args, **_kwargs: coarse)

    cascade = work / "runs" / "validation_survivor_direct_d"
    tables = cascade / "tables"
    result_rows: list[dict[str, object]] = []
    proof_rows: list[dict[str, object]] = []
    for token in coarse_tokens:
        common = {
            "sequence": token.sequence,
            "token_position": token.position,
            "trace_sha": token.trace_sha,
            "candidate": token.candidate,
            "evidence_grade": GRADE_B2,
            "containment_status": "contained",
            "containment_failures": 0,
            "false_certificate": False,
            "test_opened": False,
        }
        result_rows.append(
            {
                **common,
                "certified": True,
                "final_survivor_ids": "",
                "total_logical_bytes": 2048,
                "total_pages_4k": 1,
            }
        )
        proof_rows.append(
            {
                **common,
                "stage": "D0",
                "survivors_remaining": 0,
                "cumulative_logical_bytes": 2048,
                "cumulative_pages_4k": 1,
            }
        )
    _write_csv(tables / "direct_d_survivor_results.csv", result_rows)
    _write_csv(tables / "proof_cascade.csv", proof_rows)
    for name in multi.REQUIRED_TOP_ONE_CASCADE_TABLES:
        path = tables / name
        if not path.exists():
            _write_csv(path, [{"status": "no_rows"}])
    table_hashes = {
        name: _sha(tables / name) for name in multi.REQUIRED_TOP_ONE_CASCADE_TABLES
    }
    direct_manifest = "d" * 64
    summary = {
        "schema": "rankbounds-candidate-major-survivor-cascade-v1",
        "status": "complete",
        "run_id": "validation_survivor_direct_d",
        "coarse_run_id": "validation",
        "coarse_summary_sha256": coarse.summary_sha,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "model_content_hash_verified": True,
        "folded_g_sha256": G_SHA,
        "positions": 32,
        "containment_failures": 0,
        "false_certificates": 0,
        "pair_false_certificates": 0,
        "direct_D_record_manifest_sha256": direct_manifest,
        "test_opened": False,
        "table_hashes": table_hashes,
    }
    cascade.mkdir(parents=True, exist_ok=True)
    (cascade / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (cascade / "resolved_config.json").write_text(
        json.dumps(
            {
                "schema": "rankbounds-candidate-major-survivor-cascade-config-v1",
                "run_id": "validation_survivor_direct_d",
                "coarse_run_id": "validation",
                "coarse_summary_sha256": coarse.summary_sha,
                "selection": [list(value) for value in selection],
                "source_commit": SOURCE_COMMIT,
                "model_sha256": MODEL_SHA,
                "model_content_hash_verified": True,
                "folded_g_sha256": G_SHA,
                "test_opened": False,
            }
        ),
        encoding="utf-8",
    )
    (cascade / "provenance.json").write_text(
        json.dumps(
            {
                "schema": "rankbounds-candidate-major-survivor-cascade-provenance-v1",
                "source_commit": SOURCE_COMMIT,
                "model_sha256": MODEL_SHA,
                "model_content_hash_verified": True,
                "folded_g_sha256": G_SHA,
                "coarse_summary_sha256": coarse.summary_sha,
                "coarse_table_hashes": coarse_hashes,
                "source_tensor_hashes": {"0": "a" * 64},
                "direct_D_record_manifest_sha256": direct_manifest,
                "test_opened": False,
            }
        ),
        encoding="utf-8",
    )
    checkpoint = cascade / "checkpoints" / "run_complete.json"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text(
        json.dumps(
            {
                "status": "complete",
                "summary_sha256": _sha(cascade / "summary.json"),
                "test_opened": False,
            }
        ),
        encoding="utf-8",
    )
    return work, tables / "proof_cascade.csv"


def test_top_one_chain_authenticates_all_width_scan_cascade_and_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work, proof = _top_one_fixture(tmp_path, monkeypatch)
    result = authenticate_top_one_chain(work)
    assert isinstance(result, AuthenticatedTopOneChain)
    assert len(result.tokens) == 32
    assert all(token.certified for token in result.tokens)
    proof.write_text(proof.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(TopOneAuthenticationError, match="table hash"):
        authenticate_top_one_chain(work)


def test_top_one_chain_fails_closed_when_cascade_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work, _ = _top_one_fixture(tmp_path, monkeypatch)
    missing = work / "runs/validation_survivor_direct_d/summary.json"
    missing.unlink()
    with pytest.raises(TopOneAuthenticationError, match="missing"):
        authenticate_top_one_chain(work)


def test_wrapper_has_no_target_or_width_selection_and_does_not_run_implicitly() -> None:
    source = (WORK_DIR / "scripts/run_multi_candidate.ps1").read_text(encoding="utf-8")
    assert "$Target" not in source
    assert "$Width" not in source
    assert "genuine_multi_candidate.py" in source
    assert "validation_survivor_direct_d" in source
    assert "[int]$ChunkRows = 8192" in source
