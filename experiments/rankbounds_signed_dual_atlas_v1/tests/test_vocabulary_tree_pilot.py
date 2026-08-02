from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from dual_reference import IntervalVector  # noqa: E402
from dual_database import (  # noqa: E402
    DualRowIdentity,
    DualRowProvenance,
    write_dual_row,
)
from dual_pilot import TokenState  # noqa: E402
from folded_head import MODEL_SHA256  # noqa: E402
from vocabulary_tree import _required_block_radii  # noqa: E402
from vocabulary_tree_pilot import (  # noqa: E402
    ImmutableDatabaseConflict,
    RecordChecksumError,
    ResidualFrobeniusRecord,
    RuntimeToken,
    TreeNodeRecord,
    TreeStore,
    _block_norms_upper,
    _leaf_block_radii,
    _parser,
    build_residual_frobenius_database,
    build_tree_database,
    candidate_score_interval,
    conservative_exact_row_uppers,
    conservative_node_uppers,
    residual_tail_blocks,
    search_tree_batch,
)


def _dyadic_rows() -> np.ndarray:
    rng = np.random.default_rng(20260731)
    return rng.integers(-24, 25, size=(19, 8)).astype(np.float64) / 8.0


def _build_small_tree(tmp_path: Path, rows: np.ndarray) -> TreeStore:
    gamma = np.ones(rows.shape[1], dtype=np.float64)
    return build_tree_database(
        tmp_path / "tree",
        row_reader=lambda start, stop: rows[start:stop],
        row_count=rows.shape[0],
        dimension=rows.shape[1],
        gamma_weight=gamma,
        block_size=2,
        leaf_size=3,
        source_metadata={
            "model_sha256": "0" * 64,
            "folded_product_contract": "synthetic_exact_dyadic",
        },
    )


def _runtime(
    *,
    key: str,
    candidate: int,
    h0: np.ndarray,
    candidate_lower: float,
    tail: np.ndarray | None = None,
    block_size: int = 2,
) -> RuntimeToken:
    interval = IntervalVector(
        np.asarray(h0, dtype=np.float64),
        np.zeros_like(h0, dtype=np.float64),
        "synthetic_exact_h0",
    )
    block_abs = _block_norms_upper(np.abs(h0), block_size)
    residual = (
        np.zeros(h0.size // block_size, dtype=np.float64)
        if tail is None
        else np.asarray(tail, dtype=np.float64)
    )
    return RuntimeToken(
        token_key=key,
        split="validation",
        sequence_id="synthetic_val_01",
        token_position=0,
        candidate_id=candidate,
        h0=interval,
        h0_block_abs_upper=block_abs,
        residual_tail_blocks=residual,
        candidate_interval_center=candidate_lower,
        candidate_interval_radius=0.0,
        candidate_lower=candidate_lower,
        candidate_t_records=0,
        candidate_t_missing=0,
        candidate_t_pages_4k=0,
        residual_metadata_records=0,
        residual_metadata_pages_4k=0,
        output_candidate_pages_4k=1,
        route_signature="synthetic",
    )


def test_vectorized_leaf_radii_dominate_independent_reference() -> None:
    rows = _dyadic_rows()[:7]
    center = rows[0]
    observed = _leaf_block_radii(rows, center, 2)
    required = _required_block_radii(rows, center, 2)
    assert np.all(observed >= required)


def test_streamed_tree_is_complete_immutable_and_parent_contained(
    tmp_path: Path,
) -> None:
    rows = _dyadic_rows()
    tree = _build_small_tree(tmp_path, rows)
    assert tree.row_count == rows.shape[0]
    assert tree.leaf_count == 7
    assert tree.index[tree.root_id]["token_start"] == 0
    assert tree.index[tree.root_id]["token_stop"] == rows.shape[0]
    tree.validate_parent_containment()
    root = tree.read_node(tree.root_id)
    assert root.center_token_id == 0
    assert root.record_bytes % 4096 == 0

    with pytest.raises(ImmutableDatabaseConflict, match="gamma"):
        build_tree_database(
            tmp_path / "tree",
            row_reader=lambda start, stop: rows[start:stop],
            row_count=rows.shape[0],
            dimension=rows.shape[1],
            gamma_weight=np.full(rows.shape[1], 2.0),
            block_size=2,
            leaf_size=3,
            source_metadata={
                "model_sha256": "0" * 64,
                "folded_product_contract": "synthetic_exact_dyadic",
            },
        )


def test_tree_payload_corruption_is_rejected(tmp_path: Path) -> None:
    rows = _dyadic_rows()
    tree = _build_small_tree(tmp_path, rows)
    with tree.nodes_path.open("r+b", buffering=0) as stream:
        stream.seek(4096)
        original = stream.read(1)
        stream.seek(4096)
        stream.write(bytes([original[0] ^ 1]))
    with pytest.raises(RecordChecksumError, match="SHA-256"):
        TreeStore.open(tree.root)
    per_record = TreeStore.open(tree.root, verify_file_hash=False)
    with pytest.raises(RecordChecksumError, match="payload checksum"):
        per_record.read_node(0)


def test_residual_frobenius_tail_contains_direct_update() -> None:
    rng = np.random.default_rng(19)
    residual = (
        rng.integers(-4, 5, size=(2048, 512)).astype(np.float64) / 16.0
    )
    x = rng.integers(-5, 6, size=512).astype(np.float64) / 8.0
    weight = 0.625
    frobenius = np.asarray(
        [
            np.nextafter(np.linalg.norm(block), np.inf)
            for block in residual.reshape(1024, 2, 512)
        ],
        dtype=np.float64,
    )
    record = ResidualFrobeniusRecord(
        expert_id=3,
        source_expert_sha256="1" * 64,
        reconstruction_equal=True,
        block_frobenius_upper=frobenius,
        record_index=0,
        record_offset=0,
        record_bytes=8192,
        record_checksum_sha256="2" * 64,
        header_page_sha256="3" * 64,
        payload_sha256="4" * 64,
    )

    class Token:
        selected_experts = np.asarray([3], dtype=np.int64)
        routing_weights = np.asarray([weight], dtype=np.float64)
        x_down = x[np.newaxis, :]

    tail, slots = residual_tail_blocks(
        Token(),
        {3: record},
        block_size=2,
    )
    direct = weight * (residual @ x)
    direct_norms = _block_norms_upper(direct, 2)
    assert len(slots) == 1
    assert np.all(direct_norms <= tail)


def test_candidate_lower_prefers_authenticated_contained_t_record(
    tmp_path: Path,
) -> None:
    expert_id = 3
    candidate_id = 17
    source_sha = "1" * 64
    t_center = np.zeros(512, dtype=np.float64)
    t_center[0] = 1.0
    t_interval = IntervalVector(
        t_center,
        np.zeros(512, dtype=np.float64),
        "synthetic_exact_T",
    )
    t_path = (
        tmp_path
        / f"expert_{expert_id:03d}"
        / "T"
        / f"token_{candidate_id:06d}.dual"
    )
    write_dual_row(
        t_path,
        DualRowIdentity("T", expert_id, candidate_id, None, None),
        DualRowProvenance(
            model_sha256=MODEL_SHA256,
            trace_sha256="2" * 64,
            source_tensor_sha256=source_sha,
            construction_method="synthetic_exact_T",
            arithmetic_bound="zero-radius dyadic test",
        ),
        t_interval,
    )
    h0_center = np.zeros(2048, dtype=np.float64)
    h0_center[0] = 2.0
    h0 = IntervalVector(
        h0_center,
        np.zeros(2048, dtype=np.float64),
        "synthetic_exact_h0",
    )
    state = TokenState(
        h0=h0,
        residual_update=IntervalVector(
            np.zeros(2048),
            np.zeros(2048),
            "zero",
        ),
        full=h0,
        direct_full_hidden=h0_center,
        direct_shadow_hidden=h0_center,
        direct_hidden_contained=True,
        route_signature="synthetic",
    )

    class Token:
        selected_experts = np.asarray([expert_id], dtype=np.int64)
        routing_weights = np.asarray([0.5], dtype=np.float64)
        x_down = np.zeros((1, 512), dtype=np.float64)

    Token.x_down[0, 0] = 1.0
    record = ResidualFrobeniusRecord(
        expert_id=expert_id,
        source_expert_sha256=source_sha,
        reconstruction_equal=True,
        block_frobenius_upper=np.zeros(64),
        record_index=0,
        record_offset=0,
        record_bytes=8192,
        record_checksum_sha256="3" * 64,
        header_page_sha256="4" * 64,
        payload_sha256="5" * 64,
    )
    candidate_row = np.zeros(2048, dtype=np.float64)
    candidate_row[0] = 1.0
    center, radius, used, missing, pages = candidate_score_interval(
        token=Token(),
        state=state,
        candidate_id=candidate_id,
        candidate_folded_row=candidate_row,
        dual_database_root=tmp_path,
        residual_records={expert_id: record},
        per_slot_tail_blocks=(np.zeros(64),),
        block_size=32,
    )
    assert center - radius <= 2.5 <= center + radius
    assert used == 1
    assert missing == 0
    assert pages == 3


def test_residual_frobenius_database_is_page_aligned_and_authenticated(
    tmp_path: Path,
) -> None:
    base = np.zeros((2048, 512), dtype=np.float64)
    residual = np.zeros_like(base)
    residual[0, 0] = 0.25
    residual[31, 511] = -0.5
    source = base + residual

    class View:
        def __enter__(self) -> "View":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def dequantize(self, dtype: object) -> np.ndarray:
            return np.asarray(source, dtype=dtype)

    class Experts:
        def routed_tensor(self, layer: int, projection: str) -> str:
            assert layer == 39
            assert projection == "down"
            return "down"

        def base_and_residual(
            self,
            layer: int,
            expert: int,
            projection: str,
            codec: str,
        ) -> tuple[np.ndarray, np.ndarray]:
            assert (layer, expert, projection, codec) == (
                39,
                7,
                "down",
                "high2_centered",
            )
            return base, residual

        def expert(self, descriptor: str, expert: int) -> View:
            assert descriptor == "down"
            assert expert == 7
            return View()

        def expert_sha256(
            self,
            layer: int,
            expert: int,
            projection: str,
        ) -> str:
            assert (layer, expert, projection) == (39, 7, "down")
            return "6" * 64

    class Model:
        experts = Experts()

    store = build_residual_frobenius_database(
        tmp_path / "residual",
        model=Model(),
        expert_ids=(7,),
        block_size=32,
        model_sha256=MODEL_SHA256,
    )
    record = store.read(7)
    assert record.reconstruction_equal
    assert record.record_bytes == 8192
    assert record.block_frobenius_upper.shape == (64,)
    assert record.block_frobenius_upper[0] >= np.sqrt(0.25**2 + 0.5**2)


def test_node_and_exact_row_bounds_cover_unknown_residual_tail() -> None:
    rows = np.asarray(
        [
            [2.0, -1.0, 0.5, 0.0],
            [1.5, -0.5, 0.25, 0.5],
            [2.25, -1.25, 0.0, -0.25],
        ],
        dtype=np.float64,
    )
    center = rows[0]
    radii = _leaf_block_radii(rows, center, 2)
    node = TreeNodeRecord(
        node_id=0,
        level=0,
        depth=0,
        token_start=0,
        token_stop=3,
        center_token_id=0,
        left_child=None,
        right_child=None,
        center=center,
        block_radii=radii,
    )
    h0 = np.asarray([1.0, 0.5, -0.25, 2.0], dtype=np.float64)
    delta = np.asarray([0.125, -0.25, 0.5, -0.125], dtype=np.float64)
    tail = _block_norms_upper(delta, 2)
    runtime = _runtime(
        key="validation/synthetic_val_01/000",
        candidate=0,
        h0=h0,
        candidate_lower=-100.0,
        tail=tail,
    )
    node_upper = conservative_node_uppers(
        node,
        [runtime],
        block_size=2,
    )[0]
    row_uppers = conservative_exact_row_uppers(
        rows,
        [runtime],
        block_size=2,
    )[:, 0]
    true_scores = rows @ (h0 + delta)
    assert node_upper >= np.max(true_scores)
    assert np.all(row_uppers >= true_scores)


def test_batch_search_certifies_only_after_every_competitor_eliminated(
    tmp_path: Path,
) -> None:
    rows = np.asarray(
        [
            [10.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    tree = build_tree_database(
        tmp_path / "search",
        row_reader=lambda start, stop: rows[start:stop],
        row_count=rows.shape[0],
        dimension=rows.shape[1],
        gamma_weight=np.ones(4, dtype=np.float64),
        block_size=2,
        leaf_size=2,
        source_metadata={"contract": "synthetic"},
    )
    h0 = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    correct = _runtime(
        key="validation/synthetic_val_01/000",
        candidate=0,
        h0=h0,
        candidate_lower=9.999999,
    )
    wrong = _runtime(
        key="validation/synthetic_val_01/001",
        candidate=1,
        h0=h0,
        candidate_lower=1.999999,
    )
    results, physical = search_tree_batch(
        tree=tree,
        runtime_tokens=(correct, wrong),
        folded_row_reader=lambda start, stop: rows[start:stop],
        tensor_offset=0,
        encoded_row_bytes=32,
    )
    assert results[0].survivor_count == 0
    assert results[1].survivor_count >= 1
    assert sum(
        int(row["competitor_count"])
        for row in results[1].survivors or []
    ) == results[1].survivor_count
    assert any(
        row["competitor_token_start"] <= 0
        < row["competitor_token_stop_exclusive"]
        for row in results[1].survivors or []
    )
    assert physical["tree_node_records"] <= tree.node_count


def test_exact_tie_survives_conservative_strict_comparison(
    tmp_path: Path,
) -> None:
    rows = np.asarray(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]],
        dtype=np.float64,
    )
    tree = build_tree_database(
        tmp_path / "tie",
        row_reader=lambda start, stop: rows[start:stop],
        row_count=3,
        dimension=2,
        gamma_weight=np.ones(2, dtype=np.float64),
        block_size=1,
        leaf_size=1,
        source_metadata={"contract": "synthetic"},
    )
    runtime = _runtime(
        key="validation/synthetic_val_01/000",
        candidate=0,
        h0=np.asarray([1.0, 0.0]),
        candidate_lower=1.0,
        block_size=1,
    )
    results, _ = search_tree_batch(
        tree=tree,
        runtime_tokens=(runtime,),
        folded_row_reader=lambda start, stop: rows[start:stop],
        tensor_offset=0,
        encoded_row_bytes=16,
    )
    assert results[0].survivor_count == 1


def test_cli_has_no_test_split_selector() -> None:
    with pytest.raises(SystemExit):
        _parser().parse_args(
            [
                "--work-dir",
                "work",
                "--source-dir",
                "source",
                "--model",
                "model.gguf",
                "--split",
                "test",
            ]
        )
