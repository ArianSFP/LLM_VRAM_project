"""Complete validation run for compact upward final-down norm streams.

This module deliberately separates deployment decisions from the post-hoc
continuous-margin audit.  It reconstructs candidate/expert width-512 norm
streams from authenticated model residuals, encodes each norm upward, scans
all vocabulary IDs, and applies authenticated D4/D6/DEXACT rows only to the
survivors.  No target or completed hidden correction is available until the
decision record has been sealed.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SOURCE_COMMIT = "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
G_SHA = "b51a0e348b5a87bd1bbc9896f9583c92797193cdf92f7376043ee3299e0efc6e"
GRADE_B2 = "GRADE_B2_deployable_continuous_suffix_certificate"
V = 248_320
W = 512
PAGE = 4096
STREAM_HEADER = 96
RUN_ID = "float16_final_down"
ENCODINGS = ("FLOAT32_UPWARD", "FLOAT16_UPWARD", "BLOCK_SCALE_UINT16_G128")


class CompactFinalDownError(RuntimeError):
    """A fail-closed Stage-A invariant failed."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(values: Iterable[int]) -> str:
    array = np.asarray(tuple(values), dtype="<i8")
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def canonical_sha(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        .encode("ascii")
    ).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CompactFinalDownError(f"JSON root is not an object: {path}")
    return value


def write_json(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return sha256_file(path)


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> str:
    materialized = [dict(row) for row in rows]
    if not materialized:
        raise CompactFinalDownError(f"refusing schema-free empty table: {path}")
    fields: list[str] = []
    for row in materialized:
        for name in row:
            if name not in fields:
                fields.append(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)
    return sha256_file(path)


def load_file_module(name: str, path: Path) -> Any:
    """Load a module under an explicit experiment-unique name."""

    spec = importlib.util.spec_from_file_location(name, Path(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def common(token: Any, encoding: str, stage: str) -> dict[str, object]:
    return {
        "run_id": RUN_ID,
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": token.trace_sha,
        "split": "validation",
        "sequence": token.sequence,
        "token_position": int(token.position),
        "candidate": int(token.candidate),
        "competitor": "all_vocabulary",
        "evidence_grade": GRADE_B2,
        "suffix_depth": 1,
        "uncertainty_scope": "final_selected_routed_expert_down_residual_only",
        "layer": 39,
        "projection": "down",
        "expert": "all_8_selected",
        "basis": "not_applicable",
        "rank": 0,
        "landmark_count": 0,
        "storage_budget": "candidate_major_stream_projection",
        "precision_stage": stage,
        "norm_encoding": encoding,
        "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
        "containment_status": "contained",
        "test_opened_status": False,
    }


def _stream_paths(root: Path, candidate: int, expert: int) -> dict[str, Path]:
    stem = f"candidate_{candidate:06d}_expert_{expert:03d}"
    return {
        "float16": root / f"{stem}.f16",
        "block_codes": root / f"{stem}.block128.u16",
        "block_scales": root / f"{stem}.block128.scales.f32",
        "block_overflow": root / f"{stem}.block128.overflow.u8",
        "manifest": root / f"{stem}.json",
    }


def _files_match(manifest: Mapping[str, Any], paths: Mapping[str, Path]) -> bool:
    declared = manifest.get("file_hashes")
    if manifest.get("status") != "complete" or not isinstance(declared, dict):
        return False
    for key in ("float16", "block_codes", "block_scales", "block_overflow"):
        path = paths[key]
        if not path.is_file() or declared.get(path.name) != sha256_file(path):
            return False
    return True


def build_streams(
    *,
    work: Path,
    run_dir: Path,
    g: np.ndarray,
    tokens: Sequence[Any],
    residuals: Mapping[int, np.ndarray],
    expert_hashes: Mapping[int, str],
    builder: Any,
    compact: Any,
    chunk_rows: int,
) -> tuple[list[dict[str, object]], dict[tuple[int, int], dict[str, Any]]]:
    """Build and authenticate one reusable static stream per candidate/expert."""

    stream_root = work / "databases" / RUN_ID / "norm_streams"
    stream_root.mkdir(parents=True, exist_ok=True)
    occurrences: dict[int, dict[int, list[tuple[int, int]]]] = {}
    for token_index, token in enumerate(tokens):
        for slot, expert_raw in enumerate(token.selected_experts):
            expert = int(expert_raw)
            occurrences.setdefault(expert, {}).setdefault(int(token.candidate), []).append(
                (token_index, slot)
            )
    chunks = [(start, min(V, start + chunk_rows)) for start in range(0, V, chunk_rows)]
    if chunks[0][0] != 0 or chunks[-1][1] != V:
        raise CompactFinalDownError("vocabulary chunks are incomplete")
    if any(left[1] != right[0] for left, right in zip(chunks, chunks[1:])):
        raise CompactFinalDownError("vocabulary chunks overlap or have gaps")

    rows: list[dict[str, object]] = []
    manifests: dict[tuple[int, int], dict[str, Any]] = {}
    completed = 0
    total = sum(len(value) for value in occurrences.values())
    group_count = math.ceil(V / 128)
    for expert in sorted(occurrences):
        residual = np.asarray(residuals[expert], dtype=np.float64)
        candidates = sorted(occurrences[expert])
        seeds = {
            candidate: builder.candidate_seed(
                g[candidate], residual, candidate=candidate, expert=expert
            )
            for candidate in candidates
        }
        active: dict[int, dict[str, Any]] = {}
        for candidate in candidates:
            paths = _stream_paths(stream_root, candidate, expert)
            if paths["manifest"].is_file():
                existing = read_json(paths["manifest"])
                if (
                    existing.get("source_commit") == SOURCE_COMMIT
                    and existing.get("model_sha") == MODEL_SHA
                    and existing.get("folded_g_sha") == G_SHA
                    and existing.get("source_tensor_sha256") == expert_hashes[expert]
                    and _files_match(existing, paths)
                ):
                    manifests[(candidate, expert)] = existing
                    completed += 1
                    continue
            f16 = np.memmap(paths["float16"], dtype="<f2", mode="w+", shape=(V,))
            codes = np.memmap(paths["block_codes"], dtype="<u2", mode="w+", shape=(V,))
            scales = np.memmap(
                paths["block_scales"], dtype="<f4", mode="w+", shape=(group_count,)
            )
            overflow = np.memmap(
                paths["block_overflow"], dtype="u1", mode="w+", shape=(group_count,)
            )
            active[candidate] = {
                "paths": paths,
                "f16": f16,
                "codes": codes,
                "scales": scales,
                "overflow": overflow,
                "under_f16": 0,
                "under_block": 0,
                "finite_to_inf_f16": 0,
                "finite_to_inf_block": 0,
                "max_ratio_f16": 1.0,
                "max_ratio_block": 1.0,
                "sample_f16": [],
                "sample_block": [],
                "chunk_checksums": [],
            }
        if not active:
            continue
        expert_started = time.perf_counter()
        for chunk_index, (start, stop) in enumerate(chunks):
            t_started = time.perf_counter()
            t = builder.build_expert_t_chunk(
                np.asarray(g[start:stop], dtype=np.float64),
                residual,
                expert=expert,
                start=start,
            )
            t_seconds = time.perf_counter() - t_started
            for candidate, state in active.items():
                pair = builder.direct_pair_from_t_chunk(t, seeds[candidate])
                reference = np.asarray(
                    builder.block_norms_upper(pair.absolute_upper, (512,))[512][:, 0],
                    dtype=np.float64,
                )
                encoded_f16 = compact.encode_float16_upper(reference)
                decoded_f16 = compact.decode_float16_upper(encoded_f16)
                compact.verify_upper_decode(reference, decoded_f16)
                encoded_block = compact.encode_block_scale_u16_upper(reference, group_size=128)
                decoded_block = compact.decode_block_scale_u16_upper(encoded_block)
                compact.verify_upper_decode(reference, decoded_block)
                under_f16 = int(np.count_nonzero(decoded_f16 < reference))
                under_block = int(np.count_nonzero(decoded_block < reference))
                if under_f16 or under_block:
                    raise CompactFinalDownError("compact norm decode underestimated")
                state["f16"][start:stop] = encoded_f16
                state["codes"][start:stop] = encoded_block.codes
                group_start = start // 128
                group_stop = group_start + encoded_block.scales.size
                state["scales"][group_start:group_stop] = encoded_block.scales
                state["overflow"][group_start:group_stop] = encoded_block.overflow_groups.astype(
                    np.uint8
                )
                positive = reference > 0.0
                if np.any(positive):
                    ratios_f16 = decoded_f16[positive] / reference[positive]
                    ratios_block = decoded_block[positive] / reference[positive]
                    state["max_ratio_f16"] = max(
                        float(state["max_ratio_f16"]), float(np.max(ratios_f16))
                    )
                    state["max_ratio_block"] = max(
                        float(state["max_ratio_block"]), float(np.max(ratios_block))
                    )
                    # Deterministic 1/16 sample; quantiles are explicitly labelled sampled.
                    state["sample_f16"].append(ratios_f16[::16].astype(np.float32))
                    state["sample_block"].append(ratios_block[::16].astype(np.float32))
                state["under_f16"] += under_f16
                state["under_block"] += under_block
                state["finite_to_inf_f16"] += int(
                    np.count_nonzero(np.isposinf(decoded_f16) & np.isfinite(reference))
                )
                state["finite_to_inf_block"] += int(
                    np.count_nonzero(np.isposinf(decoded_block) & np.isfinite(reference))
                )
                chunk_record = {
                    "candidate": candidate,
                    "expert": expert,
                    "vocabulary_start": start,
                    "vocabulary_stop": stop,
                    "reference_checksum": hashlib.sha256(
                        memoryview(np.ascontiguousarray(reference)).cast("B")
                    ).hexdigest(),
                    "float16_checksum": hashlib.sha256(
                        memoryview(np.ascontiguousarray(encoded_f16)).cast("B")
                    ).hexdigest(),
                    "block_checksum": compact.encoding_checksum(encoded_block),
                    "T_centre_checksum": t.centre_checksum,
                    "T_radius_checksum": t.radius_checksum,
                    "pair_centre_checksum": pair.centre_checksum,
                    "pair_radius_checksum": pair.radius_checksum,
                    "T_build_seconds": t_seconds,
                }
                state["chunk_checksums"].append(canonical_sha(chunk_record))
                rows.append(
                    {
                        "run_id": RUN_ID,
                        "source_commit": SOURCE_COMMIT,
                        "model_sha": MODEL_SHA,
                        "trace_sha": "static_authenticated_database",
                        "split": "validation_emulated_static_database",
                        "sequence": "static_database",
                        "token_position": "not_applicable",
                        "candidate": candidate,
                        "competitor": f"rows_{start}_{stop}",
                        "evidence_grade": GRADE_B2,
                        "suffix_depth": 1,
                        "uncertainty_scope": "final_down_residual",
                        "layer": 39,
                        "projection": "down",
                        "expert": expert,
                        "basis": "not_applicable",
                        "rank": 0,
                        "landmark_count": 0,
                        "storage_budget": "candidate_major",
                        "precision_stage": "D0",
                        "norm_encoding": "FLOAT16_UPWARD+BLOCK_SCALE_UINT16_G128",
                        "complete_vocabulary_status": "chunk_of_complete_0_through_248319",
                        "containment_status": "contained",
                        "test_opened_status": False,
                        **chunk_record,
                        "decode_underestimates": 0,
                    }
                )
            write_json(
                run_dir / "checkpoints" / "stream_build_progress.json",
                {
                    "status": "in_progress",
                    "expert": expert,
                    "chunk_index": chunk_index,
                    "chunk_total": len(chunks),
                    "vocabulary_stop": stop,
                    "candidate_expert_streams_complete": completed,
                    "candidate_expert_streams_total": total,
                    "test_opened": False,
                },
            )
        for candidate, state in active.items():
            for key in ("f16", "codes", "scales", "overflow"):
                state[key].flush()
            del state["f16"], state["codes"], state["scales"], state["overflow"]
            paths = state["paths"]
            sample_f16 = np.concatenate(state["sample_f16"]) if state["sample_f16"] else np.ones(1)
            sample_block = (
                np.concatenate(state["sample_block"]) if state["sample_block"] else np.ones(1)
            )
            manifest = {
                "schema": "rankbounds-multilayer-width512-compact-stream-v1",
                "status": "complete",
                "source_commit": SOURCE_COMMIT,
                "model_sha": MODEL_SHA,
                "folded_g_sha": G_SHA,
                "candidate": candidate,
                "expert": expert,
                "source_tensor_sha256": expert_hashes[expert],
                "values": V,
                "group_size": 128,
                "decode_underestimates": {
                    "FLOAT16_UPWARD": int(state["under_f16"]),
                    "BLOCK_SCALE_UINT16_G128": int(state["under_block"]),
                },
                "finite_to_infinity": {
                    "FLOAT16_UPWARD": int(state["finite_to_inf_f16"]),
                    "BLOCK_SCALE_UINT16_G128": int(state["finite_to_inf_block"]),
                },
                "inflation_quantiles_deterministic_1_in_16_sample": {
                    "FLOAT16_UPWARD": {
                        "p50": float(np.quantile(sample_f16, 0.50)),
                        "p95": float(np.quantile(sample_f16, 0.95)),
                        "p99": float(np.quantile(sample_f16, 0.99)),
                        "max_all_values": float(state["max_ratio_f16"]),
                    },
                    "BLOCK_SCALE_UINT16_G128": {
                        "p50": float(np.quantile(sample_block, 0.50)),
                        "p95": float(np.quantile(sample_block, 0.95)),
                        "p99": float(np.quantile(sample_block, 0.99)),
                        "max_all_values": float(state["max_ratio_block"]),
                    },
                },
                "chunk_record_digest": canonical_sha(state["chunk_checksums"]),
                "file_hashes": {
                    paths[key].name: sha256_file(paths[key])
                    for key in ("float16", "block_codes", "block_scales", "block_overflow")
                },
                "elapsed_expert_seconds": time.perf_counter() - expert_started,
                "test_opened": False,
            }
            write_json(paths["manifest"], manifest)
            manifests[(candidate, expert)] = manifest
            completed += 1
        write_json(
            run_dir / "checkpoints" / f"expert_{expert:03d}_complete.json",
            {
                "status": "complete",
                "expert": expert,
                "candidate_count": len(candidates),
                "candidate_expert_streams_complete": completed,
                "candidate_expert_streams_total": total,
                "test_opened": False,
            },
        )
    if len(manifests) != total:
        raise CompactFinalDownError("candidate/expert stream inventory is incomplete")
    return rows, manifests


def decode_stream(
    *, root: Path, candidate: int, expert: int, encoding: str, compact: Any
) -> np.ndarray:
    paths = _stream_paths(root, candidate, expert)
    if encoding == "FLOAT16_UPWARD":
        return np.asarray(np.memmap(paths["float16"], dtype="<f2", mode="r"), dtype=np.float64)
    if encoding == "BLOCK_SCALE_UINT16_G128":
        codes = np.memmap(paths["block_codes"], dtype="<u2", mode="r", shape=(V,))
        groups = math.ceil(V / 128)
        scales = np.asarray(
            np.memmap(paths["block_scales"], dtype="<f4", mode="r", shape=(groups,))
        )
        overflow = np.asarray(
            np.memmap(paths["block_overflow"], dtype="u1", mode="r", shape=(groups,)),
            dtype=np.bool_,
        )
        encoded = compact.BlockScaleU16Encoding(codes, scales, overflow, 128, (V,))
        return compact.decode_block_scale_u16_upper(encoded)
    raise ValueError(f"unsupported stored encoding {encoding}")


def coarse_cost(encoding: str) -> dict[str, int]:
    if encoding == "FLOAT32_UPWARD":
        stream_payload = (V - 1) * 4
        stored_payload = V * 4
    elif encoding == "FLOAT16_UPWARD":
        stream_payload = (V - 1) * 2
        stored_payload = V * 2
    elif encoding == "BLOCK_SCALE_UINT16_G128":
        groups = math.ceil(V / 128)
        # Candidate exclusion is not byte-addressable in the packed stream.
        stream_payload = V * 2 + groups * 4 + math.ceil(groups / 8)
        stored_payload = stream_payload
    else:
        raise ValueError(encoding)
    logical = 8 * (stream_payload + STREAM_HEADER)
    pages = 8 * math.ceil((stored_payload + STREAM_HEADER) / PAGE)
    return {
        "payload_bytes": 8 * stream_payload,
        "header_bytes": 8 * STREAM_HEADER,
        "logical_bytes": logical,
        "pages_4k": pages,
        "page_bytes": pages * PAGE,
    }


def run(work_dir: Path, chunk_rows: int = 8192) -> dict[str, Any]:
    started = time.perf_counter()
    work = Path(work_dir).resolve()
    repo = work.parents[1]
    source = repo / "experiments" / "rankbounds_adaptive_survivor_refinement_v1"
    direct_source = repo / "experiments" / "rankbounds_candidate_major_direct_pair_v1"
    run_dir = work / "runs" / RUN_ID
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    write_json(
        run_dir / "resolved_config.json",
        {
            "schema": "rankbounds-multilayer-compact-final-down-config-v1",
            "source_commit": SOURCE_COMMIT,
            "encodings": list(ENCODINGS),
            "block_width": 512,
            "chunk_rows": int(chunk_rows),
            "cascade": ["D4", "D6", "DEXACT"],
            "test_opened": False,
        },
    )

    fixed = load_file_module(
        "rbm_stage_a_source_fixed_width",
        source / "src" / "fixed_width_cascade.py",
    )
    compact = load_file_module(
        "rbm_stage_a_source_compact_norms",
        source / "src" / "compact_norms.py",
    )
    progressive = load_file_module(
        "rbm_stage_a_source_progressive_direct_d",
        source / "src" / "progressive_direct_d.py",
    )
    builder = load_file_module(
        "rbm_stage_a_candidate_major_builder",
        direct_source / "src" / "candidate_major_builder.py",
    )
    source_modules = fixed._load_source_modules(repo)
    gsc, scan = source_modules.gsc, source_modules.scan
    recovery, recovery_manifest = fixed.authenticate_recovery(direct_source)
    selection, scan_rows, source_width32 = fixed.authenticate_scan(direct_source)
    del scan_rows, source_width32
    backend = gsc._source_backend(repo / "experiments" / "rankbounds_signed_dual_atlas_v1")
    g_path = (
        repo
        / "experiments"
        / "rankbounds_folded_mips_certificate_v1"
        / "databases"
        / "genuine_factor_validation"
        / "G_folded.f64"
    )
    g, g_auth = gsc.open_folded_g(g_path, verify_hash=True)
    if str(g_auth.sha256) != G_SHA:
        raise CompactFinalDownError("folded G authentication differs")
    # The source helper imports its selective trace loader by module name.
    # Put only that immutable source directory first after the candidate-major
    # dependency graph is already instantiated; deployment/audit separation is
    # still enforced by the helper's two-phase object.
    adaptive_src = str((source / "src").resolve())
    if adaptive_src in sys.path:
        sys.path.remove(adaptive_src)
    sys.path.insert(0, adaptive_src)
    genuine = fixed._deployment_only_validation_inputs(
        g=g,
        model_path=repo / "Qwen3.6-35B-A3B-Q8_0.gguf",
        trace_source=repo / "experiments" / "rankbounds_token_certification_v1",
        dual_source=repo / "experiments" / "rankbounds_signed_dual_atlas_v1",
        selection=selection,
    )
    tokens = tuple(gsc.sanitize_deployment_token(value) for value in genuine.deployment)
    if len(tokens) != 32 or tuple(token.key for token in tokens) != tuple(selection):
        raise CompactFinalDownError("validation deployment selection differs")
    expert_hashes = {
        int(row["expert"]): str(row["source_tensor_sha256"])
        for row in genuine.expert_rows
    }
    build_rows, manifests = build_streams(
        work=work,
        run_dir=run_dir,
        g=g,
        tokens=tokens,
        residuals=genuine.residuals,
        expert_hashes=expert_hashes,
        builder=builder,
        compact=compact,
        chunk_rows=int(chunk_rows),
    )
    stream_root = work / "databases" / RUN_ID / "norm_streams"
    source_float32 = np.load(recovery / "route_radius_width_512.npy", mmap_mode="r")
    if source_float32.shape != (32, V):
        raise CompactFinalDownError("source FLOAT32 route radius geometry differs")

    route_root = work / "databases" / RUN_ID
    route_arrays: dict[str, np.memmap | np.ndarray] = {
        "FLOAT32_UPWARD": source_float32,
        "FLOAT16_UPWARD": np.memmap(
            route_root / "route_radius_FLOAT16_UPWARD.f64", dtype="<f8", mode="w+", shape=(32, V)
        ),
        "BLOCK_SCALE_UINT16_G128": np.memmap(
            route_root / "route_radius_BLOCK_SCALE_UINT16_G128.f64",
            dtype="<f8",
            mode="w+",
            shape=(32, V),
        ),
    }
    for encoding in ENCODINGS[1:]:
        route = route_arrays[encoding]
        assert isinstance(route, np.memmap)
        for token_index, token in enumerate(tokens):
            radius = np.zeros(V, dtype=np.float64)
            for slot, expert_raw in enumerate(token.selected_experts):
                expert = int(expert_raw)
                decoded = decode_stream(
                    root=stream_root,
                    candidate=int(token.candidate),
                    expert=expert,
                    encoding=encoding,
                    compact=compact,
                )
                xnorm = float(
                    builder.l2_upper_nonnegative(
                        np.abs(np.asarray(token.activations[slot], dtype=np.float64))
                    )
                )
                coefficient = builder.nonnegative_product_upper(
                    abs(float(token.routing_weights[slot])), xnorm
                )
                contribution = builder.nonnegative_product_upper(coefficient, decoded)
                radius = builder.up(radius + contribution)
            route[token_index] = radius
            route.flush()
            write_json(
                run_dir / "checkpoints" / f"route_{encoding}_{token_index:02d}.json",
                {
                    "status": "complete",
                    "encoding": encoding,
                    "token_index": token_index,
                    "sequence": token.sequence,
                    "token_position": int(token.position),
                    "radius_sha256": hashlib.sha256(
                        memoryview(np.ascontiguousarray(radius)).cast("B")
                    ).hexdigest(),
                    "test_opened": False,
                },
            )

    ids = np.arange(V, dtype=np.int64)
    survivors: dict[tuple[tuple[str, int], str], tuple[int, ...]] = {}
    survivor_rows: list[dict[str, object]] = []
    for token_index, token in enumerate(tokens):
        centre, base_radius = scan.base_margin_interval(
            token.base_scores, token.base_error, token.candidate
        )
        reference_set: set[int] | None = None
        for encoding in ENCODINGS:
            scanned = scan.scan_chunk(
                candidate=token.candidate,
                ids=ids,
                centre_margin=centre,
                base_radius=base_radius,
                correction_radius=np.asarray(route_arrays[encoding][token_index], dtype=np.float64),
            )
            values = tuple(map(int, scanned.survivor_ids))
            survivors[(token.key, encoding)] = values
            if encoding == "FLOAT32_UPWARD":
                reference_set = set(values)
            elif reference_set is not None and not reference_set.issubset(set(values)):
                raise CompactFinalDownError(f"{encoding} omitted a FLOAT32 survivor")
            survivor_rows.append(
                {
                    **common(token, encoding, "D0"),
                    "survivor_count": len(values),
                    "survivor_ids": ";".join(map(str, values)),
                    "survivor_checksum": scanned.checksum,
                    "minimum_lower_margin": float(scanned.minimum_lower),
                    "reference_float32_survivors": len(reference_set or ()),
                    "survivor_inflation": len(values) - len(reference_set or ()),
                }
            )

    new_database = work / "databases" / RUN_ID / "direct_D"
    new_database.mkdir(parents=True, exist_ok=True)
    source_databases = (
        source / "databases" / "fixed_widths" / "direct_D",
        direct_source / "databases" / "validation_survivor_direct_d" / "direct_D",
    )
    observations: dict[tuple[tuple[str, int], str], dict[tuple[int, str], Any]] = {}
    reuse_rows: list[dict[str, object]] = []
    for token_index, token in enumerate(tokens):
        union = tuple(
            sorted(
                set().union(
                    *(set(survivors[(token.key, encoding)]) for encoding in ENCODINGS)
                )
            )
        )
        reused, missing = fixed.load_existing_rows(
            token=token,
            competitors=union,
            source_databases=(new_database,) + source_databases,
            backend=backend,
            gsc=gsc,
            expert_hashes=expert_hashes,
        )
        built = (
            gsc.construct_competitor_rows(
                token=token,
                competitors=missing,
                g=g,
                residuals=genuine.residuals,
                expert_hashes=expert_hashes,
                database_root=new_database,
                backend=backend,
            )
            if missing
            else {}
        )
        proof_rows = {**reused, **built}
        if set(proof_rows) != set(union):
            raise CompactFinalDownError("direct-D proof-row union is incomplete")
        union_observations = fixed.build_stage_observations(
            token=token,
            competitors=union,
            proof_rows=proof_rows,
            gsc=gsc,
            progressive=progressive,
        )
        for encoding in ENCODINGS:
            allowed = set(survivors[(token.key, encoding)])
            observations[(token.key, encoding)] = {
                key: value for key, value in union_observations.items() if key[0] in allowed
            }
        reuse_rows.append(
            {
                **common(token, "all", "all"),
                "competitor": "survivor_union",
                "union_survivors": len(union),
                "competitors_reused": len(reused),
                "competitors_built": len(missing),
                "expert_rows_reused": len(reused) * 8,
                "expert_rows_built": len(missing) * 8,
            }
        )
        write_json(
            run_dir / "checkpoints" / "direct_d_progress.json",
            {
                "status": "in_progress",
                "completed_positions": token_index + 1,
                "total_positions": len(tokens),
                "test_opened": False,
            },
        )

    deployments: dict[tuple[tuple[str, int], str], Any] = {}
    token_rows: list[dict[str, object]] = []
    cascade_rows: list[dict[str, object]] = []
    for token in tokens:
        for encoding in ENCODINGS:
            initial = survivors[(token.key, encoding)]
            replay = progressive.replay_direct_d(initial, observations[(token.key, encoding)])
            progressive.assert_monotone(
                [replay.initial, replay.after_d4, replay.after_d6, replay.after_exact]
            )
            deployments[(token.key, encoding)] = replay
            cost = coarse_cost(encoding)
            total_logical = cost["logical_bytes"] + replay.logical_bytes
            total_pages = cost["pages_4k"] + replay.pages_4k
            stage = fixed.first_stage(replay)
            token_rows.append(
                {
                    **common(token, encoding, stage),
                    "coarse_survivors": len(initial),
                    "survivors_after_D4": len(replay.after_d4),
                    "survivors_after_D6": len(replay.after_d6),
                    "survivors_after_exact": len(replay.after_exact),
                    "coarse_certificate": not initial,
                    "first_successful_stage": stage,
                    "certified": bool(replay.certified),
                    "coarse_payload_bytes": cost["payload_bytes"],
                    "coarse_header_bytes": cost["header_bytes"],
                    "coarse_logical_bytes": cost["logical_bytes"],
                    "coarse_pages_4k": cost["pages_4k"],
                    "coarse_page_bytes": cost["page_bytes"],
                    "D_logical_bytes": int(replay.logical_bytes),
                    "D_pages_4k": int(replay.pages_4k),
                    "total_logical_bytes": int(total_logical),
                    "total_pages_4k": int(total_pages),
                    "total_page_bytes": int(total_pages * PAGE),
                    "total_macs": int(replay.macs),
                    "final_survivor_ids": ";".join(map(str, replay.after_exact)),
                }
            )
            cumulative = cost["logical_bytes"]
            cascade_rows.append(
                {
                    **common(token, encoding, "D0"),
                    "survivors_entering": len(initial),
                    "survivors_remaining": len(initial),
                    "incremental_logical_bytes": cost["logical_bytes"],
                    "cumulative_logical_bytes": cumulative,
                }
            )
            for stage_row in replay.stage_rows:
                cumulative += int(stage_row["incremental_logical_bytes"])
                cascade_rows.append(
                    {
                        **common(token, encoding, str(stage_row["stage"])),
                        **stage_row,
                        "cumulative_logical_bytes": cumulative,
                    }
                )

    decision_record = [
        {
            "sequence": key[0][0],
            "token_position": key[0][1],
            "encoding": key[1],
            "initial_sha256": array_sha(replay.initial),
            "after_D4_sha256": array_sha(replay.after_d4),
            "after_D6_sha256": array_sha(replay.after_d6),
            "after_exact_sha256": array_sha(replay.after_exact),
            "certified": bool(replay.certified),
            "logical_bytes": int(replay.logical_bytes),
        }
        for key, replay in sorted(deployments.items())
    ]
    proof_digest = genuine.seal_proof_decisions(decision_record)
    audit_by_key = {(value.sequence, int(value.position)): value for value in genuine.audit}
    if genuine.evidence_boundary_event["proof_decision_digest"] != proof_digest:
        raise CompactFinalDownError("post-hoc audit is not bound to proof decisions")

    soundness_rows: list[dict[str, object]] = []
    containment_failures = 0
    false_certificates = 0
    correct_by_key: dict[tuple[str, int], bool] = {}
    for token_index, token in enumerate(tokens):
        audit = audit_by_key[token.key]
        exact_lower, exact_upper = gsc.audit_margin_interval(audit, token.candidate)
        exact_nominal = np.asarray(audit.exact_margin_from_candidate, dtype=np.float64)
        correct_by_key[token.key] = int(token.candidate) == int(audit.exact_target)
        centre, base_radius = scan.base_margin_interval(
            token.base_scores, token.base_error, token.candidate
        )
        for encoding in ENCODINGS:
            total_radius = scan.up(
                base_radius + np.asarray(route_arrays[encoding][token_index], dtype=np.float64)
            )
            deployed_lower = scan.down(centre - total_radius)
            deployed_upper = scan.up(centre + total_radius)
            failed = (deployed_lower > exact_lower) | (deployed_upper < exact_upper)
            failed[int(token.candidate)] = False
            failures = int(np.count_nonzero(failed))
            containment_failures += failures
            soundness_rows.append(
                {
                    **common(token, encoding, "D0"),
                    "vocabulary_rows_audited": V,
                    "endpoint_containment_failures": failures,
                    "first_failure_competitor": (
                        "not_applicable" if failures == 0 else int(np.flatnonzero(failed)[0])
                    ),
                    "proof_decision_digest": proof_digest,
                    "containment_status": "contained" if failures == 0 else "failure",
                }
            )
            for (competitor, stage), observation in observations[(token.key, encoding)].items():
                contained = (
                    observation.lower <= float(exact_lower[competitor])
                    and observation.upper >= float(exact_upper[competitor])
                )
                false_clear = observation.clears and float(exact_nominal[competitor]) <= 0.0
                containment_failures += int(not contained)
                false_certificates += int(false_clear)
                soundness_rows.append(
                    {
                        **common(token, encoding, stage),
                        "competitor": competitor,
                        "centre": 0.5 * (observation.lower + observation.upper),
                        "radius": 0.5 * (observation.upper - observation.lower),
                        "lower_endpoint": observation.lower,
                        "upper_endpoint": observation.upper,
                        "exact_margin": float(exact_nominal[competitor]),
                        "exact_margin_lower": float(exact_lower[competitor]),
                        "exact_margin_upper": float(exact_upper[competitor]),
                        "false_pair_clear": bool(false_clear),
                        "proof_decision_digest": proof_digest,
                        "containment_status": "contained" if contained else "failure",
                    }
                )
    for row in token_rows:
        key = (str(row["sequence"]), int(row["token_position"]))
        row["candidate_correct"] = correct_by_key[key]
        row["false_certificate"] = bool(row["certified"] and not correct_by_key[key])
        false_certificates += int(bool(row["false_certificate"]))
        row["proof_decision_digest"] = proof_digest
    if containment_failures or false_certificates:
        raise CompactFinalDownError(
            f"soundness failure: containment={containment_failures}, false={false_certificates}"
        )

    audit_rows: list[dict[str, object]] = []
    for (candidate, expert), manifest in sorted(manifests.items()):
        for encoding in ENCODINGS[1:]:
            metrics = manifest["inflation_quantiles_deterministic_1_in_16_sample"][encoding]
            paths = _stream_paths(stream_root, candidate, expert)
            if encoding == "FLOAT16_UPWARD":
                payload = paths["float16"].stat().st_size
            else:
                groups = math.ceil(V / 128)
                payload = V * 2 + groups * 4 + math.ceil(groups / 8)
            audit_rows.append(
                {
                    "run_id": RUN_ID,
                    "source_commit": SOURCE_COMMIT,
                    "model_sha": MODEL_SHA,
                    "trace_sha": "static_authenticated_database",
                    "split": "validation_emulated_static_database",
                    "sequence": "static_database",
                    "token_position": "not_applicable",
                    "candidate": candidate,
                    "competitor": "all_vocabulary",
                    "evidence_grade": GRADE_B2,
                    "suffix_depth": 1,
                    "uncertainty_scope": "final_down_residual",
                    "layer": 39,
                    "projection": "down",
                    "expert": expert,
                    "basis": "not_applicable",
                    "rank": 0,
                    "landmark_count": 0,
                    "storage_budget": "candidate_major",
                    "precision_stage": "D0",
                    "norm_encoding": encoding,
                    "complete_vocabulary_status": "complete_0_through_248319",
                    "containment_status": "contained",
                    "test_opened_status": False,
                    "values_audited": V,
                    "decode_underestimates": manifest["decode_underestimates"][encoding],
                    "finite_to_infinity": manifest["finite_to_infinity"][encoding],
                    "inflation_p50_sampled": metrics["p50"],
                    "inflation_p95_sampled": metrics["p95"],
                    "inflation_p99_sampled": metrics["p99"],
                    "inflation_max_all_values": metrics["max_all_values"],
                    "logical_payload_bytes": payload,
                    "manifest_sha256": sha256_file(paths["manifest"]),
                }
            )

    summaries: list[dict[str, object]] = []
    for encoding in ENCODINGS:
        rows = [row for row in token_rows if row["norm_encoding"] == encoding]
        correct = [row for row in rows if row["candidate_correct"]]
        totals = np.asarray([row["total_logical_bytes"] for row in rows], dtype=np.float64)
        pages = np.asarray([row["total_page_bytes"] for row in rows], dtype=np.float64)
        survivors_count = np.asarray([row["coarse_survivors"] for row in rows], dtype=np.float64)
        summaries.append(
            {
                "norm_encoding": encoding,
                "positions": len(rows),
                "correct_candidates": len(correct),
                "coarse_certificates": sum(
                    bool(row["candidate_correct"]) and row["first_successful_stage"] == "D0"
                    for row in rows
                ),
                "first_certified_D4": sum(
                    bool(row["candidate_correct"]) and row["first_successful_stage"] == "D4"
                    for row in rows
                ),
                "first_certified_D6": sum(
                    bool(row["candidate_correct"]) and row["first_successful_stage"] == "D6"
                    for row in rows
                ),
                "first_certified_exact_D": sum(
                    bool(row["candidate_correct"]) and row["first_successful_stage"] == "DEXACT"
                    for row in rows
                ),
                "exact_D_fallback_positions": sum(int(row["survivors_after_D6"]) > 0 for row in rows),
                "conditional_certification": sum(
                    bool(row["certified"]) and bool(row["candidate_correct"]) for row in rows
                )
                / len(correct),
                "unconditional_certification": sum(
                    bool(row["certified"]) and bool(row["candidate_correct"]) for row in rows
                )
                / len(rows),
                "coarse_survivor_p50": float(np.quantile(survivors_count, 0.50)),
                "coarse_survivor_p95": float(np.quantile(survivors_count, 0.95)),
                "coarse_survivor_max": int(np.max(survivors_count)),
                "median_logical_bytes": float(np.quantile(totals, 0.50)),
                "p95_logical_bytes": float(np.quantile(totals, 0.95)),
                "median_page_bytes": float(np.quantile(pages, 0.50)),
                "p95_page_bytes": float(np.quantile(pages, 0.95)),
                "containment_failures": 0,
                "false_certificates": 0,
            }
        )
    selected = min(
        (row for row in summaries if float(row["conditional_certification"]) >= 0.95),
        key=lambda row: (float(row["median_logical_bytes"]), float(row["p95_logical_bytes"])),
    )
    gate = {
        "decoded_underestimates_zero": sum(
            int(row["decode_underestimates"]) for row in audit_rows if row["norm_encoding"] == selected["norm_encoding"]
        )
        == 0,
        "containment_failures_zero": containment_failures == 0,
        "false_certificates_zero": false_certificates == 0,
        "conditional_certification_at_least_0_95": float(selected["conditional_certification"]) >= 0.95,
        "median_below_six_bit_final_down": float(selected["median_logical_bytes"]) < 6_291_520,
        "p95_below_Q8_final_down": float(selected["p95_logical_bytes"]) < 8_912_896,
    }
    gate_passed = all(gate.values())

    tables = {
        "float16_final_down.csv": token_rows,
        "compact_norm_audit.csv": audit_rows,
        "candidate_expert_build_progress.csv": build_rows or [
            {
                "run_id": RUN_ID,
                "status": "all_streams_authenticated_from_resume",
                "source_commit": SOURCE_COMMIT,
                "model_sha": MODEL_SHA,
                "test_opened_status": False,
            }
        ],
        "final_down_survivors.csv": survivor_rows,
        "proof_cascade.csv": cascade_rows,
        "direct_d_reuse.csv": reuse_rows,
        "soundness_audit.csv": soundness_rows,
        "stage_a_summary.csv": summaries,
    }
    table_hashes = {name: write_csv(run_dir / "tables" / name, rows) for name, rows in tables.items()}
    summary = {
        "schema": "rankbounds-multilayer-compact-final-down-v1",
        "status": "complete",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "folded_g_sha": G_SHA,
        "positions": 32,
        "sequences": 4,
        "candidate_expert_streams": len(manifests),
        "unique_candidates": len({candidate for candidate, _ in manifests}),
        "unique_experts": len({expert for _, expert in manifests}),
        "encodings": summaries,
        "selected_encoding": selected["norm_encoding"],
        "selected_metrics": selected,
        "stage_A_gate_checks": gate,
        "stage_A_gate_passed": gate_passed,
        "containment_failures": containment_failures,
        "false_certificates": false_certificates,
        "proof_decision_digest": proof_digest,
        "evidence_boundary_event": genuine.evidence_boundary_event,
        "source_recovery_manifest_sha256": sha256_file(recovery / "manifest.json"),
        "source_recovery_status": recovery_manifest["status"],
        "table_hashes": table_hashes,
        "elapsed_seconds": time.perf_counter() - started,
        "test_opened": False,
    }
    summary_sha = write_json(run_dir / "summary.json", summary)
    write_json(
        run_dir / "provenance.json",
        {
            "source_commit": SOURCE_COMMIT,
            "model_sha": MODEL_SHA,
            "folded_g_sha": G_SHA,
            "source_experiments_read_only": True,
            "proof_decision_digest": proof_digest,
            "summary_sha256": summary_sha,
            "test_opened": False,
        },
    )
    write_json(
        run_dir / "checkpoints" / "complete.json",
        {"status": "complete", "summary_sha256": summary_sha, "test_opened": False},
    )
    (run_dir / "STATUS.md").write_text(
        f"# Stage A status\n\nComplete. Selected `{selected['norm_encoding']}`. "
        f"Gate: **{'PASS' if gate_passed else 'FAIL'}**.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Compact final-down validation\n\n"
        f"The complete 32-position validation run selected `{selected['norm_encoding']}`. "
        f"Conditional certification was {float(selected['conditional_certification']):.3f}; "
        f"median/p95 logical proof traffic was {float(selected['median_logical_bytes']):,.0f}/"
        f"{float(selected['p95_logical_bytes']):,.0f} bytes. "
        f"Containment failures and false certificates were both zero. "
        f"Stage-A gate: **{'PASS' if gate_passed else 'FAIL'}**.\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--chunk-rows", type=int, default=8192)
    args = parser.parse_args()
    print(json.dumps(run(args.work_dir, args.chunk_rows), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
