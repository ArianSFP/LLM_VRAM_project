from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from rankbounds_nvme.out_of_core import (
    AtomicCheckpointManifest,
    GroupKey,
    MemoryGuard,
    ResourceBudgetExceeded,
    ResourceSampler,
    ResourceSnapshot,
    TraceOccurrenceIndex,
    open_q8_projection_group,
    run_out_of_core_evaluation,
)
from rankbounds_nvme.q8_store import Q8Store
from tests import test_gguf_q8 as gguf_fixture


class _SyntheticDataset:
    def __init__(self, manifest_path: Path, shard_paths: list[Path]) -> None:
        manifest_path.write_text("synthetic fixture\n", encoding="utf-8")
        self.manifest = SimpleNamespace(
            path=manifest_path,
            shards=tuple(SimpleNamespace(path=path) for path in shard_paths),
        )

    def iter_shards(self):
        for shard in self.manifest.shards:
            with np.load(shard.path, allow_pickle=False) as archive:
                yield {
                    name: np.asarray(archive[name])
                    for name in archive.files
                }


def _write_shard(
    path: Path,
    *,
    sequence_id: list[str],
    token_position: list[int],
    layer: list[int],
    selected_experts: list[list[int]],
    base_value: float,
) -> None:
    records = len(sequence_id)
    active = len(selected_experts[0])
    hidden, expert_width = 4, 3
    x_gu = (
        np.arange(records * hidden, dtype=np.float32).reshape(records, hidden)
        + base_value
    )
    x_down = (
        np.arange(
            records * active * expert_width,
            dtype=np.float32,
        ).reshape(records, active, expert_width)
        + base_value * 10
    )
    np.savez(
        path,
        sample_id=np.array(
            [f"sample-{item}" for item in sequence_id],
            dtype="<U32",
        ),
        sequence_id=np.array(sequence_id, dtype="<U16"),
        token_position=np.asarray(token_position, dtype=np.int64),
        prompt_domain=np.array(["synthetic"] * records, dtype="<U16"),
        context_length=np.asarray(token_position, dtype=np.int64) + 1,
        layer=np.asarray(layer, dtype=np.int64),
        x_gu=x_gu,
        selected_experts=np.asarray(selected_experts, dtype=np.int32),
        routing_weights=np.full(
            (records, active),
            1.0 / active,
            dtype=np.float32,
        ),
        x_down=x_down,
    )


def _make_dataset(directory: Path) -> _SyntheticDataset:
    shard0 = directory / "sequence-zb.npz"
    shard1 = directory / "sequence-a.npz"
    _write_shard(
        shard0,
        sequence_id=["z", "b"],
        token_position=[2, 1],
        layer=[1, 0],
        selected_experts=[[2, 0], [1, 0]],
        base_value=1.0,
    )
    _write_shard(
        shard1,
        sequence_id=["a", "a"],
        token_position=[3, 1],
        layer=[0, 0],
        selected_experts=[[1, 2], [1, 0]],
        base_value=20.0,
    )
    return _SyntheticDataset(
        directory / "manifest.fixture",
        [shard0, shard1],
    )


class TraceOccurrenceIndexTests(unittest.TestCase):
    def test_order_is_layer_projection_expert_sequence_token(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            index = TraceOccurrenceIndex.build(_make_dataset(root))
            sort_keys = [key.sort_key for key in index.group_keys]
            self.assertEqual(sort_keys, sorted(sort_keys))

            key = GroupKey(0, "gate", 1)
            references = index.references(key)
            self.assertEqual(
                [
                    (item.sequence_id, item.token_position)
                    for item in references
                ],
                [("a", 1), ("a", 3), ("b", 1)],
            )
            # Four records * two selected experts * three projections.
            self.assertEqual(index.occurrence_count, 4 * 2 * 3)

    def test_activation_source_depends_on_projection_and_preserves_dtype(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            index = TraceOccurrenceIndex.build(_make_dataset(root))
            gate = next(
                index.iter_occurrences(GroupKey(0, "gate", 1))
            )
            down = next(
                index.iter_occurrences(GroupKey(0, "down", 1))
            )
            self.assertEqual(gate.activation.dtype, np.dtype("float32"))
            self.assertEqual(gate.activation.shape, (4,))
            self.assertEqual(down.activation.dtype, np.dtype("float32"))
            self.assertEqual(down.activation.shape, (3,))
            self.assertFalse(gate.activation.flags.writeable)
            self.assertFalse(down.activation.flags.writeable)
            # Both references point at the same selected expert occurrence.
            self.assertEqual(gate.reference.sequence_id, "a")
            self.assertEqual(down.reference.sequence_id, "a")
            self.assertNotEqual(
                gate.activation.tolist(),
                down.activation.tolist(),
            )

    def test_saved_index_round_trips_without_activation_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = TraceOccurrenceIndex.build(_make_dataset(root))
            path = root / "trace-index.json"
            original.save(path)
            loaded = TraceOccurrenceIndex.load(path)
            self.assertEqual(loaded.group_keys, original.group_keys)
            self.assertEqual(
                loaded.trace_manifest_sha256,
                original.trace_manifest_sha256,
            )
            for key in original.group_keys:
                self.assertEqual(
                    loaded.references(key),
                    original.references(key),
                )


class CheckpointTests(unittest.TestCase):
    def test_commit_is_atomic_idempotent_and_checksum_verified(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = AtomicCheckpointManifest(
                root / "resume.json",
                run_fingerprint="controlled-synthetic-v1",
            )
            key = GroupKey(2, "down", 7)
            result = {
                "group": key.as_dict(),
                "ranks": [0, 4],
                "occurrences": [{"value": 3.5}],
            }
            committed = checkpoint.commit_group(key, result)
            self.assertTrue(checkpoint.is_complete(key))
            self.assertEqual(checkpoint.load_group(key), committed)
            self.assertEqual(checkpoint.commit_group(key, result), committed)

            changed = dict(result)
            changed["ranks"] = [0, 8]
            with self.assertRaises(ValueError):
                checkpoint.commit_group(key, changed)

            result_path = checkpoint.result_directory / key.filename
            result_path.write_text("corrupt\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                checkpoint.load_group(key)

    def test_fingerprint_prevents_cross_configuration_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "resume.json"
            AtomicCheckpointManifest(path, run_fingerprint="config-a")
            with self.assertRaises(ValueError):
                AtomicCheckpointManifest(path, run_fingerprint="config-b")


class Q8ProjectionContextTests(unittest.TestCase):
    def test_context_uses_read_only_source_and_exact_single_group_split(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "controlled.gguf"
            gguf_fixture._write_test_gguf(path)
            store = Q8Store(path)
            key = GroupKey(0, "gate", 1)
            with open_q8_projection_group(
                store,
                key,
                codec="high2_centered",
            ) as group:
                self.assertEqual(group.key, key)
                self.assertFalse(group.source_codes.flags.writeable)
                self.assertFalse(group.source_scale_bits.flags.writeable)
                self.assertFalse(group.authoritative.flags.writeable)
                self.assertFalse(group.base.flags.writeable)
                self.assertFalse(group.residual.flags.writeable)
                np.testing.assert_array_equal(
                    group.base + group.residual,
                    group.authoritative,
                )


class _TrackingLoader:
    def __init__(self) -> None:
        self.active = 0
        self.maximum_active = 0
        self.load_counts: dict[GroupKey, int] = {}

    @contextmanager
    def __call__(self, key: GroupKey):
        self.active += 1
        self.maximum_active = max(self.maximum_active, self.active)
        self.load_counts[key] = self.load_counts.get(key, 0) + 1
        try:
            yield SimpleNamespace(
                key=key,
                factor=1 + key.layer + key.expert,
            )
        finally:
            self.active -= 1


class _DeterministicSampler:
    def __init__(self) -> None:
        self.counter = 0

    def sample(self) -> ResourceSnapshot:
        self.counter += 1
        return ResourceSnapshot(
            captured_unix_ns=self.counter * 1_000_000,
            process_id=123,
            working_set_bytes=1000,
            peak_working_set_bytes=1100,
            committed_virtual_bytes=2000,
            peak_committed_virtual_bytes=2100,
            system_available_bytes=20_000,
            system_total_bytes=40_000,
            page_fault_count=self.counter * 2,
            process_io_read_bytes=self.counter * 100,
            process_io_write_bytes=self.counter * 10,
            process_cpu_seconds=self.counter / 1000,
        )


class OutOfCoreEvaluationTests(unittest.TestCase):
    @staticmethod
    def _evaluator(group, occurrence, ranks):
        total = float(np.sum(occurrence.activation)) * group.factor
        return {
            "rank_values": {
                str(rank): total + rank
                for rank in ranks
            }
        }

    def test_resumed_and_uninterrupted_scientific_results_are_identical(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            index = TraceOccurrenceIndex.build(_make_dataset(root))
            ranks = (0, 4, 8)

            resumed_checkpoint = AtomicCheckpointManifest(
                root / "resumed.json",
                run_fingerprint="same-index-ranks-codec",
            )
            resumed_loader = _TrackingLoader()
            partial = run_out_of_core_evaluation(
                index=index,
                ranks=ranks,
                checkpoint=resumed_checkpoint,
                group_loader=resumed_loader,
                evaluator=self._evaluator,
                resource_sampler=_DeterministicSampler(),
                max_new_groups=3,
                resume_command="python -m rankbounds_nvme.cli resume",
            )
            self.assertFalse(partial.complete)
            self.assertEqual(partial.newly_completed_groups, 3)

            resumed = run_out_of_core_evaluation(
                index=index,
                ranks=ranks,
                checkpoint=resumed_checkpoint,
                group_loader=resumed_loader,
                evaluator=self._evaluator,
                resource_sampler=_DeterministicSampler(),
                resume_command="python -m rankbounds_nvme.cli resume",
            )
            self.assertTrue(resumed.complete)
            self.assertEqual(
                resumed.skipped_completed_groups,
                partial.newly_completed_groups,
            )
            self.assertEqual(resumed_loader.maximum_active, 1)
            self.assertTrue(
                all(
                    count == 1
                    for count in resumed_loader.load_counts.values()
                )
            )

            clean_checkpoint = AtomicCheckpointManifest(
                root / "clean.json",
                run_fingerprint="same-index-ranks-codec",
            )
            clean_loader = _TrackingLoader()
            clean = run_out_of_core_evaluation(
                index=index,
                ranks=ranks,
                checkpoint=clean_checkpoint,
                group_loader=clean_loader,
                evaluator=self._evaluator,
                resource_sampler=_DeterministicSampler(),
            )
            self.assertTrue(clean.complete)
            self.assertEqual(clean_loader.maximum_active, 1)
            self.assertEqual(
                resumed.scientific_result_map(),
                clean.scientific_result_map(),
            )

    def test_every_rank_is_evaluated_while_group_is_open_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            index = TraceOccurrenceIndex.build(
                _make_dataset(root),
                projections=("gate",),
            )
            checkpoint = AtomicCheckpointManifest(
                root / "rank-grid.json",
                run_fingerprint="rank-grid",
            )
            loader = _TrackingLoader()
            seen_ranks: list[tuple[int, ...]] = []

            def evaluator(group, occurrence, ranks):
                self.assertGreater(loader.active, 0)
                seen_ranks.append(ranks)
                return {"rank_count": len(ranks)}

            result = run_out_of_core_evaluation(
                index=index,
                ranks=(0, 1, 2, 4),
                checkpoint=checkpoint,
                group_loader=loader,
                evaluator=evaluator,
                resource_sampler=_DeterministicSampler(),
            )
            self.assertTrue(result.complete)
            self.assertTrue(seen_ranks)
            self.assertTrue(
                all(item == (0, 1, 2, 4) for item in seen_ranks)
            )
            self.assertTrue(all(count == 1 for count in loader.load_counts.values()))


class ResourceGuardTests(unittest.TestCase):
    def test_guard_emits_resume_command_after_clean_boundary(self) -> None:
        snapshot = ResourceSnapshot(
            captured_unix_ns=0,
            process_id=1,
            working_set_bytes=101,
            peak_working_set_bytes=101,
            committed_virtual_bytes=200,
            peak_committed_virtual_bytes=200,
            system_available_bytes=1000,
            system_total_bytes=2000,
            page_fault_count=0,
            process_io_read_bytes=0,
            process_io_write_bytes=0,
            process_cpu_seconds=0,
        )
        guard = MemoryGuard(
            working_set_budget_bytes=100,
            minimum_system_available_bytes=50,
        )
        key = GroupKey(0, "gate", 0)
        with self.assertRaises(ResourceBudgetExceeded) as caught:
            guard.enforce(
                snapshot,
                last_completed_group=key,
                resume_command="resume-command",
            )
        self.assertEqual(caught.exception.last_completed_group, key)
        self.assertIn("resume-command", str(caught.exception))

    def test_sampler_returns_best_effort_nonnegative_values(self) -> None:
        snapshot = ResourceSampler().sample()
        self.assertGreater(snapshot.captured_unix_ns, 0)
        self.assertGreater(snapshot.process_id, 0)
        self.assertGreaterEqual(snapshot.process_cpu_seconds, 0)
        for field in (
            snapshot.working_set_bytes,
            snapshot.peak_working_set_bytes,
            snapshot.committed_virtual_bytes,
            snapshot.system_available_bytes,
            snapshot.page_fault_count,
            snapshot.process_io_read_bytes,
            snapshot.process_io_write_bytes,
        ):
            if field is not None:
                self.assertGreaterEqual(field, 0)


if __name__ == "__main__":
    unittest.main()
