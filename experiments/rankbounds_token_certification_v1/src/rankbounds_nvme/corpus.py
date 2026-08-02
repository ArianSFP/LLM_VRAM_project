"""Deterministic teacher-forced corpus loading and split validation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping


VALID_SPLITS = ("train", "validation", "test")


@dataclass(frozen=True, slots=True)
class SequenceRecord:
    sequence_id: str
    prompt_domain: str
    prompt_text: str
    continuation_text: str
    split: str

    @property
    def content_sha256(self) -> str:
        digest = hashlib.sha256()
        for value in (
            self.sequence_id,
            self.prompt_domain,
            self.prompt_text,
            self.continuation_text,
            self.split,
        ):
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
        return digest.hexdigest()


def load_screening_corpus(path: str | Path) -> tuple[SequenceRecord, ...]:
    """Load strict JSONL without inferring or changing split assignments."""

    source = Path(path)
    records: list[SequenceRecord] = []
    seen: set[str] = set()
    with source.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            required = {
                "sequence_id",
                "prompt_domain",
                "prompt_text",
                "continuation_text",
                "split",
            }
            missing = required - raw.keys()
            extra = raw.keys() - required
            if missing or extra:
                raise ValueError(
                    f"line {line_number} fields differ: "
                    f"missing={sorted(missing)}, extra={sorted(extra)}"
                )
            values = {name: str(raw[name]) for name in required}
            if any(not values[name].strip() for name in required):
                raise ValueError(f"line {line_number} contains an empty field")
            if values["split"] not in VALID_SPLITS:
                raise ValueError(
                    f"line {line_number} has invalid split {values['split']!r}"
                )
            sequence_id = values["sequence_id"]
            if sequence_id in seen:
                raise ValueError(f"duplicate sequence_id {sequence_id!r}")
            seen.add(sequence_id)
            records.append(
                SequenceRecord(
                    sequence_id=sequence_id,
                    prompt_domain=values["prompt_domain"],
                    prompt_text=values["prompt_text"],
                    continuation_text=values["continuation_text"],
                    split=values["split"],
                )
            )
    if not records:
        raise ValueError("screening corpus is empty")
    present = {record.split for record in records}
    if present != set(VALID_SPLITS):
        raise ValueError(f"corpus must contain all splits, got {sorted(present)}")
    return tuple(records)


def validate_split_config(
    records: Iterable[SequenceRecord],
    configured: Mapping[str, Iterable[str]],
) -> None:
    """Prove that each whole sequence belongs to exactly one declared split."""

    by_id = {record.sequence_id: record for record in records}
    assignments: dict[str, str] = {}
    for split in VALID_SPLITS:
        if split not in configured:
            raise ValueError(f"split configuration misses {split}")
        for raw_id in configured[split]:
            sequence_id = str(raw_id)
            if sequence_id in assignments:
                raise ValueError(
                    f"sequence {sequence_id!r} appears in both "
                    f"{assignments[sequence_id]} and {split}"
                )
            assignments[sequence_id] = split
    if assignments.keys() != by_id.keys():
        raise ValueError(
            "split configuration and corpus IDs differ: "
            f"only_config={sorted(assignments.keys() - by_id.keys())}, "
            f"only_corpus={sorted(by_id.keys() - assignments.keys())}"
        )
    mismatches = {
        sequence_id: (record.split, assignments[sequence_id])
        for sequence_id, record in by_id.items()
        if record.split != assignments[sequence_id]
    }
    if mismatches:
        raise ValueError(f"corpus/config split mismatch: {mismatches}")


def assert_training_only(
    sequence_ids: Iterable[str],
    records: Iterable[SequenceRecord],
) -> None:
    """Reject validation/test leakage into a basis-training stream."""

    split_by_id = {record.sequence_id: record.split for record in records}
    unknown = sorted(set(sequence_ids) - split_by_id.keys())
    if unknown:
        raise ValueError(f"unknown training sequence IDs: {unknown}")
    leaked = sorted(
        sequence_id
        for sequence_id in set(sequence_ids)
        if split_by_id[sequence_id] != "train"
    )
    if leaked:
        raise ValueError(f"basis-training sequence leakage: {leaked}")

