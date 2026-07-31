"""Deterministic, fail-closed reporting primitives."""

from __future__ import annotations

import csv
import hashlib
import html
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


GRADE_B2 = "GRADE_B2_deployable_continuous_full_vocabulary_certificate"
ORACLE_MARKERS = ("oracle", "activation_contracted")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any, *, pretty: bool = True) -> str:
    return json.dumps(
        value,
        indent=2 if pretty else None,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=None if pretty else (",", ":"),
    ) + ("\n" if pretty else "")


def write_json(path: Path, value: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(value), encoding="utf-8")
    return sha256_file(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def validate_evidence_row(row: Mapping[str, Any]) -> None:
    """Reject any attempt to call oracle geometry deployable Grade B2."""

    grade = str(row.get("evidence_grade", "")).lower()
    text = " ".join(str(value).lower() for value in row.values())
    if "grade_b2" in grade and any(marker in text for marker in ORACLE_MARKERS):
        raise ValueError("oracle evidence cannot be labelled Grade B2")
    if "grade_b2" in grade:
        full = str(row.get("full_vocabulary_status", "")).lower()
        if full not in {"complete", "complete_full_vocabulary", "covered_all_rows"}:
            raise ValueError("Grade B2 row lacks complete vocabulary coverage")


def write_csv(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    columns: Sequence[str] | None = None,
) -> str:
    data = [dict(row) for row in rows]
    if not data:
        raise ValueError(f"refusing to write empty table: {path}")
    for row in data:
        validate_evidence_row(row)
    fields = list(columns) if columns is not None else list(data[0])
    missing = [field for field in fields if any(field not in row for row in data)]
    if missing:
        raise ValueError(f"rows lack required columns: {sorted(set(missing))}")
    extras = sorted({key for row in data for key in row if key not in fields})
    fields.extend(extras)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    return sha256_file(path)


def not_run_row(common: Mapping[str, Any], reason: str) -> dict[str, Any]:
    row = dict(common)
    row.update(status="not_run", reason=reason)
    return row


def labelled_svg(
    path: Path,
    *,
    title: str,
    metadata: Mapping[str, Any],
    message: str,
) -> str:
    """Write an honest labelled SVG, including explicit unavailable status."""

    required = {
        "split",
        "evidence_grade",
        "sample_count",
        "candidate_set_size",
        "factorisation",
        "rank",
        "bound_family",
        "full_vocabulary_status",
        "test_opened_status",
    }
    missing = required - set(metadata)
    if missing:
        raise ValueError(f"plot metadata missing {sorted(missing)}")
    subtitle = " | ".join(f"{key}={metadata[key]}" for key in sorted(metadata))
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="675" '
        'viewBox="0 0 1200 675">'
        '<rect width="1200" height="675" fill="#fbfbf8"/>'
        f'<text x="48" y="72" font-size="28" font-family="sans-serif">{html.escape(title)}</text>'
        f'<text x="48" y="108" font-size="13" fill="#444" font-family="sans-serif">{html.escape(subtitle)}</text>'
        '<rect x="48" y="150" width="1104" height="410" rx="12" fill="#eef1f4"/>'
        f'<text x="72" y="270" font-size="20" font-family="sans-serif">{html.escape(message)}</text>'
        '<text x="72" y="312" font-size="15" fill="#555" font-family="sans-serif">'
        'Unavailable results are never replaced by zero.</text></svg>\n'
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")
    return sha256_file(path)
