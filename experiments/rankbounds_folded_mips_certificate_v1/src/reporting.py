"""Small deterministic reporting helpers (CSV/JSON/manual SVG)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return sha256_file(path)


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    data = [dict(row) for row in rows]
    if not data:
        raise ValueError(f"refusing to write empty table {path}")
    fields = list(data[0])
    if any(list(row) != fields for row in data):
        raise ValueError("CSV rows have inconsistent columns")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    return sha256_file(path)


def placeholder_svg(path: Path, title: str, subtitle: str, message: str) -> str:
    """Emit an honest labelled placeholder when a stop rule prevents a plot."""

    import html

    path.parent.mkdir(parents=True, exist_ok=True)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="540" '
        'viewBox="0 0 960 540">'
        '<rect width="960" height="540" fill="#fbfbf8"/>'
        f'<text x="48" y="72" font-size="28" font-family="sans-serif">{html.escape(title)}</text>'
        f'<text x="48" y="108" font-size="15" fill="#555" font-family="sans-serif">{html.escape(subtitle)}</text>'
        '<rect x="48" y="150" width="864" height="300" rx="12" fill="#eef1f4"/>'
        f'<text x="72" y="240" font-size="20" font-family="sans-serif">{html.escape(message)}</text>'
        '<text x="72" y="282" font-size="15" fill="#555" font-family="sans-serif">'
        "No unavailable result has been replaced by zero.</text></svg>\n"
    )
    path.write_text(svg, encoding="utf-8")
    return sha256_file(path)

