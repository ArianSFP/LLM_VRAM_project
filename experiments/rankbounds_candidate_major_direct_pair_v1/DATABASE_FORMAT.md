# Database format

## Pilot candidate-major arrays

Persistent Pilot A files use names of the form:

```text
databases/pilot_a/candidate_<d>_expert_<e>_block_<width>.f32
```

Each file is a little-endian binary32 array with logical shape:

```text
[248320, 512 / block_width]
```

Every element is an upward-rounded block L2 norm derived from an interval-complete direct-pair row. Width one therefore stores 512 upper absolute coefficients per vocabulary row; width 512 stores one upper L2 norm per row.

The raw array has no trusted self-describing header. Geometry, candidate, expert, block width, source tensor SHA-256, chunk range, arithmetic method, and encoded payload checksum are bound by the corresponding run tables and checkpoint records. A database file without matching authenticated metadata is unusable for certification.

## Construction records

`candidate_major_build_progress.csv` records vocabulary start/stop, value count, payload bytes, expert/candidate key, output checksums, source tensor hash, and whether the chunk was persisted. `direct_pair_reference_audit.csv` records endpoint construction checksums. `soundness_audit.csv` records the exact covered row range, compared-row count, failure count, minimum slack, and metadata checksum.

Vocabulary chunks must form an exact, gap-free, non-overlapping partition of IDs `0..248319`. Candidate/expert/block arrays are streamed independently; the implementation never allocates `[candidate, vocabulary, expert, 512]` simultaneously.

## Scalar encodings

- `float64_reference`: outward reference used during construction and audit.
- `float32_upward`: deployed pilot encoding; casting is followed by an upward correction and decoding may never underestimate the reference.
- Binary16, log-radius, and shared-exponent encodings exist only as controlled mathematical implementations until a genuine table reports their independent decode-containment audit.

Unavailable encoding results are not assigned zero bytes or zero error.

## Runtime and static accounting

Logical bytes count every norm value, base-score interval, header, scale, checksum, index, and required padding represented by the selected layout. `runtime_traffic.csv` distinguishes values, logical bytes, 4-KiB pages, and 64-KiB extents. `static_storage_projection.csv` distinguishes projected complete-database values and bytes from materialized pilot bytes.

Projected multi-candidate databases are not materialized before validation demonstrates useful runtime proof traffic.

## Final-report tables

`runs/final_report/tables/` contains the canonical CSV inventory. Rows preserve the source run ID and source table SHA-256 in `source_run`, `source_table_sha256`, and `source_hash_status`. Missing stages contain a single explicit `not_run` row without fabricated numeric measurements. The reporter rejects any mismatch between a completed run's declared table hash and observed bytes.

