# Database format

Pilot databases are candidate-major or expert-streamed and live below
`databases/` (Git-ignored).  Every durable record binds the source commit,
model SHA-256, trace payload hashes, construction method, numeric encoding,
shape, payload length, and SHA-256 checksum.

The projected deployment layout separates:

- shared vocabulary factors and expert cores;
- outward residual-bound metadata;
- column-major signed vocabulary refinements;
- row-major progressive direct-D records;
- interval-complete direct-D fallbacks.

All byte and page totals include scales, headers, checksums, indices, padding,
4-KiB pages, and 64-KiB extents.

The measured coarse database is a candidate-major array of 16 upward-rounded
float32 block norms per vocabulary row: 15,892,480 payload bytes per candidate,
plus a JSON sidecar binding the model, folded-G, candidate ID, shape, encoding,
and payload SHA-256. The complete 248,320-candidate projection is
3,946,420,633,600 bytes (3.589 TiB; 963,481,600 4-KiB pages). Only the
32-candidate validation pilot was built; no multi-TiB database was attempted.

The selected rank-zero scan read 15,893,504 logical bytes per token after
including runtime block coefficients. Because the full vocabulary survived,
the modeled p95 page-rounded D6 survivor payload was 8,136,916,992 bytes,
far above the 8,912,896-byte selected-expert Q8_0 repair comparator.
