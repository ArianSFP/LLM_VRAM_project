# Database format

All deployed records bind source commit `2258680e8fe888429012ff5741b54bef45ef2144`, model SHA `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`, candidate, expert/route, vocabulary range, arithmetic/encoding contract, and checksums. Complete scans use implicit ascending token IDs; survivor records preserve explicit competitor IDs and strict tie semantics.

The validation pilot reuses authenticated candidate-major upward norm metadata and authenticated nested D4/D6/exact-D records. Pilot materialization is reported separately from the conceptual complete database.

Complete width-512 direct-pair norms contain `248320 x 248319 x 256 = 15,785,618,964,480` values: 57.42774724960327 TiB at four bytes/value or 28.713873624801636 TiB at two bytes/value, before format-dependent headers, checksums, scales, and padding. Runtime per-expert direct-D payloads are 264 bytes at D4, 392 bytes at D6, and 8,192 bytes for the interval-complete exact row. The actual validation pilot materialized 20,640 equal-size nested 12,288-byte `.dual` files (253,624,320 bytes); that complete-format projection is 172.28324174880981 PiB. All projections are in `runs/final_report/tables/static_storage_projection.csv`.

Logical bytes, packed 4-KiB pages, expert-major random pages, and 64-KiB extents are distinct accounting columns. A route bundle is labelled as a projection unless built. Runtime-resident shadow scores, activations, routing weights, and candidate IDs are never recharged as proof-database traffic.
