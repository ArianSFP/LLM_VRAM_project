# Database format

Large generated arrays live below `databases/` and are excluded from Git.
Every deployable shard has a versioned JSON header, model/source/trace hashes,
logical dtype and shape, outward-decoding contract, payload SHA-256, and a
sorted token/expert/rank index. Page accounting includes values, scales,
headers, checksums, indices, padding, 4-KiB pages, and 64-KiB extents.

Candidate-major direct-pair pilots store only train/validation candidate IDs.
Complete-database projections are reported separately and are never described
as measured builds. Binary16, log-radius, or shared-exponent radii are usable
only if decoding has been proven to round upward.

