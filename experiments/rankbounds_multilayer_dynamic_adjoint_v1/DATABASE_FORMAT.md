# Proof database format

All generated binary proof databases live below `databases/` and are excluded
from Git. Committed manifests and tables bind their content by SHA-256.

## Final-down candidate-major norm streams

The deployed key is `(candidate_id, expert_id, block_width=512,
encoding)`. A stream contains one upward norm for each of the 248,320 token
IDs in ascending order. The candidate entry is stored for fixed indexing but
is excluded only after tie-aware comparison.

- `FLOAT32_UPWARD`: little-endian binary32 values.
- `FLOAT16_UPWARD`: the smallest finite binary16 value not below the
  binary64 outward reference; overflow decodes to positive infinity.
- `BLOCK_SCALE_UINT16_G128`: groups of 128 values, an upward binary32 scale,
  uint16 mantissas rounded by ceiling, and an overflow bitmap.

Every manifest records candidate, expert, vocabulary extent, source-tensor
hash, arithmetic method, value-stream checksums, whole-record checksum, and
decode-containment counts. Runtime traffic charges only the eight selected
expert streams and distinguishes logical bytes from 4-KiB page bytes.

## Progressive direct-D records

The key is `(candidate_id, competitor_id, expert_id)`. Records are nested:
`D4`, `D6`, then interval-complete `DEXACT`. Each stage stores a signed centre,
an outward remaining-tail enclosure, source hashes, and checksums. A finer
stage may only remove competitors; a checksum or nesting mismatch fails
closed.

For complete-final-MoE Stage B, the selected complete-scan survivor IDs are
also persisted as sorted little-endian `int32` files under
`databases/final_moe_survivor_direct_d/survivors`. Their manifests bind the
runtime candidate, nonlinear method, margin mode, complete-scan checksum,
payload SHA-256, and exact ID digest. These files are written even when the
predeclared traffic rule stops later refinement.

Economically admissible survivor sets receive one expert/route NPZ
construction record under `databases/final_moe_survivor_direct_d/routes`.
It stores aligned survivor IDs and outward D4, D6, and DEXACT coefficient
endpoints. The manifest authenticates every array, the source expert tensor,
folded G, candidate, route slot, and progressive-record checksum. NPZ is an
audited construction container, not a production packing claim. The current
runtime evaluator consumes binary64 lower and upper endpoint rows at every
stage, so D4, D6, and DEXACT each charge `512 * 2 * 8 = 8,192` logical bytes
per expert. Because the two endpoint arrays are separate NPZ members and a
4,096-byte row may begin off-page, each expert/stage conservatively charges
four 4-KiB pages. A compact codes-plus-scale decoder is not implemented and
no 264/392-byte D4/D6 traffic is claimed.

## Dynamic-adjoint database projection

For layer `s`, projection `p`, and expert `e`, the scalable static record is
`R[s,p,e]^T B[s,p]`. In binary16 it contains `2048*r` coefficients for gate,
`2048*r` for up, and `512*r` for down. Basis matrices, 16-byte indices,
64-byte headers, and 32-byte checksums are accounted separately. These files
were projected, not built, because genuine downstream adjoints were absent.

No universal vocabulary-squared database is created in this experiment.
