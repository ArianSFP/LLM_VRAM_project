# Database format

The scalable primary object is `R[l,p,e]^T B[l,p]`, not a universal
candidate-by-vocabulary table.  Every binary database has a JSON sidecar that
records schema version, model/trace hashes, layer, projection, expert range,
basis family/rank, dtype, logical shape, byte order, alignment, payload bytes,
and SHA-256.

Rows are sharded by `(layer, projection, expert block)` and written
atomically.  A checkpoint is complete only after every shard checksum and the
aggregate manifest validate.  Resume never trusts a filename alone.

Storage accounting includes basis vectors, projected matrices, coefficients,
landmarks, residual norms, indices, padding/alignment, static total, and
runtime bytes per token.  It reports 1x, 3x, 10x, and 30x Q8-model budgets.
The shape audit uses 2048-by-rank per expert for gate/up and 512-by-rank per
expert for down across the declared layer and expert set.

Large generated databases remain under `/workspace` and are entered in the
remote-only artifact manifest.  Compact summaries, tables, plots, reports,
manifests, and checksums are retrieved locally.

## K=2 selected down-residual inputs

Oracle input schema v2 currently authorizes controlled fixtures only. It
stores separate content-addressed `.npy` payloads for the selected
authoritative projection, base projection, and residual. The frozen controlled
codec requires float32 `[output_width, down_width]` arrays, an
all-positive-zero base, and `residual = authoritative - base` under NumPy
same-dtype arithmetic. The loader rederives base and residual from
authoritative bytes, compares both byte-exactly, and then verifies bit-exact
same-dtype `base + residual == authoritative`. A coherent caller-selected
decomposition is not accepted.

Each row also records the pinned model SHA and source GGUF tensor hash. Those
fields preserve extraction provenance but do not by themselves prove that an
exported matrix is a slice of a monolithic GGUF. The base-codec canonical JSON
digest also binds every selected projection, each record's base margins, and
the VJP evidence. Genuine evaluation and emission stay blocked until a genuine
builder, direct slice-to-GGUF authentication, and a non-caller-forgeable
factory/proof-token verifier exist.
