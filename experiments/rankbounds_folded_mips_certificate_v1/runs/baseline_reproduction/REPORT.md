# Stage-0 baseline reproduction

Status: **PASS — 12/12 facts reproduced**

The baseline was independently re-aggregated from a hash-pinned allow-list of
aggregate metadata and row-level train/validation evidence. No test-shard
manifest, tensor, target, final-logit file, or other test payload was opened.

## Reproduced facts

- Corpus: train 8 sequences / 64 positions; validation 4 / 32; closed test
  metadata 4 / 32.
- Whole-sequence split isolation: valid; cross-split overlap 0.
- Continuous folded-head identity: 96/96 train/validation positions.
- Rank-zero shadow candidate agreement: 31/32 validation positions.
- Direct-D scoped K=8: 26/32 clear at 4 bits; 31/32 clear by 6 bits.
- Direct-D K=8 logical bytes: median 36,864; p95 39,936.
- Exact-route atlas: 0/32 hits and 0/32 certificates.
- Full-vocabulary tree: 0/32 certificates; all 248,319 competitors survived;
  all 1,939 nodes visited; median 564.7109375 MiB/token.
- Containment failures: 0.
- False certificates: 0. This is vacuous for Grade B2 because none were issued.
- Grade-B2 full-vocabulary certificates: 0.

## Scope

Top-K direct-D and atlas clearance remains Grade B diagnostic evidence, not a
token certificate. The tree accounted for every competitor as unresolved but
did not establish complete vocabulary elimination. Historical source test
non-access is provenance-attested; this reproduction independently guarantees
that it read zero test payload files.

- Source branch: `agent/rankbounds-signed-dual-atlas-v1`
- Source commit: `81d8e59a7e20aac008e078aa88a5a02490adb0a1`
- Model SHA-256: `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59`
- Trace capture-set SHA-256: `f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0`
