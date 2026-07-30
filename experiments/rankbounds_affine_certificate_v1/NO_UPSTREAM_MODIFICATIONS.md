# No-upstream-modifications contract

All new writes for this follow-up are confined to:

`C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_affine_certificate_v1`

The source experiment, earlier rank-bounds experiments, and authoritative GGUF
are treated as immutable read-only inputs. No symlink or junction is used.
Large source trace payloads are referenced in place and are not regenerated.

Final closure succeeded. `scripts/verify_isolation.ps1 -Finalize` compared
complete per-file manifests:

- `SOURCE_DIR`: 1,183 files, 446,657,564 bytes; before and after tree SHA-256
  `67e479616f7ef5cd1cb5424b68249871166bf16f2ad301ce44af58f48d5d93b2`.
- Repository outside `WORK_DIR` and `.git`: 30,760 files, 42,123,563,826
  bytes; before and after tree SHA-256
  `5749a05adf410cb3a43144c83e302bd70a1d85e4d7e8402878b9b59eed24f126`.

The added, removed, and changed sets are all empty. Therefore no pre-existing
repository file changed. The complete comparison is recorded in
`provenance/isolation_final_audit.json`.
