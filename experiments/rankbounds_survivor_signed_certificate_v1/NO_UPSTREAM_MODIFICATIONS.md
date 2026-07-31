# No upstream modifications

The following directories are immutable inputs:

- `experiments/rankbounds_folded_mips_certificate_v1`
- `experiments/rankbounds_signed_dual_atlas_v1`
- `experiments/rankbounds_token_certification_v1`

The authoritative GGUF is opened read-only and is never duplicated.  Recursive
before/after SHA-256 manifests cover each source tree and every repository file
outside this WORK_DIR.  Any unexpected difference blocks all claims.

Final tracked diffs in all three source experiments are empty. During the run,
however, a non-`-B` audit import transiently created 16 `.pyc` files in the
dual and trace source trees. The files were verified absent from the before
manifests, removed individually, and recorded in
`provenance/integrity_incidents.json`. In addition, nine pre-existing
permission-denied cache directories prevent a complete recursive enumeration.
Accordingly this document does **not** claim perfect procedural isolation; the
strict verifier remains blocked even if all accessible before/after content
hashes match.
