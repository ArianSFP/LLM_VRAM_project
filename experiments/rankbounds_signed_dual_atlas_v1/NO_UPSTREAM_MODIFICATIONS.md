# Upstream Modification Audit

Result: **PASS FOR EVERY READABLE FILE, WITH A PRE-EXISTING ACL LIMITATION**

The final accessible-file manifests match their clean before checkpoints
exactly:

- `SOURCE_DIR`: 731 readable files, 186,485,229 bytes, tree SHA-256
  `b3dd765c067ad3e3b72de03946f00a84511b45f2ac7ab3df8155ccbddce3ca04`
- `TRACE_SOURCE_DIR`: 1,183 readable files, 446,657,564 bytes, tree SHA-256
  `f0e6d01f0714d88f1ef0df16da4e929b66ca64752ade9f8b6636639a335ea8c3`
- Repository outside `WORK_DIR` and `.git`: 31,491 readable files,
  42,310,049,055 bytes, tree SHA-256
  `177d65e3b6707cb512aa61d6b483f14dd485d878f053ef88c9d26b2a9222e7c1`

During Stage 0, one read-only GGUF audit accidentally generated three Python
bytecode files under `TRACE_SOURCE_DIR`. The user explicitly authorized
deleting those three hash-verified files. They and the empty generated
`__pycache__` directory were removed, and the clean readable-tree hashes above
were restored before experimental execution resumed. The complete incident
and recovery record is in `provenance/isolation_failure.json`.

One directory under `SOURCE_DIR` and five under `TRACE_SOURCE_DIR` were
already ACL-inaccessible when the before checkpoints were taken. Their
path/error signatures remained identical in the after checkpoints. Because
their contents could not be read without changing upstream permissions, this
is not an unqualified every-file immutability proof. It is an exact
before/after proof for every file accessible to the experiment.

The authoritative GGUF was read only and its SHA-256 matched the expected
digest.
