# llama-ranktrace-k2

This is an experiment-local Linux trace backend derived from the authenticated
`llama-ranktrace` backend at llama.cpp commit
`0e4a0362239713ea95a6864a17a8de4b0ad90d62`. The copy is self-contained and
the immutable source experiment is never patched.

The executable is `llama-ranktrace-k2`. It remains CPU-only, uses read-only
mmap with mlock disabled, batch/ubatch one, no K/Q/V or operation offload, no
Flash Attention, and exactly one CPU worker. Every normal invocation requires
`--enforce-q8-avx2-contract`; the process verifies AVX2/FMA, C `FE_TONEAREST`,
and MXCSR round-to-nearest with FTZ and DAZ cleared at start and completion.

Linux telemetry is collected with `sysinfo`, `getrusage`, `/proc/meminfo`,
`/proc/self/status`, and `/proc/self/io`. These counters are provenance and are
not asserted to equal physical NVMe traffic.

Enumeration and capture are separate:

1. `--mode enumerate` records every ask callback with its ordinal, exact graph
   identity, source edges, and no payload copy.
2. `graph_enumeration.py inventory` audits that graph and exposes duplicate
   names without coalescing them.
3. A reviewer selects local ordinals plus their exact identity hashes.
4. `graph_enumeration.py freeze-map` emits a full JSON identity map and its
   canonical backend TSV.
5. `--mode capture --capture-map MAP.tsv` selects by local ordinal and verifies
   exact name, op, dtype, shape, strides, source identity hash, and expected
   name multiplicity before copying a payload.

Name-only selection is intentionally unavailable. A changed graph, wrong
ordinal, identity mismatch, missing record, excess record, wrong multiplicity,
floating-point change, model hash mismatch, or dropped record fails closed.

The PowerShell orchestration scripts target the local SSH alias
`runpod-llm-vram`, operate below
`/workspace/projects/rankbounds_k2_signed_directional_v1`, and launch no work
unless explicitly invoked. No scientific capture was performed while creating
this backend.
