# Stage-0 Trace Capability Audit

Verdict: **PARTIAL**.

The inherited corpus authenticates 16 independent sequences and
128 committed positions ({'test': 32, 'train': 64, 'validation': 32}).  Its
capture map contains 28 tensors per position.  The audit
verified 2688 train/validation tensor metadata
records using ordinal-qualified identities and opened zero tensor/logit payload values.

The source test split remained closed: no test shard manifest, Level-0 file, tensor
metadata, logits, target file, or tensor payload was opened.  Consequently the global
dropped-record count is conservatively recorded as not reverified for that split; the
authenticated capture-set counts and declared immutable hashes are retained without
turning them into a new held-out statistic.

Layer 38 contains only `l_out-38`.  Layer 39 contains the local routed-MoE and final-head
boundaries, but not its normalized attention input, Q/K/V intermediates, attention
state/cache, or any downstream margin VJP.  This corpus therefore cannot be promoted
to a genuine replayable layer-38→39 trace or to K=2 evidence.

No synthetic activation, unavailable array, numerical zero, VJP, or scientific result
was substituted for missing evidence.
