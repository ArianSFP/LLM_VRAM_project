# State Continuity

A token-decision certificate does not reconstruct the exact hidden state and
does not establish an exact KV state. These three claims remain separate:

- token decision exactness: available only for an actually executed,
  complete-vocabulary certificate stage;
- hidden-state exactness: **not established** by the proof primitive;
- KV-state exactness: **not established** by the proof primitive.

An H=1 diagnostic can start from an exact checkpoint once the corresponding
suffix stage has executed. H>1 is currently blocked: the trace corpus lacks
multilayer attention/GDN/KV states and there is no authenticated,
operation-complete recurrent uncertainty transformer. Nominal Jacobian replay
is not substituted for a Grade-B2 bound.

Periodic restoration remains accounting-only:

`average bytes/token = proof bytes/token + exact replay bytes / H`.

The formula is implemented and controlled-tested. When the state-continuity
artifact authenticates a completed Stage-A result, reporting may identify the
lowest accounting cost among the explicitly tested H values using the
Stage-A selected median and the complete-Q8 final-down replay baseline. That
number is final-down-local accounting only: it does not show that hidden/KV
state can remain valid to H, it is not rigorous H>1 propagation, and it is not
measured backend performance. If those authenticated inputs are absent or
stale, the optimum remains unavailable. See
`runs/state_continuity/tables/state_continuity.csv` and
`replay_accounting.csv`.
