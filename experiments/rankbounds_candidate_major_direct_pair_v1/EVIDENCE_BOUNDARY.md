# Evidence boundary

## Grades

- **Grade A — empirical shadow agreement:** shadow candidate versus continuous or authoritative target. It is not a certificate.
- **Grade B — nominal geometry or oracle:** exact diagnostic quantities, audit-only full hidden corrections, per-token oracle orders, or incomplete competitor sets. It is not a deployable token certificate.
- **Grade B2 — continuous full-vocabulary certificate:** a strict positive lower margin against all other 248,319 vocabulary rows under the continuous folded-head contract.
- **Grade C — authoritative dynamic-Q8 certificate:** reserved for a later experiment and not claimed here.

Top-K clearance is never relabelled as Grade B2. A false-certificate count is interpreted only alongside the number of certificates actually issued.

## Deployment versus audit inputs

Deployment-facing construction may receive static folded/model data, the runtime shadow candidate, selected experts, exact routing weights, exact captured down activations, and certified interval metadata. It may not receive a target label, validation/test label, exact completed hidden correction, exact target logits, exact current residual dot, or an oracle coordinate order.

Audit inputs are structurally separate. They may test containment and candidate correctness after the deployable result has been produced, but they cannot change a basis, bound, candidate policy, sparse order, threshold, or certificate decision.

## Split policy

- Training: construction rules, activation statistics, fixed coordinate orders, and learned dictionaries.
- Validation: select block width, encoding, cascade, traffic operating point, and stop decisions.
- Test: inaccessible until a validation operating point is frozen and every predeclared gate passes.

The completed coarse scan is not edited to mark a later choice. Its
`validation_selection.csv` remains an immutable construction-time record. A
separate `config/validation_operating_point.json` is derived from, and
hash-binds, the coarse and survivor-cascade producer summaries and tables.
Only `config/frozen_operating_point.json` can authorize the single test open.

Before the one-time claim is written, the fixed `src/frozen_test_runner.py`
runs a payload-free preflight. The runner rejects a closed or inconsistent
access ledger before resolving any test trace. This experiment's frozen runner
supports the authenticated top-one cascade; a top-two operating point fails
closed until an equivalently audited top-two test executor exists.

Whole sequences remain isolated. Bootstrap resampling uses the four whole validation sequences as clusters; vocabulary rows, experts, and factor coordinates are not treated as independent language samples.

## Unavailable evidence

Missing stages are represented as `status=not_run`, `complete_vocabulary_status=not_run`, and `containment_status=not_evaluated`, with a reason. Numeric zero is not a substitute for an unavailable result. Required plots show a visible `NOT RUN` panel and retain their evidence metadata.

## Test access

The reporter cross-checks the experiment config, split manifest, access config, access ledger, and frozen operating point. Inconsistent test-opened state is a blocking error. A concrete test-results row while those controls say closed is also a blocking error. Reporting code cannot authorize or open test data.
