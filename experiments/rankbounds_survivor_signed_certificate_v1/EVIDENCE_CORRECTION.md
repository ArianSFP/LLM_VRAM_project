# Evidence correction

Verdict: **ORACLE_RECLASSIFICATION_REQUIRED**.

The previous folded-MIPS experiment correctly described its exact residual scan as an oracle in its final narrative, but two primary genuine run tables retained Grade-B2 labels for geometry that is not deployable. The new audit makes the correction explicit and row-complete.

## Contract breach

`genuine_factor_pilot.py` constructs `full_hidden` from `state.direct_full_hidden`, derives `correction_hidden = full_hidden - base_hidden`, and uses the exact validation correction to form the residual centre and outward absolute residual oracle. This produces the 31/31 conditional oracle clearance, but the final expert correction has already been evaluated.

`genuine_bound_pilot.py` repeats that derivation. At validation time its so-called direct-pair L2 and width-one expressions contract residual vocabulary rows with `runtime = correction_hidden[val]` (or `full_hidden[val]` for the joint view). They are therefore bounds on an activation-contracted aggregate hidden correction, not the required expert-side expression

```text
sum_e |w_e| bound(E_e[d] - E_e[j], x_e).
```

The affected primary results are reclassified as `GRADE_B_activation_contracted_oracle`:

- exact activation-contracted factor scan: 31/31 conditional clearance, 31/32 unconditional, survivor median 0, p95 0, maximum 1;
- aggregate-correction “direct-pair L2”: 3/31 conditional, 3/32 unconditional, survivor median 4, p95 85.6, maximum 1,293;
- aggregate-correction width one: 12/31 conditional, 12/32 unconditional, survivor median 1, p95 13.25, maximum 95.

These values remain useful upper-performance diagnostics. They are not deployable Grade-B2 token certificates and must not select or open the test operating point.

## New fail-closed rule

New Grade-B2 code may receive only authenticated model/proof metadata, exact `h0`, per-expert `x_e`, selected experts, routing weights, runtime-computable cores, and shadow candidates. `full_hidden`, `direct_full_hidden`, `correction_hidden`, the exact final residual correction, targets, and target logits are rejected as deployment inputs. Targets and exact margins may be used only after the proof calculation for soundness auditing.

Complete row-level reclassification and lexical source-use inventories are in:

- `runs/evidence_audit/tables/oracle_reclassification.csv`
- `runs/evidence_audit/tables/deployment_input_audit.csv`

No new-method test payload was opened during this audit.
