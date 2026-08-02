# Instrumentation Equivalence

Verdict: **PASS** for the genuine one-token layer-38→39 smoke run
`retained-20260802-01`.

The callback-disabled and callback-enabled executions used matching model,
build, graph, capture-map, prompt, teacher-token, and arithmetic identities.
The disabled arm had `cb_eval = null`. Both arms independently retained the
same six post-graph reference boundaries, and the enabled arm also copied those
boundaries through `cb_eval`.

## Result

- Exact comparisons passed: **15/15**
- Maximum absolute error: **0**
- Maximum relative error: **0**
- Maximum ULP distance: **0**
- Callback-disabled committed/greedy tokens: `11861` / `11`
- Callback-enabled committed/greedy tokens: `11861` / `11`
- Dropped records: **0** in both root writers and both retained-output writers
- Scientific instrumentation use authorized: **yes**
- Used for timing: **no**

The comparisons cover disabled-retained versus enabled-retained and
enabled-retained versus enabled-`cb_eval` for:

- layer-38 recurrent state before;
- layer-38 recurrent state after;
- layer-38 routed aggregate;
- layer-39 routed aggregate;
- final hidden state;
- final logits.

They also cover direct full logits across arms and direct-versus-retained final
logits within each arm. Full logits contain all 248,320 vocabulary rows.

## Evidence boundary

This result authorizes the captured `cb_eval` boundaries with respect to
instrumentation equivalence only. It does **not** make the two-layer trace
replayable. The current retained-output mechanism does not supply the
callback-invisible RoPE position input, K/V `SET_ROWS` indices, attention mask,
or authenticated context-length input. Offline replay, analytical VJPs, and the
Grade-B1 K=2 oracle therefore remain blocked pending those genuine inputs.

Canonical evidence:

- `runs/k2_smoke/retained-20260802-01/retained_equivalence/retained_output_equivalence.json`
- `runs/k2_smoke/retained-20260802-01/retained_equivalence/retained_output_equivalence.csv`
- `runs/k2_smoke/retained-20260802-01/retained_equivalence/RETAINED_OUTPUT_EQUIVALENCE.md`

Promoted artifacts:

- `artifacts/instrumentation_equivalence.json`
- `artifacts/instrumentation_equivalence.csv`
