# Status

Overall reporting state: **COMPLETE_SUPPORTED_ARTIFACTS_SCIENTIFIC_OUTCOMES_REPORTED**.

Artifact completion and scientific outcome are separate. A completed capability artifact can still be scientifically blocked.

| Run | Artifact state | Scientific outcome | Reason |
|---|---|---|---|
| `adjoint_bases` | COMPLETE_ARTIFACT_BLOCKED_SCIENCE | SCIENTIFIC_STAGE_BLOCKED | summary and declared tables authenticated |
| `adjoint_landmarks` | COMPLETE_ARTIFACT_BLOCKED_SCIENCE | SCIENTIFIC_STAGE_BLOCKED | summary and declared tables authenticated |
| `baseline_reproduction` | COMPLETE_ARTIFACT_NONCERTIFICATE | AUTHENTICATED_SUPPORTING_ARTIFACT | summary and declared tables authenticated |
| `complete_moe_suffix` | COMPLETE_ARTIFACT_BLOCKED_SCIENCE | SCIENTIFIC_STAGE_BLOCKED | summary and declared tables authenticated |
| `down_only_suffix` | COMPLETE_ARTIFACT_PARTIAL_SCIENCE | AUTHENTICATED_K1_NUMERIC_K2_PLUS_BLOCKED | summary and declared tables authenticated |
| `exact_activation_oracle` | COMPLETE_ARTIFACT_BLOCKED_SCIENCE | SCIENTIFIC_STAGE_BLOCKED | summary and declared tables authenticated |
| `final_moe_scope_sweep` | COMPLETE_ARTIFACT_SCIENTIFIC_RESULT | SCIENTIFIC_GATE_FAILED | summary and declared tables authenticated |
| `float16_final_down` | COMPLETE_ARTIFACT_SCIENTIFIC_RESULT | SCIENTIFIC_GATE_PASSED | summary and declared tables authenticated |
| `heldout_preflight` | COMPLETE_ARTIFACT_NONCERTIFICATE | AUTHENTICATED_SUPPORTING_ARTIFACT | summary and declared tables authenticated |
| `router_stability` | COMPLETE_ARTIFACT_DEFERRED_SCIENCE | SCIENTIFIC_STAGE_DEFERRED | summary and declared tables authenticated |
| `state_continuity` | COMPLETE_ARTIFACT_BLOCKED_SCIENCE | SCIENTIFIC_STAGE_BLOCKED | summary and declared tables authenticated |
| `storage_budget_sweep` | COMPLETE_ARTIFACT_CAPACITY_ONLY | NO_RUNTIME_SCIENTIFIC_RESULT | summary and declared tables authenticated |
| `trace_capability_audit` | COMPLETE_ARTIFACT_NONCERTIFICATE | AUTHENTICATED_SUPPORTING_ARTIFACT | summary and declared tables authenticated |

Fresh held-out access remains closed. Missing or gated results are explicit and are not represented as zeros.

Scientific-source integrity passed. Repository-wide status equality is
procedurally blocked by a concurrent untracked `infra/` tree outside WORK_DIR;
no tracked or declared scientific input changed.
