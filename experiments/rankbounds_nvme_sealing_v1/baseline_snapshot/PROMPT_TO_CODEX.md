# Paste this into Codex

You are entering a new research prototype with no prior context. Read these files in order:

1. `AGENTS.md`
2. `00_PROJECT_BRIEF.md`
3. `01_MATH_SPEC.md`
4. `02_TREE_AND_TRAINING_SPEC.md`
5. `03_DATA_EXPERIMENTS_AND_TESTS.md`
6. `04_REAL_QWEN_WORKFLOW.md`
7. `05_DIAGNOSTIC_TABLES.md`

Build and run a **real-Qwen-first, rigorously tested rank-bound tree-codebook evaluator** for Qwen3.6-35B-A3B Q8 routed-expert linear projections.

The system keeps a two-bit resident base \(W_0\), defines exact residual \(R=W_8-W_0\), streams low-rank coefficient metadata, uses Cauchy–Schwarz to bound the unrepresented tail, seals a coordinate only when its full interval lies inside one target rounding cell, and uses exact residual-row fallback for unresolved coordinates.

The primary required statistics are:

\[
u_g(r,q),\quad
u_u(r,q),\quad
u_d^{\mathrm{expert}}(r,q),\quad
u_d^{\mathrm{aggregate}}(r,q).
\]

## Absolute real-model requirement

Use the local **Qwen3.6-35B-A3B Q8 GGUF** as the scientific weight source from the beginning.

Resolve it from `QWEN_Q8_GGUF_PATH` or the repository’s model configuration. Record its absolute path, SHA-256, size, GGUF metadata, tensor inventory, and actual quantization types.

Do not silently substitute another quantization or model. Synthetic matrices and activations are permitted only in unit tests and controlled sanity checks. Do not report synthetic or random-activation sealing rates as Qwen results.

If the real Q8 model is unavailable, create `BLOCKED_REAL_QWEN.md` and stop the scientific run after implementing valid infrastructure and unit tests.

## Work plan

### 1. Inspect and plan

- Inspect the repository, hardware, model files, and any existing llama.cpp instrumentation.
- Create `STATUS.md` with exact resources, paths, commits, dependencies, and blockers.
- Create `DESIGN_DECISIONS.md` before choosing Q8FP2 encoding or arithmetic semantics.
- Give a concrete file-level implementation plan.

### 2. Build the mathematical core and tests

Implement:

- source-preserving Q8 code/scale reader;
- pluggable Q8FP2 base codec;
- exact base/residual reconstruction validation;
- orthonormal basis bands and cumulative tree paths;
- coefficient metadata and rigorous quantization errors;
- per-row tail radii;
- rank-bound intervals;
- exact rounding-cell sealing;
- exact residual-row fallback;
- routed aggregate-down intervals.

Use float64 mathematical-reference mode first. Synthetic tests are mandatory, but scientific measurements are real-model only.

### 3. Inventory genuine Q8 matrices

- Discover routed expert gate/up/down tensor names, shapes, orientation, Q8 type, block geometry, scales, encoded bytes, and file offsets.
- Produce T00–T02 before codebook training.
- Verify the expected 40-layer, 256-expert, 2048→512→2048 geometry from the actual model rather than assuming it.

### 4. Compare exact Q8FP2 codecs

At minimum implement:

- high-two-bit truncation;
- centred high-two-bit prefix;
- optional four-level base with exact residual.

For each codec, prove exact Q8 reconstruction and report residual norms and actual residual encoded bytes. Select the primary codec from measured evidence.

### 5. Capture genuine Qwen activations

Use existing traces or add isolated trace-only instrumentation after standalone tests pass. Capture:

- exact gate/up input activation;
- selected expert IDs;
- exact routing weights;
- Q8 gate output;
- Q8 up output;
- materialized exact SwiGLU intermediate;
- Q8 down output;
- exact routed aggregate output.

The trace build may not be used for performance timing. Capture all 40 layers and all eight selected experts.

Pilot target: at least 256 committed tokens across diverse sequences. Main target: at least 2,048 committed tokens if storage/runtime permit. Split by sequence.

### 6. Validate offline reference semantics

Recompute captured Q8 projections offline and compare exact bits, ULPs, and absolute errors. If they differ, identify layout/dequantization/reduction/rounding causes or derive a conservative arithmetic envelope. Do not assume zero arithmetic error.

Produce T03 and T04 before scientific rank results.

### 7. Run fixed-basis pilot on real traces

Implement and evaluate:

- activation PCA;
- residual SVD;
- joint greedy fixed basis.

Ranks: 0, 4, 8, 16, 32; precision: 8 and 32 bits for the pilot.

Use all layers and held-out sequences. Decide whether the bound is promising before training the tree.

### 8. Train and evaluate the tree

Initial topology:

```text
global rank-4 trunk
  -> one of four additional rank-4 branches
     -> one of two additional rank-8 leaves
```

Cumulative ranks: 4, 8, 16.

Use:

- one layer-specific gate/up tree shared across experts;
- one layer-specific down tree shared structurally across experts;
- one gate/up path per token-layer;
- one down path per selected expert.

Implement oracle, projection-only, and compact-preview selectors. The selector never authorizes correctness.

### 9. Evaluate the full waterfall

For each projection and held-out occurrence, evaluate:

```text
base only
rank 4
rank 8
rank 16
optional rank 32
exact residual rows
```

At every stage record the centre, coefficient error, tail error, arithmetic error, local ULP radius, rounding clearance, sealed mask, fallback rows, metadata bytes, and exact residual bytes.

Compare the cost of:

- more coefficient precision;
- another rank band;
- exact residual rows.

### 10. Produce all diagnostic tables

Generate every mandatory table T00–T20 in `05_DIAGNOSTIC_TABLES.md`, plus T21–T22 when data permits. Emit CSVs and compact Markdown summaries in `REPORT.md`.

The most important tables are:

- Q8FP2 reconstruction and residual statistics;
- trace coverage;
- offline/backend reference agreement;
- unresolved fractions by rank/precision;
- first-seal waterfall;
- complete-vector/layer sealing;
- error-budget decomposition;
- per-layer and per-expert difficulty;
- selector regret;
- exact-row fallback distribution;
- traffic, timing, memory, break-even actions, and throughput projection;
- soundness audit.

Bootstrap confidence intervals by sequence. Report both occurrence-weighted and expert-balanced results.

### 11. Performance discipline

- Separate measured timings from analytical models.
- Coalesce metadata transfers in any GPU benchmark.
- Cache gate/up activation projections shared by experts.
- Do not infer end-to-end tok/s from raw FLOPs alone.
- Make throughput assumptions explicit and include 20, 50, and 60 GB/s PCIe scenarios.

## Correctness constraints

- A heuristic selector may choose a poor branch but may never authorize a seal.
- Every seal comes from the rigorous interval and exact rounding-cell test.
- Exact residual-row fallback always remains available.
- Do not use naive endpoint-rounding equality unless midpoint ties and open/closed boundaries are correct.
- All interval and metadata-error calculations must be conservative.
- Any Q8 reconstruction mismatch, interval containment failure, false seal, or fallback mismatch blocks conclusions.

## Deliverables

1. implemented package and CLI;
2. passing test suite;
3. `STATUS.md`;
4. `DESIGN_DECISIONS.md`;
5. real Q8 tensor inventory;
6. trace capture or trace adapter;
7. real-Qwen pilot and held-out results;
8. machine-readable T00–T20 tables;
9. plots and `REPORT.md`;
10. exact commands and environment needed to reproduce the run;
11. honest blocker report if real inputs are unavailable.

Before broad changes, summarize the planned edits and identify ambiguities in the Q8 base codec, target activation rounding, intermediate materialization, and trace format. Resolve these with explicit interfaces and measured diagnostics rather than undocumented assumptions. Then proceed autonomously unless a genuinely missing external resource blocks the real experiment.
