# Project Brief — Real Qwen3.6-35B-A3B Q8

## Goal

For one routed-expert linear projection, preserve the authoritative Q8 matrix \(W_8\) while keeping only a low-bit base \(W_0\) resident:

\[
W_8=W_0+R.
\]

For exact activation \(x\):

\[
W_8x=W_0x+Rx.
\]

Rather than transferring all of residual matrix \(R\), stream compact rank-band metadata that:

1. computes a signed centre for \(Rx\);
2. bounds the still-unrepresented tail;
3. seals coordinates whose interval rounds to one unique target value;
4. streams exact residual rows only for unresolved coordinates.

The project asks whether this removes or nearly removes CPU expert replay while retaining exactness relative to the chosen Q8 reference contract.

## Scientific target

The primary experiment must use:

- genuine Qwen3.6-35B-A3B Q8 expert tensors;
- genuine gate/up input activations;
- genuine selected expert IDs and routing weights;
- genuine gate, up, SwiGLU, down, and routed-aggregate reference outputs.

Expected geometry, to be verified from the model:

\[
L=40,\quad E=256,\quad k=8,\quad d=2048,\quad m=512.
\]

There are \(Lk=320\) routed-expert occurrences per token. Expert matrices are expected to be:

\[
W_g,W_u\in\mathbb R^{512\times2048},
\qquad
W_d\in\mathbb R^{2048\times512}.
\]

## Q8 target and Q8FP2 base

The Q8 target is the exact GGUF code-and-scale representation, not a newly requantized floating-point matrix.

Define a pluggable base codec:

\[
\operatorname{split}(q,s)\mapsto (w_0,r)
\]

for source Q8 code \(q\) and block scale \(s\), satisfying:

\[
w_0+r=sq
\]

under the declared dequantized weight contract.

At minimum, compare:

1. `high2_trunc`: high two code bits form the base; omitted code range is one-sided;
2. `high2_centered`: high two code bits plus the midpoint of the omitted six-bit cell form the base; residual is centred;
3. optional `four_level_exact_residual`: a four-level base codebook plus an exact stored residual.

The primary Q8FP2 choice must be selected from measured residual norms, sealing rates, and actual encoded bytes—not assumed.

## Arithmetic contracts

Implement two levels.

### A. Mathematical reference

Dequantize the source Q8 matrix exactly under the documented GGUF rule, compute matvec in float64, then apply an explicit target rounding rule.

This validates the rank-bound mathematics.

### B. Captured backend reference

Capture outputs from the target Q8 backend. Either reproduce those semantics or add a measured conservative arithmetic envelope.

Do not claim llama.cpp bit identity until dequantization, accumulation order, intermediate materialization, nonlinear approximation, and rounding are modeled or captured.

## Primary metrics

For projection \(M\in\{g,u,d\}\):

\[
u_M(r,q)=
\frac{
\sum_o\sum_i \mathbf 1[\text{coordinate }i\text{ unresolved}]
}{
\sum_o n_{\mathrm{rows}}(M)
}.
\]

For down, report:

- \(u_d^{\mathrm{expert}}\): individual expert outputs;
- \(u_d^{\mathrm{aggregate}}\): final routed aggregate after exact routing weights and exact skip/shared contributions.

## Evidence thresholds

The method is promising when, on held-out real traces:

- zero soundness/fallback failures;
- rank 8–16 seals a large fraction of rows;
- total traffic
  \[
  B_{\mathrm{rank}}+B_{\mathrm{exact\ rows}}
  \]
  is far below full residual transfer;
- tree codebooks beat fixed activation-PCA and residual-SVD bases after including selector and metadata costs;
- improvements generalize across layers, experts, sequences, and prompt domains.
