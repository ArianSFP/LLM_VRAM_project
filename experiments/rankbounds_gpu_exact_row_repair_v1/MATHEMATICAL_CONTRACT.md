# Mathematical contract

Status: frozen decomposition and accounting contract; Gate A, target dtype, and
backend arithmetic authorization remain unresolved until measured evidence is
written by their owning stages.

## Authoritative weights

Each Q8_0 block consists of the original binary16 scale bits `d` and 32
original signed int8 codes `q`. The mathematical source value is the exact
binary16 value of `d` multiplied by the integer `q`. No floating weight may be
requantized to manufacture an authoritative code.

The selected source-code decomposition is `high2_centered`. Let `u` be the
unsigned byte bit pattern of `q`, `p = u >> 6`, and let `s(p)` be
`64*p` for `p < 2` and `64*p - 256` otherwise. Then

```text
P2 centre = s(p) + 31.5
residual   = (u & 63) - 31.5
q          = P2 centre + residual              exactly in code units
W8         = W2 + R                            exactly after scale reuse
```

The three residual bands are nested signed centre displacements:

```text
D4/P4: 16 * bits_5_4 - 24    remaining radius 7.5 code units
D6/P6:  4 * bits_3_2 -  6    remaining radius 1.5 code units
Q8/P8:      bits_1_0 - 1.5   remaining radius 0
```

Concatenating P2 and all three source bands reconstructs every int8 bit pattern
exactly, including negative codes and quadrant boundaries. Bands are unsigned
cell selectors; their centre displacements are signed. There is no inferred
carry, saturation, or sign extension between independently packed bands.

## Row interval

For layer `l`, output coordinate `i`, selected experts in authoritative order
`S_l`, exact routing weights `rho`, exact DOWN inputs `x`, and exact non-routed
branch `z`, the R0 centre is

```text
h_hat_i = z_i + sum_e rho_e * (W2_e x_e)_i
```

For input blocks `b`, the proof radius is

```text
epsilon_i = sum_e abs(rho_e) * sum_b
              norm2(R_e,i,b) * norm2(x_e,b)
            + epsilon_arithmetic_i
```

Every norm decode must be greater than or equal to its exact reference. Every
multiplication, sum, radius, and final endpoint used by a certificate is
rounded outward. Independent expert/block tails are added in absolute value;
unloaded cancellation is never assumed.

At D4 and D6, the authenticated signed band contribution enters the centre and
only the unseen tail remains in the radius. Exact-block refinement follows the
same rule for fetched `(expert,input-block)` pairs. Survivor sets must be
nested; a growing set is a soundness failure.

## Sealing locations

Location E tests each expert output separately. Location A tests the ordered
routed aggregate. Location H, the primary method, tests `z` plus that aggregate.
Adding `z` changes the rounding-cell location and clearance; it is not residual
cancellation and is reported separately.

The target stored dtype and FTZ/DAZ behavior are **not assumed**. Gate A must
pin them. A coordinate seals only when its complete closed outward interval is
inside one exact authoritative rounding cell with correct midpoint openness,
ties-to-even, signed-zero, subnormal, and infinity behavior. Endpoint rounding
agreement alone is insufficient unless proved equivalent for that interval.

## Exact fallback and mixed vector

For every D6 survivor, the final band reconstructs all original Q8 codes. The
GPU must rerun the pinned authoritative Q8 row-dot operation, apply routing
weights in captured expert order, reduce experts in captured order, add `z` in
the pinned residual-add order, and store the target word. Separately rounded
`low_bit_dot + residual_dot` is not a backend-equality argument.

All 2,048 coordinates are partitioned exactly once into sealed and repaired
sets. Grade B2 requires an exact continuous mixed vector. Grade C additionally
requires bit-identical authoritative stored words under the pinned backend.
One missing, overlapping, nonfinite, falsely sealed, or mismatching coordinate
blocks the affected evidence grade.

## Evidence boundary

- Grade A observations diagnose captured backend tensors but are not universal
  certificates.
- Grade B/B1 may use exact offline Q8 values or exact activations and must be
  labelled non-deployable/continuous as applicable.
- Grade B2 may use only runtime values plus static proof metadata.
- Grade C additionally reproduces the backend operation and stored words.

CPU NumPy calculations are permitted only as labelled offline references. The
intended runtime assigns every expert dot, signed refinement, routed reduction,
residual add, and hidden-state repair to GPU kernels.

