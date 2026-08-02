# Economic contract

The primary objective is complete proof traffic per validation token:

```
coarse norm metadata
+ survivor-only finer norms
+ D4 rows actually fetched
+ D6 rows actually fetched
+ exact-D rows actually fetched
```

Work stops as soon as the analytical interval certifies the token. Bytes from
later stages are not charged. Validation operating points must be compared by
the distribution of this complete total, not by coarse survivor count alone.

## Repair baselines

The authoritative final-layer routed down tensor is Q8_0 with 34 bytes per 32
values. One expert slice contains 1,048,576 values and occupies 1,114,112
bytes; eight selected expert slices occupy exactly 8,912,896 bytes. This
baseline can produce a hidden-state repair, unlike the proof database.

The declared six-bit residual comparison has:

```
raw coefficients: 8 x 2,048 x 512 x 6 / 8 = 6,291,456 bytes
scales:           8 x 8                         =        64 bytes
logical total:                                         6,291,520 bytes
```

Each expert is an independently aligned record of 786,440 bytes, so 4-KiB
page rounding yields 193 pages/expert and 6,324,224 bytes for eight experts.
This is a declared packed comparison representation, not an authenticated
tensor already stored in the GGUF. It excludes proof interval metadata.

## Gates

The research traffic gate requires median complete proof traffic at most
16 MiB/token and p95 at most 64 MiB/token, alongside the mathematical and
fallback conditions. The stronger economic comparisons are reported
separately:

- median proof traffic below 8,912,896 bytes (complete selected Q8_0 down);
- median proof traffic below 6,291,520 logical bytes (declared six-bit
  residual including its eight scales).

Ratios state whether logical or page-rounded quantities are compared. Proof
bytes do not imply state repair, so beating a repair baseline is an economic
traffic comparison only.
