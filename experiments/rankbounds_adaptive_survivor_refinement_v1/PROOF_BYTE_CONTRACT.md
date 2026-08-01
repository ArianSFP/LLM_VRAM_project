# Proof-byte contract

## Scope

Proof traffic is the static, authenticated metadata that the certificate must
read for one runtime token. The accounting is exact integer accounting. It is
not a bandwidth benchmark and it does not claim that a proof repairs hidden or
KV state.

The runtime already has the shadow model's base scores, shadow candidate ID,
selected expert IDs, routing weights, and the eight 512-value down inputs.
Those values are not charged again as proof-database payload. Arithmetic using
them is charged as operations.

## Logical and physical traffic

Logical bytes count only bytes consumed from a proof representation. Physical
traffic is reported separately for 4-KiB pages and 64-KiB extents. Independent
expert-major records are rounded independently. A packed route bundle is
rounded once only when that layout is explicitly constructed or simulated.

The source width-512 accounting is reproduced exactly:

```
248,319 competitors × 8 experts × 1 norm × 4 bytes = 7,946,208 bytes
248,320 vocabulary rows × 2 binary64 base-score endpoints = 3,973,120 bytes
total = 11,919,328 bytes
```

The second term duplicates shadow output already present at runtime. The
corrected width-512 proof-database charge is therefore 7,946,208 logical bytes.
No unreported header, checksum, scale, index, or alignment bytes are embedded
in that logical total. Those fields are zero in the source logical table and
are considered separately by the page-layout experiment.

At width 32, the corresponding identity is:

```
248,319 × 8 × 16 block norms × 4 bytes = 127,139,328 bytes
duplicated base-score endpoints = 3,973,120 bytes
source total = 131,112,448 bytes
```

## Direct-D records

The authenticated source format uses one eight-byte scale per expert row:

- D4: `ceil(512 × 4 / 8) + 8 = 264` bytes/expert, or 2,112 logical bytes/survivor.
- D6: `ceil(512 × 6 / 8) + 8 = 392` bytes/expert, or 3,136 logical bytes/survivor.
- DEXACT: binary64 lower and upper endpoints, `512 × 16 = 8,192`
  bytes/expert, or 65,536 logical bytes/survivor.

The D6 charge is an independent complete six-bit fetch, matching the source
cascade's conservative convention rather than charging only two delta bits.

## Fail-closed rules

- Runtime-resident values are never silently charged as proof bytes.
- Conversely, static metadata reads are never replaced by operation counts.
- Logical traffic and page-rounded traffic are never conflated.
- A tiny independently addressed scalar is page-rounded only under a layout
  that really requires a separate page.
- Perfect packing is used only for an explicit packed-layout projection.
- Target labels, target logits, and completed hidden corrections are not proof
  inputs and are absent from this accounting path.

