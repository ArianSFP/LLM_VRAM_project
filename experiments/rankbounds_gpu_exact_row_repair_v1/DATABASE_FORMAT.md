# Database format

Status: concrete version-1 logical format and physical-layout candidates. No
large database has been built, and page figures must not be reported as
measurements until a packed pilot is authenticated.

## Q8_0 and nested residual representation

One authoritative Q8_0 block is exactly 34 bytes:

```text
offset  size  meaning
0       2     original IEEE binary16 scale bits
2       32    original signed int8 source codes
```

A 512-coefficient expert row has 16 blocks and is 544 bytes standalone. The
resident P2 representation keeps 2 bits per coefficient (128 bytes per row)
and the 32 scale bytes. The residual database keeps the remaining six source
bits as three independent 2-bit streams:

```text
stream      source bits     bytes / expert row    cumulative precision
D4          5:4             128                   P4
D6          3:2             128                   P6
Q8-final    1:0             128                   P8
all bands   5:0             384                   exact residual
```

The exact signed centre rules are frozen in `config/residual_stages.json`.
Scales are never duplicated in a refinement row. The final band plus resident
P2 and cached D4/D6 reconstructs the source Q8 row; the GPU then performs the
authoritative Q8 row dot.

## Stream header

Version 1 uses one 8-byte expert-stream header. The new database builder shall
encode it as little-endian:

```text
u16 magic = 0x5231
u8  version = 1
u8  band_mask (bit 0 D4, bit 1 D6, bit 2 Q8-final)
u16 layer
u16 routed_expert
```

Geometry, source tensor SHA-256, model SHA-256, payload length, per-stream
SHA-256, and layout are authenticated in the enclosing manifest. A monolithic
six-bit stream has one header per expert. Three independently addressable band
files have three headers per expert. This distinction is never hidden.

For eight selected experts in one layer:

```text
coefficient-only six-bit payload = 8 * 2048 * 512 * 6/8
                                 = 6,291,456 bytes
authenticated-format overhead    = 8 experts * 8 bytes
complete six-bit baseline        = 6,291,520 bytes
split-band representation        = 6,291,648 bytes
complete standalone Q8_0         = 8 * 2048 * 16 * 34
                                 = 8,912,896 bytes
```

Across 40 layers, the monolithic six-bit baseline is 251,660,800 bytes and the
Q8 baseline is 356,515,840 bytes per token. These are geometry/format
derivations, not observed traffic.

## Row addressing and indexes

Rows have fixed stride. No inline row header is needed: `(layer, expert, row,
band)` determines the byte offset. The 2,048-bit ambiguity mask and stable row
list are generated on GPU. Accounting nevertheless charges a configurable
4-byte coordinate descriptor for each sparse stage, so descriptors cannot
silently disappear. DMA is padded to at least 128 bytes.

Every reported transfer separates:

- coefficient payload bytes;
- stream headers, indexes, and record alignment;
- unique requested bytes;
- distinct 4-KiB pages and their bytes;
- distinct 64-KiB extents and their bytes;
- useful-byte fraction and read amplification.

## Candidate layouts

`row_major_by_expert` stores all 2,048 fixed-stride rows for one expert before
the next expert. It minimizes database complexity but one aggregate coordinate
typically touches eight distant pages.

`tile_major_by_expert` groups 32 rows behind a 64-byte tile header and aligns
tiles to 4 KiB. It favors tile-dense ambiguity but can amplify isolated rows.

`aggregate_coordinate_bundle` stores the same output coordinate for all eight
route slots contiguously. A D4/D6/final bundle is 1,024 bytes before page
effects; a complete six-bit bundle is 3,072 bytes. Because selected expert IDs
vary per token, this layout requires route-specific packing or indirection.

`route_bundle` is a cache/build variant of aggregate bundles keyed by the
ordered selected-expert tuple. It may improve reads but can make static storage
unbounded; deduplication and measured route reuse are mandatory.

D4/D6/Q8 co-location is evaluated in two forms: separate stage streams for
minimum early traffic, and one 384-byte residual row for one-shot fallback.
The chosen format must minimize complete metadata + refinement + exact-row
physical traffic, not ambiguity alone.

## Static DOWN-only storage

For all 40 layers and 256 routed experts, there are 10,737,418,240 DOWN
coefficients and 335,544,320 Q8 blocks. Excluding filesystem allocation and
optional indexes:

```text
Q8_0 DOWN matrices               11,408,506,880 bytes
resident P2 + scales + headers    3,355,525,120 bytes
six-bit residual + headers        8,053,145,600 bytes
three split residual bands        8,053,309,440 bytes
```

Norm databases, codebooks, offsets, filesystem allocation, and page/extent
padding are separate Pareto components and must be added from built files.

