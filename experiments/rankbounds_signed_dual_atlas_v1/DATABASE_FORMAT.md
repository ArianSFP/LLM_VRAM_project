# Database format

All materialized proof records are immutable, checksummed, and rooted below
`databases/`. A record that already exists is reused only after its identity,
size, header, and payload checksums have been verified. A conflicting record
causes a fail-closed error; it is never overwritten.

## Exact interval dual rows

The pilot `T` and direct-`D` records use
`rankbounds-signed-dual-row-v1`. Each 512-coefficient row occupies exactly
12,288 bytes:

| 4-KiB page | Contents |
|---:|---|
| 0 | canonical JSON identity/provenance header and zero padding |
| 1 | 512 little-endian binary64 centre values |
| 2 | 512 little-endian binary64 absolute radii |

The componentwise interval `centre ± radius` contains the continuous
dequantized-Q8 dual row. The header records the model and source tensor
hashes, expert/candidate/competitor IDs, construction method, arithmetic
bound, payload hashes, and a whole-record checksum. Files are sharded first
by expert and then by row kind. A temporary `.partial` record is flushed and
atomically renamed only after construction completes.

This layout deliberately favours auditability over density. Its three-page
physical footprint must not be mistaken for the logical payload of a packed
progressive representation.

## Progressive signed representation

The implemented progressive codec derives nested power-of-two outward
intervals at 4, 6, 8, 10, 12, 16, 24, and 32 bits, followed by the exact
binary64 endpoint fallback. Each later stage stores a signed centre
correction and additional low-order information; earlier payload is not
reread. Per-block scale exponents, cumulative logical bytes, and residual L2
radii are accounted by the runtime study.

The pilot evaluates this codec from authenticated exact interval rows. It
does not yet persist a production-packed bitplane shard, so storage tables
label its complete-database numbers as projections rather than observed
files.

## Activation codebooks and scalar tables

Residual product-VQ models are stored beneath `codebooks/<model-id>/` with a
canonical metadata document, binary64 centre arrays, training-pool hash, and
model checksum.

Each materialized direct-`D` scalar table begins with a 4-KiB canonical JSON
header. For every VQ stage, binary64 centre and radius arrays are stored in
separate page-aligned regions. The header authenticates the codebook and
source dual-row checksums, every payload region, total length, and the
whole-record checksum. Nearest-codeword indices are proposals only; the
runtime proof includes the explicit activation residual and stored dual norm.

## Vocabulary tree

The full-vocabulary pilot uses fixed 32-coordinate folded-head blocks and
256-token leaves. Each 2048-dimensional node occupies six 4-KiB pages: one
header page, four centre pages, and one block-radius page. The complete
248,320-row tree has 970 leaves and 1,939 nodes in the selected layout.

Node records contain an actual folded vocabulary row as the centre plus
outward block-L2 radii that enclose every member row. Leaf radii are
constructed from streamed source rows; parent radii use an outward
triangle-inequality merge. Node headers and centre/radius payloads are
independently checksummed.

Separate page-aligned, checksummed metadata stores per-expert residual
Frobenius bounds used by the conservative expert tail. Runtime output-head
leaf reads and proof-metadata reads are accounted separately.

## Page accounting

Tables distinguish:

- static database bytes;
- logical payload bytes needed by the chosen proof stage;
- 4-KiB logical pages;
- 64-KiB extents;
- shared or unique physical pages where measured; and
- projection-only page counts where no physical read trace exists.

Cache-cold or cache-warm latency is reported only when it was actually
measured. Formula-based values remain explicitly labelled assumptions.
