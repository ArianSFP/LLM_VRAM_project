# Observed proof-record I/O microbenchmark

This run measured complete immutable proof-record reads selected from
8 deterministic validation tokens. Every measured dual row passed
its payload and whole-record checksums. Every scalar table additionally matched
the checksum and identity of its source direct-D row.

The byte counts are exact bytes returned to this Python process by explicit
`os.read` calls. They are not physical NVMe bytes. Windows may have satisfied
either timing from its cache, and no cache was forcibly flushed. Therefore the
first-read column is a best-effort process-local observation, while the second
column is an immediate warm reread.

Logical 4-KiB page and 64-KiB extent counts are derived from each complete file
span. They are layout traffic, not device telemetry. Filesystem/directory-index
bytes and physical device reads were unavailable and are left blank rather than
estimated.

Construction rates in `database_build_cost.csv` are supplements derived only
from terminal run summaries. The dual checkpoint resume test re-submitted one
identical row, observed `created=false`, and verified unchanged size, mtime, and
SHA-256.
