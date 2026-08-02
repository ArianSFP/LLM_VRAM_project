# Search contract

The bounded-memory sequential scan is authoritative for Grade B2 search. It
covers vocabulary IDs `0..248319` exactly once, preserves the candidate until
tie semantics have been evaluated, uses strict positive lower margins, emits
every survivor, and checksums every chunk.

Threshold, MaxScore, WAND, Block-Max WAND, cone-tree, hull, and polyhedral
methods are permitted to prune only with outward valid upper bounds. Signed
factor columns use descending lists for positive query coefficients and
ascending lists for negative coefficients. Residual-radius terms are
nonnegative upper contributions.

An index may issue a certificate only after its survivor set is identical to,
or a conservative superset of, the complete sequential scan. A heuristic hull
or nearest-cell lookup is proposal-only. Atlas membership is independently
checked and a wrong proposal fails closed.

