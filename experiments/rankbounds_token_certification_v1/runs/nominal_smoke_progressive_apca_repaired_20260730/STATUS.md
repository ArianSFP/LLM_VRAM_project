# Run status

Status: `failed_low_memory_retry_pending`

The first nominal-oracle attempt stopped without producing evidence rows.
While the authenticated 128-position target capture was resident, the
diagnostic path unnecessarily entered full-vocabulary certificate code and
could not allocate a 64 MiB temporary array.

This is not a nominal-oracle result and is not counted as a zero. The retained
configuration and basis make the failure reproducible. A corrected
shadow-only nominal path will be run under a new immutable run ID.
