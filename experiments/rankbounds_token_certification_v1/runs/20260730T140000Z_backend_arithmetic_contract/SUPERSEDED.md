# Superseded backend-bound interpretation

This run remains a valid bit-exact raw-F32 reference comparison, but it must
not be used as the backend envelope for a shadow evaluated on dynamic q8(x).
Its reported activation-quantization term
`sum_i |W_i| |x_i-q8(x)_i|` is shared target semantics in that shadow.

Use the corrected run
`20260730T144000Z_backend_shared_q8_contract_v2`, which reports the shared-q8
target-backend envelope and raw-x reference envelope separately.  The
intermediate `20260730T143000Z_backend_shared_q8_contract` run is also
superseded.
