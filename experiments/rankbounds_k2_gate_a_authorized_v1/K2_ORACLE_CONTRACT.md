# Genuine K=2 oracle contract

Status: `factory_implementation_tested_but_scientific_token_not_authorized`.

The factory authenticates fixed A0/A1/cache/A2 paths, reconstructs all genuine arrays from immutable trace/F0/GGUF sources, checks exact dtype/shape/hash/bytes, recomputes `q_selected = route_weight * q_aggregate` bit-exactly, binds GGUF Q8 codes/scales and rejects caller-supplied alternatives. Controlled adversarial tests pass.

No scientific token or record was produced because cache alignment failed before Gate A2. All Grade-B1 CSVs remain explicitly unavailable.
