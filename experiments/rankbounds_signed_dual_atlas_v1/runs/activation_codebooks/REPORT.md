# Genuine activation residual-PQ/RVQ study

This run trained six pooled selected-expert activation codebooks on exactly
512 genuine train `x_down` vectors and evaluated 256 genuine validation
vectors. The explicit folded-head allowlist was used; test was not opened and
no target/candidate/competitor label field was consumed.

- Models: 6
- Validation residual rows: 5632
- Progressive aggregate rows: 22
- Containment failures: 0
- Static codebook database bytes: 4208441
- Measured first-build seconds (sum by model): 19.936182
- Total run seconds: 17.794764

The lowest validation median residual upper-ratio in this frozen grid was
`activation_rpq_b008_k0016_s04_i06_seed20260730` at RVQ depth 4:
median `0.47787412`, p95
`0.69837074`, with
128 compact logical index bytes/vector.

This is Grade-B nominal activation reconstruction geometry only. Nearest
codewords are proposals; correctness comes from explicit residual intervals.
No D-row scalar lookup tables were built, no token margins or full-vocabulary
bounds were evaluated, and no certificate claim is made.
