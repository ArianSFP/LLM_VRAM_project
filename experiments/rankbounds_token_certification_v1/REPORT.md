# Progressive rank-band token-certification report

## Outcome

Primary verdict: **SCIENTIFICALLY BLOCKED**.

The completed held-out result is Grade A candidate agreement for a **final-selected-expert-down-only** shadow. It is not a whole-model or whole-shadow evaluation. No Grade-C rigorous suffix-certificate rows were assembled, so certification rates, false-certificate counts, certificate ranks, slack, bounds, and certification economics are unavailable—not zero.

The selected 16-bit coefficient format is **`int16_row_scaled`** (signed int16 values with row scales), not IEEE float16.

## Evidence separation

| Grade | Role in this report |
|---|---|
| A — `empirical_shadow_agreement` | Held-out candidate agreement only; no certificate claim. |
| B — `nominal_vjp_oracle` | Nominal directional diagnostic only when corrected-definition rows are present; never a certificate. |
| C — `rigorous_suffix_certificate` | Unavailable; no rigorous token-certificate claim is made. |
| D — `empirical_capture_backend_certificate` | Trace, callback, backend, and resource diagnostics; no universal analytical claim. |
| E — `production_backend_validated` | Unavailable pending post-upgrade production recertification. |

## Candidate agreement (Grade A)

| Split | Rank | Tokens | Correct | Agreement |
|---|---:|---:|---:|---:|
| validation | 0 | 32 | 32 | 100.00% |
| validation | 2 | 32 | 32 | 100.00% |
| validation | 4 | 32 | 32 | 100.00% |
| validation | 8 | 32 | 32 | 100.00% |
| validation | 16 | 32 | 32 | 100.00% |
| validation | 32 | 32 | 32 | 100.00% |
| validation | 64 | 32 | 32 | 100.00% |
| test | 0 | 32 | 32 | 100.00% |
| test | 2 | 32 | 32 | 100.00% |
| test | 4 | 32 | 32 | 100.00% |
| test | 8 | 32 | 32 | 100.00% |
| test | 16 | 32 | 32 | 100.00% |
| test | 32 | 32 | 32 | 100.00% |
| test | 64 | 32 | 32 | 100.00% |

These rates compare the rank-corrected final-down-only candidate against the authoritative Q8 greedy token. They must not be reported as unconditional or conditional certification.

## Direct answers to the 24 report questions

### 1. At ranks 0, 2, 4, 8, 16, 32, and 64, what is target-token agreement?

Grade-A target-token agreement is reported for validation and untouched test sequences at every requested rank. This is a final-selected-expert-down-only shadow result, not a whole-shadow or token-certificate result.

### 2. At those ranks, what is the unconditional rigorous certification rate?

Unavailable: no held-out Grade-C rigorous_suffix_certificate rows were assembled; a Grade-A candidate match is not a token certificate

### 3. What is the conditional certification rate given a correct candidate?

Unavailable: conditional certification requires issued Grade-C certificates; only Grade-A candidate correctness was measured

### 4. Were there any false certificates?

Unavailable: zero certificates were issued, so a genuine-run false-certificate count/rate was not measured; bookkeeping false_issued=0 is not a soundness rate

### 5. What fraction certifies at rank 0, 8, 16, 32, and 64?

Unavailable: no held-out Grade-C rigorous_suffix_certificate rows were assembled; a Grade-A candidate match is not a token certificate

### 6. What are the p50, p90, and p99 first-certification ranks?

Unavailable: no token certified at any evaluated rank because no Grade-C certificate procedure was executed

### 7. What are the p10, p50, and p90 certificate slacks?

Unavailable: strict certificate slack was not computed without a complete Grade-C full-vocabulary bound

### 8. How tight are the bounds relative to actual margin error?

The screening Grade-B mean nominal-bound/local-linearized-error ratio is 150.807x. At rank 64 the median ratio is 62.334x; the mean bound is 6.119 versus mean shadow margin 3.917; 3/32 tokens clear both K=2 inequalities and 11/64 pairs clear, with 0 token-level gain over rank 0. Rigorous Grade-C bound tightness is unavailable.

### 9. How much better is the nominal directional oracle than the rigorous bound?

A post-test top-2 screening-only Grade-B nominal diagnostic is available, but the nominal-versus-rigorous gap is unavailable without matching Grade-C bounds.

### 10. Which error term dominates?

The omitted residual tail dominates the attested Grade-B nominal screen; at rank 64 its mean share of the nominal bound is 99.9886%. A complete Grade-C error budget for nonlinear, router, vocabulary-tail, and authoritative-backend uncertainty is unavailable.

### 11. Does token-directed primal-dual basis learning outperform activation PCA, residual SVD, and the previous joint basis?

Unavailable: the held-out main run used only activation PCA; no matched primal-dual, residual-SVD, joint-greedy, dual-PCA, random, or certificate-greedy Grade-B or Grade-C comparison exists

### 12. How many tight competitors are normally required?

Unavailable: no full-vocabulary Grade-C certificate measured the number of tight competitors required

### 13. How often does the vocabulary tail block certification?

Unavailable: no Grade-C full-vocabulary tail elimination was executed

### 14. How often does router uncertainty block certification?

Unavailable: the final-down-only Grade-A scope held the authoritative route exact; it did not measure or certify an uncertain router

### 15. Which tokens, domains, and layers are hardest?

There were no Grade-A rank-64 candidate disagreements on the untouched test split; domain-specific agreement rates are available. Hard certificate layers are unavailable because no rigorous suffix was certified.

### 16. Does final-down-only approximation certify substantially more easily than approximating gate/up/down together?

Unavailable: only final-selected-expert-down approximation was evaluated; no matched gate/up/down Grade-C run exists

### 17. How quickly does certification degrade as certified suffix depth grows?

Unavailable: no Grade-C certified suffix-depth sweep was executed

### 18. How quickly does it degrade with speculative token depth?

Unavailable: no rigorous accumulated-state or speculative-depth certificate was executed

### 19. How many bytes and CPU operations are consumed before certification?

Unavailable: no CPU repair-relay measurements were assembled; capture resource counters do not measure certification-before-CPU or state catch-up

### 20. What fraction certifies before the CPU authoritative verifier completes?

Unavailable: no CPU repair-relay measurements were assembled; capture resource counters do not measure certification-before-CPU or state catch-up

### 21. Does certification avoid CPU work, or merely hide its latency?

Unavailable: no CPU repair-relay measurements were assembled; capture resource counters do not measure certification-before-CPU or state catch-up

### 22. How long until the authoritative state checkpoint is restored?

Unavailable: no CPU repair-relay measurements were assembled; capture resource counters do not measure certification-before-CPU or state catch-up

### 23. Does a codebook improve certificate cost after all metadata is counted?

Unavailable: the tested activation-PCA, final-down-only, K=2 Grade-B screen cleared both inequalities for only 3/32 tokens at rank 64, with 0 token-level gain over rank 0; the stop rule therefore precluded a codebook, so no codebook cost comparison exists

### 24. Is the method worth pursuing after the machine upgrade?

A post-upgrade recertification is scientifically useful, but the present experiment does not establish that the method is worth deploying or economically pursuing.

## Verdicts

- Candidate quality: **STRONG**
- Token-directed rank geometry: **INEFFECTIVE** — applies only to the tested activation-PCA, final-down-only, validation K=2 continuous-float64 surrogate screen; it is not a verdict on every token-directed basis or a certificate
- Rigorous certification: **BLOCKED**
- CPU relay systems value: **NOT MEASURED**

**SCIENTIFICALLY BLOCKED**
