# Signed Dual Atlas Experiment Report

## Outcome

The experiment completed a genuine train/validation pilot and failed its
predeclared validation gate. Signed direct-D records are useful for small
competitor sets, but the implemented atlas, scalar lookup, and
full-vocabulary tree do not turn that local geometry into an economical token
certificate. New-method test tensors remain closed.

- Source checkpoint: `agent/rankbounds-affine-certificate-v1` at `34ae6a40dc324236ec9b97fc7a7a88c9338aa351`
- Model SHA-256: `d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59` (verified)
- Corpus: 8 train / 4 validation / 4 closed test sequences; 64 / 32 / 32 positions
- Baseline reproduction: **PASS** (10/10 required facts)
- Continuous folded-head algebra: **VALID** on 96/96 genuine train/validation positions
- Grade-B2 full-vocabulary certificate established: **FALSE**
- Validation gate passed: **FALSE**
- Test opened: **FALSE**
- Containment failures / false certificates: **0 / 0**

The shadow rank-0 candidate agreed with the continuous target on 31/32
validation positions. Direct-D cleared the selected top-2 and top-8
competitors on all 31 correct-candidate positions, but the sound vocabulary
tree certified 0/32 because every one of the other 248,319 rows survived.

## Primary measurements

| Measurement | Genuine validation result | Scope |
|---|---:|---|
| Direct-D top-8 clear at 4 bits | 26/32 | Grade B, incomplete vocabulary |
| Direct-D top-8 clear by 6 bits | 31/32 | Grade B, incomplete vocabulary |
| Direct-D top-8 K=8 payload, median / p95 | 36,864 / 39,936 B | Grade B |
| Best scalar codebook clear | 18/32 at 69,632 B | Grade B, top-2 only |
| Exact-route atlas hit / certificate | 0/32 / 0/32 | Grade B, top-8 only |
| Signed-block operating point | 31/32 | Grade B, top-2 only |
| Full-vocabulary tree certificate | 0/32 | no Grade B2 |
| Combined payload, median / p95 | 592,239,616 / 592,268,544 B | full search, unresolved |
| Exact-D called / certified there | 1/32 / 0/32 | scoped cascade diagnostic |
| Expert-weight fallback required / executed | 1/32 / 0/32 | scoped cascade diagnostic |
| CPU exact repair required | 32/32 | unconditional final relay |

## Direct answers

1. **Does continuous RMSNorm cancel?** Yes. The denominator is finite,
   strictly positive, and common to all vocabulary rows; the folded and
   explicit continuous argmax agreed on 96/96 genuine train/validation rows.
2. **Is there an output bias or blocking operation?** No output-head bias was
   found in the GGUF tensors or 96 inspected graph records. No other
   continuous-head operation prevents folding. Dynamic Q8 is a separate
   authoritative-backend problem.
3. **How accurately and cheaply can T rows be stored?** The exact fallback
   stores a binary64 centre plus proven outward endpoints in a 12-KiB aligned
   record. The pilot generated 5,540 authenticated T rows. A complete aligned
   4-bit T planning database projects to 0.236817 TiB; exact endpoints project
   to 0.710450 TiB.
4. **Is direct D tighter or smaller than separate T?** All 6,108 exact
   direct/separate enclosures overlapped. Direct D was strictly tighter in all
   5,980 rows having a deployable 4-bit comparison: the median/p95/max radius
   ratio is 0.637598/0.762326/0.883202. Runtime needs eight D records per
   expert for K=8 rather than candidate plus eight T records, but complete
   specialised D storage is much larger: 1.894538 TiB for aligned K=8 versus
   0.236817 TiB for complete T.
5. **What precision is normally sufficient?** Six bits cleared every correct
   validation candidate over both tested K=2 and K=8 dictionaries: 26/32
   cleared at 4 bits and the other five correct candidates cleared at 6 bits.
   This is incomplete-vocabulary Grade B evidence.
6. **How many tokens certify at 4/8/12/16 bits?** Complete-vocabulary
   certificates are 0/32 at every precision. Scoped K=8 clearance is 26/32,
   31/32, 31/32, and 31/32 respectively.
7. **How often are exact dual rows required?** The selected cascade called
   exact D on 1/32 tokens (3.125%) and certified zero tokens at that stage.
   This is a scoped top-K fallback rate inferred from authenticated K=8
   progressive-row flags, not a deployable certificate rate or a per-row
   exact-fallback I/O measurement.
8. **How often are higher-precision expert weights required?** Required for
   1/32 tokens (3.125%) after exact D failed, but not executed because the
   experiment retained CPU repair and the full-vocabulary proof had already
   failed.
9. **Do activation codebooks reduce runtime reads?** No. The best tested
   clearance was 18/32 at 69,632 B/token; direct-D K=2 achieved 31/32 at a
   9,216-B median. Full-record I/O was also worse for both scalar variants.
10. **How many residual-VQ stages are needed?** Four stages minimized the
    tested reconstruction residual, but even four stages cleared only 18/32
    for the best codebook. No useful certifying depth was found.
11. **Does a train-only atlas generalise?** No for the tested exact-route
    atlas: 63/64 train cells were valid, but validation retrieval,
    containment, and certification were all 0/32. All 32 wrong proposals
    failed closed.
12. **How route-specific must it be?** Exact route matching was too specific:
    validation shared no usable route/candidate cell. Route-cluster,
    candidate-only, and codeword-atlas variants were not completed, so their
    optimum specificity remains unmeasured.
13. **Can the vocabulary tree eliminate all rows cheaply?** No. The sound
    tree eliminated zero nodes and zero exact rows; 248,319 competitors
    survived for every token.
14. **How many nodes/pages per token?** All 1,939 nodes were visited per token;
    median tree traffic was 144,566 logical 4-KiB pages (564.711 MiB).
15. **Which competitors dominate?** None could be isolated: the conservative
    tail bound left every competitor rank alive at every level.
16. **Does adaptive signed-block refinement approach the width-one oracle?**
    It achieved 31/32 scoped top-2 clearance with width 64 and
    deficit-reduction-per-byte scheduling, at 5,376/28,928 B median/p95 per
    token. In the selected cascade it ran on 14 tokens and cleared 13. It did
    not establish a full-vocabulary certificate.
17. **What is the best action cascade?** For the measured geometry: direct-D
    4-bit, then 6-bit correction, selective signed blocks, exact D, and CPU
    exact repair. The tested atlas and scalar stages add no advantage, and
    the current vocabulary tree should be skipped until its tail bound is
    fundamentally tightened.
18. **What is the complete static NVMe requirement?** The actual K=8 dual
    pilot is 143,130,624 B (136.5 MiB; 5,540 T plus 6,108 D rows); the combined
    pilot footprint is 305,752,000 B. Complete aligned direct-D projections
    are 0.473635/1.894538/7.578154/15.156308/30.312616 TiB for
    K=2/8/32/64/128. Exact-endpoint K=128 is 90.937616 TiB. Complete K=8
    scalar tables project to 0.710--7.815 TiB for complete T and
    5.684--62.520 TiB for complete direct D across the declared planning
    layouts. The observed train-only atlas reports 3,407,872 static bytes;
    its 64-cell page-layout planning placeholder is 3,674,112 B. The full
    route-feature vocabulary-tree planning placeholder is 14,239,641,600 B.
    No complete layout was selected for construction because validation
    failed the gate.
19. **What is the median/p95 proof payload?** The complete attempted cascade
    used 592,239,616/592,268,544 B (564.804/564.831 MiB). Before the tree it
    used 101,376/130,304 B, but that smaller prefix was not a vocabulary
    certificate.
20. **Does the database beat final-down residual transfer?** Only for scoped
    top-K screening: K=8 direct D is about 171x smaller than the 6,291,456-B
    six-bit residual transfer. The full-vocabulary attempt is about 94x
    larger and still certifies nothing, so the end-to-end answer is no.
21. **Does it beat exact dual-row fallback?** Progressive D usually avoids
    exact D for top-K, but neither representation solves vocabulary
    elimination. Scalar tables are worse than direct D, and the full tree
    dominates all traffic.
22. **Can authoritative dynamic-Q8 codes be certified without exact
    normalization?** Exact-real scale invariance and threshold/tie cases pass
    controlled tests, but genuine backend code/scale branching was not run.
23. **How many dynamic-Q8 blocks need branching?** Not measured on genuine
    validation states.
24. **Does MTP prefetch help?** Not evaluated; no suitable genuine MTP
    proof-page trace was available.
25. **Should the complete database be built?** No. The local signed geometry
    is real, but the atlas, scalar lookup, and vocabulary elimination path do
    not justify a multi-TiB build.
26. **Recommended next step?** CPU exact-repair relay. A future proof attempt
    should begin with a materially tighter full-vocabulary tail formulation,
    not database enlargement or Grade-C work.

## Storage and I/O

The K=8 dual pilot took 2,786.508 s for 11,648 records (about 4.18 rows/s).
At that mixed audit-first rate, a complete T build is roughly 176 days and a
complete K=8 direct-D build roughly 3.86 years on one equivalent build path;
these are crude extrapolations, while the exact MAC and layout projections are
in `database_build_cost.csv`.

The validation-only I/O sample authenticated 384 reads with zero checksum
failures. Exact-D full-row reads used 196,608 application bytes and 48 logical
pages/token in the sampled layout. Scalar full-record reads used
1,114,112 B/272 pages (block-8/K16) or 2,162,688 B/528 pages
(block-16/K64). First-read timings are best effort only because the OS cache
was not forcibly flushed and physical NVMe byte counters were unavailable.

## Verdicts

- Continuous head folding: **VALID**
- Signed dual representation: **MARGINAL**
- Activation codebook: **INEFFECTIVE**
- Proof atlas: **INEFFECTIVE**
- Vocabulary tree: **INEFFECTIVE**
- Authoritative dynamic-Q8: **NOT_YET_JUSTIFIED**
- Primary verdict: **ECONOMICALLY INEFFECTIVE**

`PROMISING` is not assigned: the required genuine validation,
complete-vocabulary coverage, pre-exact-fallback savings, and authoritative
path have not all been demonstrated. The negative verdict is economic, not a
soundness failure.
