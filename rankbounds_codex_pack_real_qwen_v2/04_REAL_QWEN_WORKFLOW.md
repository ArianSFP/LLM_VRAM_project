# Real-Qwen Workflow

## 1. Discover and pin the model

Resolve the Q8 GGUF from, in order:

1. `QWEN_Q8_GGUF_PATH`;
2. repository configuration;
3. known local model directories;
4. an explicit blocker if absent.

Record:

- absolute path;
- file size;
- SHA-256;
- GGUF version;
- model architecture metadata;
- all tensor quantization types.

Do not silently select a non-Q8 file.

## 2. Tensor inventory

Discover the actual routed-expert gate/up/down tensor names and orientations. Verify:

- layer count;
- expert count;
- gate/up/down shapes;
- tensor ordering and transpose conventions;
- quantization/block type;
- encoded bytes and bits/weight.

Create `tables/T01_tensor_inventory.csv` before training any codebook.

## 3. Exact Q8FP2 decomposition

For each Q8 block:

1. read source integer codes and scales;
2. derive the candidate two-bit base;
3. derive exact residual representation;
4. reconstruct the source Q8-dequantized values;
5. verify zero mismatches under the declared contract;
6. report residual norms and encoded residual bytes.

Run all base codecs on a representative real subset before selecting the primary codec.

## 4. Real trace capture

Prefer a trace-only backend build or existing instrumentation that records the exact inputs and outputs needed by the offline evaluator.

A trace-only modification is permitted after standalone tests pass, provided:

- it is isolated behind a compile/runtime flag;
- it does not alter normal execution when disabled;
- it is not used for performance measurements;
- tensor semantics and dtypes are documented;
- output is sharded and checksummed.

Capture, for every selected expert occurrence:

- exact gate/up input activation;
- expert ID;
- exact routing weight;
- Q8 gate output;
- Q8 up output;
- exact materialized SwiGLU intermediate;
- Q8 down output;
- routed aggregate output.

If the backend does not materialize an intermediate, instrument at the actual semantic boundary or define a new explicit prototype contract and label it clearly.

## 5. Offline replay validation

Before rank experiments, replay captured projections offline using the source Q8 codes/scales.

Compare offline and captured outputs using:

- exact bit match;
- ULP difference;
- absolute/relative difference;
- per-layer and per-projection distributions.

If they differ:

1. identify dequantization, layout, accumulation, or rounding cause;
2. reproduce backend semantics if practical;
3. otherwise derive a conservative arithmetic envelope;
4. do not proceed with unsound zero-envelope assumptions.

## 6. Pilot experiment

Use real data only:

- all layers;
- selected experts from at least 256 committed tokens;
- train/validation/test split by sequence;
- ranks 0, 4, 8, 16;
- coefficient precision 8 and 32 bits;
- activation PCA, residual SVD, and joint fixed basis.

The pilot answers whether the bound is useful before tree training.

## 7. Tree experiment

If the pilot is not clearly unpromising:

1. train global rank-4 trunks;
2. train four rank-4 branches;
3. train two rank-8 leaves per branch;
4. compare oracle, projection-only, and preview selectors;
5. evaluate only on held-out sequences;
6. produce the diagnostic tables.

## 8. Scale-up order

Scale in this order:

1. one real layer, several genuine experts;
2. four representative layers;
3. all 40 layers on pilot traces;
4. larger trace set;
5. optional standalone GPU timing kernels;
6. only then consider production integration.

## 9. Blocker behavior

If blocked, create `BLOCKED_REAL_QWEN.md` containing:

- missing resource;
- exact command attempted;
- files/paths inspected;
- implemented components that are still valid;
- next concrete action required.

Do not replace a blocked real experiment with synthetic performance claims.
