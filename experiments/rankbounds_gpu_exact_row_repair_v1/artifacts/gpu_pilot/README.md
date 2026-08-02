# Runpod GPU pilot package

Status: prepared locally, not executed. The user powered the pod off before
the pilot launch; no remote process or tmux session remains.

The compact `l38_l39_selected_q8.npz` package contains the authenticated
selected Q8 rows, exact captured DOWN activations, route order/weights, shared
branch, residual stream, and backend reference tensors for layers 38 and 39.
Its manifest authenticates the NPZ, every array, source trace, model identity,
and every selected expert slice. Host preparation performs only static row
packing; it contains no expert matrix arithmetic.

The four remote payloads and their exact hashes are frozen in
`staging_manifest.json`. Before reconnecting, the complete non-network audit
can be repeated with:

```powershell
python -B src\audit_gpu_pilot_package.py --output artifacts\gpu_pilot\local_dry_audit.json
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\stage_runpod_gpu_pilot.ps1 -DryRun -Launch
```

When a pod is available, authenticate, stage, and launch with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\stage_runpod_gpu_pilot.ps1 -Launch -RunId runpod-gpu-pilot-20260802-01
```

The exact remote launch performed by that wrapper is:

```bash
tmux new-session -d -s gpu-exact-row-pilot \
  'bash /workspace/projects/rankbounds_gpu_exact_row_repair_v1/scripts/run_runpod_gpu_pilot.sh runpod-gpu-pilot-20260802-01'
```

After the session exits successfully, retrieve into a new fail-closed local
run directory with:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\retrieve_runpod_gpu_pilot.ps1 -RunId runpod-gpu-pilot-20260802-01
```

The expected runtime is under ten minutes on the last observed RTX PRO 4500
Blackwell. The PyTorch code performs expert dots, routed reduction, blockwise
bounds, float32 cell tests, mask compaction, and sparse complete-Q8 continuous
fallback only on CUDA. It fails closed if CUDA is absent.

The results are deliberately labelled `GRADE A GPU numerical diagnostic`.
The CUDA float64 norm reductions use a final `nextafter` expansion but are not
a directed-rounding proof, and the PyTorch multi-kernel timings are not
production-throughput measurements. Complete Q8 codes are staged once in this
bounded pilot, so D4/D6 DMA traffic is not measured.
