# Reproduction

## Runtime

The completed run used:

```text
C:\Users\arian\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe
```

The recorded run used NumPy `2.3.5` and pandas `3.0.1`. The implementation
uses `unittest`; pytest, PyTorch, SciPy, and a third-party GGUF package are not
required. Exact package versions are also recorded in `environment.json`.

## Model

```text
C:\Users\arian\LLM_VRAM_project\Qwen3.6-35B-A3B-Q8_0.gguf
SHA-256 d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59
bytes 36,903,140,320
```

Set an override only to the same model/quantization when relocating it:

```powershell
$env:QWEN_Q8_GGUF_PATH = "C:\absolute\path\Qwen3.6-35B-A3B-Q8_0.gguf"
```

## Commands

```powershell
Set-Location "C:\Users\arian\LLM_VRAM_project\rankbounds_codex_pack_real_qwen_v2"
$py = "C:\Users\arian\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

& $py -m rankbounds.cli self-test
& $py -m rankbounds.cli inspect-model
& $py -m rankbounds.cli run-weight-stage `
  --output "runs\real_qwen_weight_pilot" `
  --layers "0,13,26,39" `
  --experts "0,1,31,63,127,191,254,255" `
  --codecs "high2_trunc,high2_centered,four_level_exact_residual"
```

The run writes all T00-T22 files. Header-only CSVs explicitly mean unavailable
because the activation-dependent stage is blocked; they are not zero-valued
measurements. The command recomputes the complete 36.9 GB model SHA-256 by
default; any development-only `--skip-hash-verification` run is marked
explicitly in `config_resolved.yaml`, `environment.json`, and `summary.json`.

## Future trace validation

```powershell
& $py -m rankbounds.cli trace-check `
  --manifest "C:\absolute\path\manifest.json" `
  --model-sha256 "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
```
