[CmdletBinding()]
param(
    [string]$Alias = 'runpod-llm-vram',
    [string]$RemoteWorkDir = '/workspace/projects/rankbounds_k2_signed_directional_v1',
    [ValidateRange(1, 64)][int]$Jobs = 8
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

if ($Alias -notmatch '^[A-Za-z0-9._-]+$') { throw 'Unsafe SSH alias.' }
if ($RemoteWorkDir -notmatch '^/workspace/projects/[A-Za-z0-9._/-]+$') {
    throw 'RemoteWorkDir must remain below /workspace/projects.'
}

$template = @'
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
work='__WORK__'
expected='0e4a0362239713ea95a6864a17a8de4b0ad90d62'
vendor="$work/vendor/llama.cpp"
integration_patch="$work/patches/trace_backend/llama_ranktrace_k2.patch"
retained_patch="$work/patches/trace_backend/retained_output_hook.patch"
source_dir="$work/src/llama_ranktrace_k2"
build="$work/build/llama-ranktrace-k2"

case "$vendor" in "$work"/vendor/llama.cpp) ;; *) echo 'unsafe vendor path' >&2; exit 20 ;; esac
test -d "$work"
test -f "$integration_patch"
test -f "$retained_patch"
test -f "$source_dir/CMakeLists.txt"
mkdir -p "$work/vendor" "$work/build" "$work/tmp/trace_backend"

if [ ! -d "$vendor/.git" ]; then
    if [ -e "$vendor" ] && [ -n "$(find "$vendor" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
        echo "refusing non-git, non-empty vendor directory: $vendor" >&2
        exit 21
    fi
    mkdir -p "$vendor"
    git -C "$vendor" init
    git -C "$vendor" remote add origin https://github.com/ggerganov/llama.cpp.git
    git -C "$vendor" fetch --depth 1 origin "$expected"
    git -C "$vendor" checkout --detach FETCH_HEAD
fi

head_commit="$(git -C "$vendor" rev-parse HEAD)"
test "$head_commit" = "$expected"

unexpected_untracked="$(git -C "$vendor" ls-files --others --exclude-standard)"
test -z "$unexpected_untracked"
unexpected_modified="$(git -C "$vendor" diff --name-only | grep -Ev '^(examples/CMakeLists.txt|include/llama.h|src/llama-cparams.h|src/llama-context.h|src/llama-context.cpp)$' || true)"
if [ -n "$unexpected_modified" ]; then
    echo 'vendor worktree contains modifications outside the two pinned patches:' >&2
    printf '%s\n' "$unexpected_modified" >&2
    exit 22
fi

apply_pinned_patch() {
    patch_path="$1"
    patch_label="$2"
    if git -C "$vendor" apply --check "$patch_path"; then
        git -C "$vendor" apply "$patch_path"
    elif git -C "$vendor" apply --reverse --check "$patch_path"; then
        printf '%s\n' "$patch_label already applied"
    else
        echo "$patch_label is neither cleanly applicable nor already applied" >&2
        exit 23
    fi
}
apply_pinned_patch "$integration_patch" integration-patch
apply_pinned_patch "$retained_patch" retained-output-patch

expected_modified="$(printf '%s\n' examples/CMakeLists.txt include/llama.h src/llama-context.cpp src/llama-context.h src/llama-cparams.h | sort)"
observed_modified="$(git -C "$vendor" diff --name-only | sort)"
if [ "$observed_modified" != "$expected_modified" ]; then
    echo 'vendor modifications do not exactly match the two pinned patch footprints:' >&2
    printf '%s\n' "$observed_modified" >&2
    exit 24
fi

cmake -S "$vendor" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_RANKTRACE_SOURCE_DIR="$source_dir" \
    -DLLAMA_BUILD_EXAMPLES=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DGGML_CUDA=OFF \
    -DGGML_BLAS=OFF \
    -DGGML_OPENMP=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_AVX=ON \
    -DGGML_AVX2=ON \
    -DGGML_FMA=ON \
    -DGGML_F16C=ON \
    -DGGML_BMI2=ON \
    -DGGML_AVX_VNNI=OFF \
    -DGGML_AVX512=OFF \
    -DGGML_AVX512_VBMI=OFF \
    -DGGML_AVX512_VNNI=OFF \
    -DGGML_AVX512_BF16=OFF \
    -DGGML_CPU_REPACK=OFF
cmake --build "$build" --target llama-ranktrace-k2 --parallel __JOBS__

exe="$build/bin/llama-ranktrace-k2"
test -x "$exe"
"$exe" --self-test
"$exe" --version

source_sha="$(find "$source_dir" -maxdepth 1 -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}')"
exe_sha="$(sha256sum "$exe" | awk '{print $1}')"
integration_patch_sha="$(sha256sum "$integration_patch" | awk '{print $1}')"
retained_patch_sha="$(sha256sum "$retained_patch" | awk '{print $1}')"
mkdir -p "$work/provenance"
printf '{\n  "schema": "rankbounds-k2-linux-trace-backend-build-v3",\n  "status": "pass",\n  "platform": "linux_x86_64",\n  "llama_cpp_commit": "%s",\n  "integration_patch_sha256": "%s",\n  "retained_output_patch_sha256": "%s",\n  "vendor_modified_files": ["examples/CMakeLists.txt", "include/llama.h", "src/llama-context.cpp", "src/llama-context.h", "src/llama-cparams.h"],\n  "scheduler_or_allocator_source_modified": false,\n  "retained_output_hook": true,\n  "replay_input_capture_backend": true,\n  "replay_input_records_per_token": 5,\n  "replay_input_payload_bytes_per_token": 5152,\n  "replay_input_rope_verifier_reads": 2,\n  "replay_input_owned_payload_buffers": true,\n  "source_tree_sha256": "%s",\n  "executable_sha256": "%s",\n  "executable": "%s",\n  "cpu_only": true,\n  "threads": 1,\n  "ggml_cpu_repack": false,\n  "scientific_capture_launched": false\n}\n' \
    "$head_commit" "$integration_patch_sha" "$retained_patch_sha" "$source_sha" "$exe_sha" "$exe" > "$work/provenance/trace_backend_build.json"
printf '%s\n' "backend-build-pass $exe"
'@

$script = $template.Replace('__WORK__', $RemoteWorkDir).Replace('__JOBS__', [string]$Jobs)
$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($script))
& ssh.exe -- $Alias "printf '%s' '$encoded' | base64 -d | bash"
if ($LASTEXITCODE -ne 0) { throw "Remote Linux backend build failed: $LASTEXITCODE" }
