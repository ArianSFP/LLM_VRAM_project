#!/usr/bin/env bash
set -euo pipefail

readonly MODEL_URL='https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/10fcfcad3b0e6a9f34c382b1fe98195762dd1186/Qwen3.6-35B-A3B-Q8_0.gguf?download=true'
readonly MODEL_PATH='/workspace/models/Qwen3.6-35B-A3B-Q8_0.gguf'
readonly DOWNLOAD_PATH='/workspace/models/Qwen3.6-35B-A3B-Q8_0.gguf.clean-download'
readonly EXPECTED_SIZE_BYTES='36903140320'
readonly EXPECTED_SHA256='d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59'
readonly LOG_DIR='/workspace/results/rankbounds_k2_signed_directional_v1/model_download'

mkdir -p "${LOG_DIR}" "$(dirname "${MODEL_PATH}")"

printf 'source_url=%s\n' "${MODEL_URL}" | tee "${LOG_DIR}/source.txt"
if [[ -e "${MODEL_PATH}" ]]; then
  printf 'FINAL_PATH_ALREADY_EXISTS refusing_to_overwrite=%s\n' "${MODEL_PATH}" | tee "${LOG_DIR}/STATUS.md"
  exit 1
fi
printf 'resume_bytes=%s\n' "$(stat -c '%s' "${DOWNLOAD_PATH}" 2>/dev/null || printf '0')" | tee "${LOG_DIR}/resume.txt"

curl \
  --fail \
  --location \
  --retry 12 \
  --retry-all-errors \
  --retry-delay 5 \
  --continue-at - \
  --output "${DOWNLOAD_PATH}" \
  "${MODEL_URL}" \
  2>&1 | tee "${LOG_DIR}/download.log"

actual_size_bytes="$(stat -c '%s' "${DOWNLOAD_PATH}")"
if [[ "${actual_size_bytes}" != "${EXPECTED_SIZE_BYTES}" ]]; then
  printf 'SIZE_MISMATCH expected=%s actual=%s path=%s\n' \
    "${EXPECTED_SIZE_BYTES}" "${actual_size_bytes}" "${DOWNLOAD_PATH}" | tee "${LOG_DIR}/STATUS.md"
  exit 1
fi

actual_sha256="$(sha256sum "${DOWNLOAD_PATH}" | awk '{print $1}')"
printf '%s  %s\n' "${actual_sha256}" "${DOWNLOAD_PATH}" | tee "${LOG_DIR}/sha256.txt"

if [[ "${actual_sha256}" != "${EXPECTED_SHA256}" ]]; then
  printf 'HASH_MISMATCH expected=%s actual=%s\n' "${EXPECTED_SHA256}" "${actual_sha256}" | tee "${LOG_DIR}/STATUS.md"
  exit 1
fi

mv "${DOWNLOAD_PATH}" "${MODEL_PATH}"
printf 'VERIFIED expected=%s actual=%s\n' "${EXPECTED_SHA256}" "${actual_sha256}" | tee "${LOG_DIR}/STATUS.md"
