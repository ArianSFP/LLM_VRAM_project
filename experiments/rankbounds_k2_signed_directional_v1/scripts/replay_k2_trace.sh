#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<'USAGE'
Usage:
  replay_k2_trace.sh \
    --capture-directory PATH \
    --manifest-sha256 HEX64 \
    --model PATH \
    --output-directory PATH \
    --token-position N \
    (--output-rows N[,N...] | --all-output-rows) \
    [--rows-per-chunk N] [--python PATH_OR_COMMAND]

The output directory must not exist and its existing parent must resolve below
WORK_DIR/runs. The script derives WORK_DIR from its own location.
USAGE
    exit 2
}

die() {
    printf 'replay_k2_trace.sh: %s\n' "$*" >&2
    exit 2
}

require_value() {
    (($# >= 2)) || die "option $1 requires a value"
    [[ -n "$2" ]] || die "option $1 requires a non-empty value"
}

capture_directory=''
manifest_sha256=''
model=''
output_directory=''
token_position=''
output_rows=''
all_output_rows=0
rows_per_chunk='128'
python_command=''

declare -A seen=()
while (($#)); do
    option=$1
    case "$option" in
        --capture-directory|--manifest-sha256|--model|--output-directory|--token-position|--output-rows|--rows-per-chunk|--python)
            require_value "$@"
            [[ -z "${seen[$option]:-}" ]] || die "option $option was provided more than once"
            seen[$option]=1
            value=$2
            shift 2
            case "$option" in
                --capture-directory) capture_directory=$value ;;
                --manifest-sha256) manifest_sha256=$value ;;
                --model) model=$value ;;
                --output-directory) output_directory=$value ;;
                --token-position) token_position=$value ;;
                --output-rows) output_rows=$value ;;
                --rows-per-chunk) rows_per_chunk=$value ;;
                --python) python_command=$value ;;
            esac
            ;;
        --all-output-rows)
            [[ -z "${seen[$option]:-}" ]] || die "option $option was provided more than once"
            seen[$option]=1
            all_output_rows=1
            shift
            ;;
        -h|--help)
            usage
            ;;
        --)
            shift
            (($# == 0)) || die 'positional arguments are not accepted'
            ;;
        *)
            die "unknown argument: $option"
            ;;
    esac
done

[[ -n "$capture_directory" ]] || die '--capture-directory is required'
[[ -n "$manifest_sha256" ]] || die '--manifest-sha256 is required'
[[ -n "$model" ]] || die '--model is required'
[[ -n "$output_directory" ]] || die '--output-directory is required'
[[ -n "$token_position" ]] || die '--token-position is required'

if [[ -n "$output_rows" && $all_output_rows -eq 1 ]]; then
    die '--output-rows and --all-output-rows are mutually exclusive'
fi
if [[ -z "$output_rows" && $all_output_rows -eq 0 ]]; then
    die 'one of --output-rows or --all-output-rows is required'
fi

[[ "$manifest_sha256" =~ ^[[:xdigit:]]{64}$ ]] || die '--manifest-sha256 must contain exactly 64 hexadecimal characters'
manifest_sha256=${manifest_sha256,,}

[[ "$token_position" =~ ^[0-9]+$ ]] || die '--token-position must be a non-negative decimal integer'
((${#token_position} <= 10)) || die '--token-position exceeds the supported 32-bit range'
token_position_decimal=$((10#$token_position))
((token_position_decimal <= 2147483647)) || die '--token-position exceeds the supported 32-bit range'

[[ "$rows_per_chunk" =~ ^[0-9]+$ ]] || die '--rows-per-chunk must be a positive decimal integer'
((${#rows_per_chunk} <= 4)) || die '--rows-per-chunk must be in [1, 4096]'
rows_per_chunk_decimal=$((10#$rows_per_chunk))
((rows_per_chunk_decimal >= 1 && rows_per_chunk_decimal <= 4096)) || die '--rows-per-chunk must be in [1, 4096]'

if [[ -n "$output_rows" ]]; then
    [[ "$output_rows" =~ ^[0-9]+(,[0-9]+)*$ ]] || die '--output-rows must be a non-empty comma-separated list of decimal integers'
    IFS=',' read -r -a row_values <<< "$output_rows"
    declare -A row_seen=()
    normalized_rows=()
    for row in "${row_values[@]}"; do
        ((${#row} <= 6)) || die "output row is outside [0, 248320): $row"
        row_decimal=$((10#$row))
        ((row_decimal < 248320)) || die "output row is outside [0, 248320): $row"
        [[ -z "${row_seen[$row_decimal]:-}" ]] || die "--output-rows contains duplicate row $row_decimal"
        row_seen[$row_decimal]=1
        normalized_rows+=("$row_decimal")
    done
    output_rows=$(IFS=','; printf '%s' "${normalized_rows[*]}")
fi

command -v realpath >/dev/null 2>&1 || die 'GNU realpath is required for fail-closed path containment'
script_path=$(realpath -e -- "${BASH_SOURCE[0]}") || die 'could not resolve the launcher path'
script_directory=$(dirname -- "$script_path")
work_directory=$(realpath -e -- "$script_directory/..") || die 'could not resolve WORK_DIR'
runs_root=$(realpath -e -- "$work_directory/runs") || die 'WORK_DIR/runs does not exist'
[[ -d "$runs_root" ]] || die 'WORK_DIR/runs is not a directory'

capture_directory=$(realpath -e -- "$capture_directory") || die 'authenticated capture directory was not found'
[[ -d "$capture_directory" ]] || die "authenticated capture path is not a directory: $capture_directory"
model=$(realpath -e -- "$model") || die 'authoritative GGUF was not found'
[[ -f "$model" ]] || die "authoritative GGUF is not a regular file: $model"

# Resolve the existing parent, rather than using only lexical prefix matching.
# This makes an output path through a symlink fail containment when its target
# lies outside runs. The output leaf itself must not exist, including as a
# dangling symlink.
output_lexical=$(realpath -m -- "$output_directory") || die 'could not normalize --output-directory'
output_parent_lexical=$(dirname -- "$output_lexical")
output_leaf=$(basename -- "$output_lexical")
[[ -n "$output_leaf" && "$output_leaf" != '.' && "$output_leaf" != '..' ]] || die '--output-directory must name a new run-directory leaf'
output_parent=$(realpath -e -- "$output_parent_lexical") || die 'the output parent must already exist'
[[ -d "$output_parent" ]] || die 'the output parent is not a directory'
case "$output_parent/" in
    "$runs_root/"|"$runs_root/"*) ;;
    *) die '--output-directory must have an existing parent below WORK_DIR/runs' ;;
esac
output_directory="$output_parent/$output_leaf"
if [[ -e "$output_directory" || -L "$output_directory" ]]; then
    die "output directory already exists; refusing overwrite: $output_directory"
fi

if [[ -z "$python_command" ]]; then
    if [[ -x "$work_directory/.venv/bin/python" ]]; then
        python_command="$work_directory/.venv/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        python_command=$(command -v python3)
    elif command -v python >/dev/null 2>&1; then
        python_command=$(command -v python)
    else
        die 'Python was not found; pass --python with an explicit interpreter'
    fi
elif [[ "$python_command" == */* ]]; then
    python_command=$(realpath -e -- "$python_command") || die 'the explicit Python interpreter was not found'
else
    python_command=$(command -v -- "$python_command") || die "Python command was not found: $python_command"
fi
[[ -x "$python_command" ]] || die "Python interpreter is not executable: $python_command"

[[ -f "$work_directory/src/genuine_two_layer_replay.py" ]] || die 'the genuine replay driver was not found below WORK_DIR/src'

run_temp="$work_directory/tmp/genuine_two_layer_replay"
run_cache="$work_directory/tmp/genuine_two_layer_replay_cache"
mkdir -p -- "$run_temp" "$run_cache/pycache" "$run_cache/numba"

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX="$run_cache/pycache"
export XDG_CACHE_HOME="$run_cache"
export NUMBA_CACHE_DIR="$run_cache/numba"
export TMPDIR="$run_temp"
export TMP="$run_temp"
export TEMP="$run_temp"

arguments=(
    -B -m src.genuine_two_layer_replay
    --capture-directory "$capture_directory"
    --manifest-sha256 "$manifest_sha256"
    --model "$model"
    --output-directory "$output_directory"
    --token-position "$token_position_decimal"
    --rows-per-chunk "$rows_per_chunk_decimal"
)
if ((all_output_rows)); then
    arguments+=(--all-output-rows)
else
    arguments+=(--output-rows "$output_rows")
fi

cd -- "$work_directory"
exec "$python_command" "${arguments[@]}"
