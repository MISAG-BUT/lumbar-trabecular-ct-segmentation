#!/usr/bin/env bash
# Enter the existing training container and venv without changing either.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$here/metacentrum_paths.sh"
repo=$(cd -- "$here/../.." && pwd)
container="${BVM_CONTAINER:-/cvmfs/singularity.metacentrum.cz/NGC/PyTorch:26.06-py3.SIF}"
binds=(--bind "$BVM_BASE:$BVM_BASE:ro" --bind "$repo:$repo:ro")
for directory in "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"; do
    [[ -d "$directory" ]] || continue
    if [[ "$directory" != "$BVM_BASE/"* ]]; then
        binds+=(--bind "$directory:$directory:ro")
    fi
done
for file in "$BVM_AUDIT_RECEIPT"; do
    if [[ -f "$file" && "$file" != "$BVM_BASE/"* ]]; then
        binds+=(--bind "$file:$file:ro")
    fi
done
if [[ -n "${SCRATCHDIR:-}" && -d "$SCRATCHDIR" ]]; then
    binds+=(--bind "$SCRATCHDIR:$SCRATCHDIR:rw")
fi
gpu=()
if [[ "${1:-}" == --gpu ]]; then
    shift
    gpu=(--nv)
    binds+=(--bind "$OUTPUT_ROOT:$OUTPUT_ROOT:rw")
elif [[ -d "$OUTPUT_ROOT" && "$OUTPUT_ROOT" != "$BVM_BASE/"* ]]; then
    binds+=(--bind "$OUTPUT_ROOT:$OUTPUT_ROOT:ro")
fi
export BVM_CONTAINER="$container" PYTHONDONTWRITEBYTECODE=1
exec singularity exec "${gpu[@]}" "${binds[@]}" "$container" bash -c '
    set -euo pipefail
    unset PYTHONPATH PYTHONUSERBASE
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1 nnUNet_compile=false
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    source "$1/bin/activate"
    shift
    exec python -B -u "$@"
' bvm "$BVM_BASE/code/venv_BVM2027" "$here/$1" "${@:2}"
