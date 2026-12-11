#!/usr/bin/env bash
# Submit selected experiments only after validating the transferred raw datasets.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../.." && pwd)
source "$here/metacentrum_paths.sh"
output="$OUTPUT_ROOT"
for path in "$BVM_BASE" "$repo" "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results" "$output" "$BVM_AUDIT_RECEIPT"; do
    [[ "$path" == /* && "$path" != *,* ]] ||
        { echo 'Use absolute PBS paths without commas.' >&2; exit 2; }
done
[[ "${BVM_CONTAINER:-}" != *,* && ! -L "$output" && ! -L "$output/.jobs" ]] ||
    { echo 'Use a non-symlink output root and a container path without commas.' >&2; exit 2; }
resolved_output=$(realpath -m -- "$output")
for path in "$repo" "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results" "$BVM_BASE/code/venv_BVM2027"; do
    resolved_input=$(realpath -m -- "$path")
    if [[ "$resolved_output" == "$resolved_input" || "$resolved_output" == "$resolved_input/"* ||
          "$resolved_input" == "$resolved_output/"* ]]; then
        echo "Output must be separate from input: $path" >&2
        exit 2
    fi
done
declare -A groups architectures selected
declare -a registry selection
while IFS=$'\t' read -r group name train arch input; do
    registry+=("$name")
    groups["$name"]=$group
    architectures["$name"]=$arch
done < "$here/experiments.tsv"
dry=0
while (( $# )); do
    case "$1" in
        --dry-run) dry=1 ;;
        --all-test|--all-oof|--remaining)
            for name in "${registry[@]}"; do
                case "$1:${groups[$name]}:$name" in
                    --all-test:oof:*|--all-oof:main:*|--all-oof:cross:*|--all-oof:baseline:*|\
                    --remaining:main:pred_911_nnunet_cv5_cropInput|--remaining:main:pred_911_resencL_cv5_cropInput) continue ;;
                esac
                selection+=("$name")
            done ;;
        --pilot) selection+=(pred_911_nnunet_cv5_cropInput pred_911_resencL_cv5_cropInput) ;;
        --list) cat -- "$here/experiments.tsv"; exit ;;
        --*) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
        *) selection+=("$1") ;;
    esac
    shift
done
(( ${#selection[@]} )) || { echo 'Select --pilot, --all-test or an experiment.' >&2; exit 2; }
for name in "${selection[@]}"; do
    [[ $name =~ ^[[:alnum:]_]+$ ]] && [[ -v groups[$name] ]] ||
        { printf 'Unknown experiment: %s\n' "$name" >&2; exit 2; }
done
commit=$(git -C "$repo" rev-parse HEAD)
if (( ! dry )); then
    branch=$(git -C "$repo" branch --show-current)
    status=$(git -C "$repo" status --porcelain)
    [[ "$branch" == main && -z "$status" ]] ||
        { echo 'Submit from a clean main checkout.' >&2; exit 1; }
    remote_main=$(git -C "$repo" rev-parse --verify refs/remotes/origin/main) ||
        { echo 'Fetch origin before submitting from main.' >&2; exit 1; }
    [[ "$commit" == "$remote_main" ]] ||
        { echo 'Synchronize main with origin/main before submitting.' >&2; exit 1; }
    python3 "$here/bvm_audit.py" --raw "$nnUNet_raw" --preprocess "$nnUNet_preprocessed" \
        --receipt "$BVM_AUDIT_RECEIPT" --commit "$commit"
fi
for name in "${selection[@]}"; do
    [[ -z ${selected[$name]:-} ]] || continue
    selected["$name"]=1
    if [[ ${architectures[$name]} == resencL ]]; then
        resources="${BVM_RESENC_RESOURCES:-ncpus=8:ngpus=1:gpu_cap=compute_80:gpu_mem=40gb:mem=96gb:scratch_local=100gb}"
        wall="${BVM_RESENC_WALLTIME:-16:00:00}"
    else
        resources="${BVM_STANDARD_RESOURCES:-ncpus=8:ngpus=1:gpu_cap=compute_80:gpu_mem=24gb:mem=64gb:scratch_local=100gb}"
        wall="${BVM_STANDARD_WALLTIME:-12:00:00}"
    fi
    if [[ ${groups[$name]} == oof ]]; then
        resources="${BVM_OOF_RESOURCES:-ncpus=8:ngpus=1:gpu_cap=compute_80:gpu_mem=40gb:mem=96gb:scratch_local=150gb}"
        wall="${BVM_OOF_WALLTIME:-24:00:00}"
    fi
    lock="$output/.jobs/$name.active"
    [[ ! -e "$output/$name" && ! -L "$output/$name" && ! -e "$lock" && ! -L "$lock" ]] ||
        { printf 'Existing result or reservation for %s\n' "$name" >&2; exit 1; }
    token="$(date -u +%Y%m%dT%H%M%SZ)-$$-$RANDOM"
    attempt="$output/.jobs/$name/$token"
    command=(qsub -N "bvm_${name#pred_}" -l "select=1:$resources" -l "walltime=$wall"
             -o "$attempt/pbs.log")
    command+=(-q "${BVM_QUEUE:-gpu@pbs-m1.metacentrum.cz}")
    vars="BVM_BASE=$BVM_BASE,BVM_REPO=$repo,BVM_EXPERIMENT=$name,BVM_ATTEMPT_ID=$token,nnUNet_raw=$nnUNet_raw,nnUNet_preprocessed=$nnUNet_preprocessed,nnUNet_results=$nnUNet_results,OUTPUT_ROOT=$output,BVM_AUDIT_RECEIPT=$BVM_AUDIT_RECEIPT,BVM_COMMIT=$commit"
    [[ -z ${BVM_CONTAINER:-} ]] || vars+=",BVM_CONTAINER=$BVM_CONTAINER"
    command+=(-v "$vars" "$here/metacentrum_inference.pbs")
    if (( dry )); then
        printf '%q ' "${command[@]}"; printf '\n'
        continue
    fi
    [[ ! -L "$output/.jobs/$name" ]] || { echo 'Unexpected attempt-directory symlink.' >&2; exit 1; }
    mkdir -p -- "$output/.jobs/$name"
    mkdir -- "$lock"
    printf '%s\n' "$token" > "$lock/owner"
    mkdir -- "$attempt"
    printf '%q ' "${command[@]}" > "$attempt/submission.txt"; printf '\n' >> "$attempt/submission.txt"
    (
        cd -- "$repo"
        sha256sum scripts/inference/{experiments.tsv,bvm_audit.py,bvm_environment.py,bvm_publication.py,metacentrum_container.sh,metacentrum_paths.sh,metacentrum_inference.pbs,run_bvm_pbs_experiment.py,validate_bvm_inference.py} \
            scripts/data_preparation/{identifiers.py,split_definitions.py,create_patient_level_splits_910_911.py} \
            scripts/data_preparation/definitions/*.json
    ) > "$attempt/code.sha256"
    if ! "${command[@]}" > "$attempt/job_id" 2> "$attempt/qsub.stderr"; then
        cat -- "$attempt/qsub.stderr" >&2
        printf 'Submission failed; reservation retained until scheduler status is confirmed: %s\n' "$lock" >&2
        exit 1
    fi
    printf '%s: %s\n' "$name" "$(cat -- "$attempt/job_id")"
done
