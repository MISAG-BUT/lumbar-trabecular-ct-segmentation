# Shared MetaCentrum paths. Source this file from Bash.
if [[ "${BVM_BASE:-}" != /* || "$BVM_BASE" == *,* ]]; then
    printf '%s
' 'Set BVM_BASE to an absolute MetaCentrum project path without commas.' >&2
    return 2
fi
export BVM_BASE
export nnUNet_raw="${nnUNet_raw:-$BVM_BASE/data/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$BVM_BASE/preprocess}"
export nnUNet_results="${nnUNet_results:-$BVM_BASE/results_BVM2027_final}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$BVM_BASE/predikt_bvm}"
export BVM_AUDIT_RECEIPT="${BVM_AUDIT_RECEIPT:-$BVM_BASE/BVM2027_inference_audit/raw-audit.json}"
