# Shared MetaCentrum paths. Source this file from Bash.
export BVM_BASE="${BVM_BASE:-/auto/brno2/brno2/nohel/nnunet_V2_metacentrum_example}"
export nnUNet_raw="${nnUNet_raw:-$BVM_BASE/data/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$BVM_BASE/preprocess}"
export nnUNet_results="${nnUNet_results:-$BVM_BASE/results_BVM2027_final}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$BVM_BASE/predikt_bvm}"
export BVM_AUDIT_RECEIPT="${BVM_AUDIT_RECEIPT:-$BVM_BASE/BVM2027_inference_audit/raw-audit.json}"
