# Deploy and run BVM 2027 inference on MetaCentrum

## Choose an environment

- **Local development and analysis** use the repository's `uv.lock`. Run
  `uv sync --locked` from the checkout. See the [evaluation guide](../evaluation/README.md)
  for local analysis and figure reproduction.
- **Published-model inference** uses nnU-Net v2.8.1 in a compatible local
  PyTorch environment. Follow the [model-folder examples](../../README.md#predict-on-your-own-ct).
- **Study reproduction on MetaCentrum** uses the original pinned Python,
  nnU-Net and PyTorch environment inside the NGC 26.06 container, with
  the PBS and GPU settings below.

## Frontend: deploy the approved checkout

Set `BVM_BASE` to your absolute shared project path (without commas).
The examples use HTTPS by default. To use SSH with an existing authorized
GitHub key or agent, set `BVM_GIT_URL` to
`git@github.com:MISAG-BUT/lumbar-trabecular-ct-segmentation.git` and verify
GitHub's host key. For an existing checkout, choose the URL form matching
its remote. Keep credentials out of repository URLs, scripts and PBS variables.

```bash
export BVM_BASE="/path/to/shared/bvm-project"
repo="${BVM_REPO:-$BVM_BASE/code/lumbar-trabecular-ct-segmentation}"
url="${BVM_GIT_URL:-https://github.com/MISAG-BUT/lumbar-trabecular-ct-segmentation.git}"

if [ ! -e "$repo" ]; then
    git clone --branch restructure --single-branch "$url" "$repo"
else
    test -d "$repo/.git" &&
    test "$(git -C "$repo" branch --show-current)" = restructure &&
    test -z "$(git -C "$repo" status --porcelain)" &&
    test "$(git -C "$repo" remote get-url origin)" = "$url" &&
    git -C "$repo" pull --ff-only origin restructure
fi
cd "$repo"
git status --short --branch
git log -1 --format='%H %s'
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/restructure)"
source scripts/inference/metacentrum_paths.sh
```

Compare the printed commit to the approved commit before continuing. Keep the
checkout unchanged while jobs are queued or running. The defaults under
`BVM_BASE` are `data/nnUNet_raw`, `preprocess`, `results_BVM2027_final` and
`predikt_bvm`. Set the standard nnU-Net variables, `OUTPUT_ROOT` or
`BVM_AUDIT_RECEIPT` before sourcing the defaults to use other locations.
The original virtual environment is expected at `$BVM_BASE/code/venv_BVM2027`.
The submitter passes the resolved data paths and the actual checkout path to PBS.

Request an interactive CPU allocation from the frontend:

```bash
qsub -I -q default@pbs-m1.metacentrum.cz \
  -l select=1:ncpus=2:mem=16gb:scratch_local=5gb -l walltime=04:00:00
```

## Interactive CPU job: one full audit

```bash
export BVM_BASE="/path/to/shared/bvm-project"
cd "${BVM_REPO:-$BVM_BASE/code/lumbar-trabecular-ct-segmentation}"
source scripts/inference/metacentrum_paths.sh
commit=$(git rev-parse HEAD)
bash scripts/inference/metacentrum_container.sh bvm_environment.py &&
bash scripts/inference/metacentrum_container.sh validate_bvm_inference.py raw \
  --raw "$nnUNet_raw" --preprocess "$nnUNet_preprocessed" \
  --commit "$commit" \
  --receipt "$SCRATCHDIR/raw-audit.json" &&
mkdir -p -- "$(dirname -- "$BVM_AUDIT_RECEIPT")" &&
install -m 600 -- "$SCRATCHDIR/raw-audit.json" "$BVM_AUDIT_RECEIPT"
# After the audit and receipt installation succeed:
exit
```

The validator checks the exact case inventory, versioned identities and splits,
patient disjointness, test-pair geometry and label values, and the SHA-256
agreement of all 53 test CT and mask pairs shared by 911 and 912.
Binary agreement with the Windows source copy has not been verified.
No Windows manifest is required.

The CPU audit record binds Git HEAD, raw and preprocessed paths, raw file
identity and timestamps, preprocessing JSON hashes and SHA-256 for CT staged
by the GPU jobs. The frontend and workers check freshness without rehashing
the entire raw collection. The worker checks each staged CT against the CPU
audit. Re-audit after input or metadata changes, or after a Git commit change.
The current receipt does not fingerprint the audit's installed libraries or
hash all validated inputs. Do not edit the commit in an existing receipt.
To retain audit history, set BVM_AUDIT_RECEIPT to a new commit-specific path
on the CPU node and on the frontend. Filesystem identity and
timestamps must be consistent between CPU and GPU nodes.

The wrapper activates venv_BVM2027 inside the approved 26.06 image. It disables
user-site imports and Torch compilation and checks the installed versions.
CPU preflight checks imports and software versions. The GPU pilot must still
verify CUDA availability and loading all five checkpoints.

## Frontend: plan, submit, and monitor

```bash
bash scripts/inference/submit_metacentrum_inference.sh --dry-run --all-test
bash scripts/inference/submit_metacentrum_inference.sh --dry-run --all-oof
bash scripts/inference/submit_metacentrum_inference.sh --dry-run --pilot
bash scripts/inference/submit_metacentrum_inference.sh --dry-run --remaining

# Submit only after approval:
bash scripts/inference/submit_metacentrum_inference.sh --pilot
qstat -u "$USER"
# Replace the variable with a printed job ID:
qstat -f "$job_id"
qstat -xf "$job_id"
# After the pilots pass and resources are confirmed:
bash scripts/inference/submit_metacentrum_inference.sh --remaining
```

Each pilot is a complete 53-case Dataset911 combination. The remaining
selection excludes both pilots and includes eight test and two OOF jobs.
Submit exact registry names to retry individually. There are twelve jobs
and 936 masks in the full experiment (530 test and 406 OOF).

| Pilot | CPU | Host RAM | GPU VRAM | Scratch | Walltime |
|---|---:|---:|---:|---:|---:|
| Dataset911 standard | 8 | 64 GB | 24 GB | 100 GB | 12 h |
| Dataset911 ResEncL | 8 | 96 GB | 40 GB | 100 GB | 16 h |

Both request one GPU, compute_80 and gpu@pbs-m1.metacentrum.cz. BVM_QUEUE,
BVM_STANDARD_RESOURCES, BVM_STANDARD_WALLTIME, BVM_RESENC_RESOURCES,
BVM_RESENC_WALLTIME, BVM_OOF_RESOURCES and BVM_OOF_WALLTIME are overridable.
The OOF estimates are 8 CPUs, 96 GB RAM, a 40 GB GPU, 150 GB scratch and
24 hours. Review resources after the pilots. Full-FOV inputs can require
more memory than the crop pilots. Inference uses two preprocessing workers
and two export workers with one thread per numerical library.

Jobs use 3d_fullres, nnUNetTrainer, their model-specific plan and explicit
checkpoint_final.pth. Sliding-window step is 0.5 with Gaussian weighting,
standard mirroring and standard nnU-Net segmentation export. There is no
additional postprocessing. Test uses folds 0–4. OOF is regenerated from raw
Dataset911/imagesTr, one validator subset per fold, with its own checkpoint.
The archived training-validation masks and fold_all are outside this run.
OOF is internal and descriptive because planning used the full training cohort.

## Logs, publication and copy to Windows

Find the attempts and open the job log once the job starts:

```bash
find "$OUTPUT_ROOT/.jobs" -name job_id -print -exec cat {} \;
tail -f "$OUTPUT_ROOT/.jobs/$experiment/$attempt/job.log"
```

A reservation prevents duplicate submissions. After an ordinary job failure
the reservation is released and a retry uses a fresh scratch attempt. After
an ambiguous qsub error or hard kill, check qstat and job history before
removing anything. If no job is running, remove only the exact reservation's
owner file and then its empty directory. Logs survive ordinary failures and
partial masks are copied on a best-effort basis. A hard kill can lose scratch.

Check publication on the actual shared output filesystem before submitting
another GPU job:

    python3 -B scripts/inference/bvm_publication.py --probe "$OUTPUT_ROOT"

The probe uses a temporary test directory and verifies collision handling and
visibility of one complete directory. It does not open models or run inference.
Publication uses Linux RENAME_NOREPLACE when supported. On filesystems that
reject that operation it atomically creates a relative directory symlink
pointing to the already complete publication directory under the attempt's
.jobs path. Both operations preserve existing destinations. Retain the
referenced attempt directory as long as a published symlink points to it.
For transfer, follow directory symlinks so Windows receives real directories
and their contents (for example, rsync --copy-links or tar --dereference).

Reports include parameters, checkpoint and input hashes, Git commit,
CPU audit identity, GPU and software, timings and empty-mask counts. Export
time cannot be separated from inference in the CLI and peak memory fields are
unmeasured. Consult PBS accounting for host memory and pilot GPU monitoring.

After all jobs finish, use a CPU allocation if needed:

```bash
bash scripts/inference/metacentrum_container.sh validate_bvm_inference.py published \
  --output "$OUTPUT_ROOT" --commit "$(git rev-parse HEAD)"
```

The command checks all published inventories, reports and hashes and expects
936 masks. Transfer the twelve pred_* directories with their unchanged names,
in binary mode. Keep their reports and SHA256SUMS. On Windows rerun the same
published subcommand with the local prediction root from the project venv.
See the [Windows evaluation plan](../evaluation/README.md) before using the
metric or analysis scripts.
