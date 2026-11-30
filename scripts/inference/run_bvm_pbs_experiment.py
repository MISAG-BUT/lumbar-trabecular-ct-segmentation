"""Run one reserved BVM experiment in PBS scratch and publish after validation."""

import argparse
import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from validate_bvm_inference import (
    CHECKPOINT, CONFIGURATION, DATASETS, FOLDS, PLANS, PREDICTION_METADATA, TRAINER,
    check_segmentation, expected_cases, experiments, inventory, label_map, load_assignments,
    load_folds, model_folder, read_json, sha256, write_manifest,
)

from bvm_audit import check_receipt
from bvm_environment import check_environment

STEP_SIZE = "0.5"


def write_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def stage_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    shutil.copyfile(source, destination)
    return sha256(destination)


def validate_predictions(directory, images, cases, dataset):
    inventory(directory, cases, ".nii.gz", PREDICTION_METADATA)
    allowable = set(label_map(dataset).values())
    return [case for case in sorted(cases)
            if not check_segmentation(images / (case + "_0000.nii.gz"),
                                      directory / (case + ".nii.gz"), allowable)]


def predict_command(images, output, model, folds):
    return ["nnUNetv2_predict_from_modelfolder", "-i", str(images), "-o", str(output),
            "-m", str(model), "-f", *map(str, folds), "-chk", CHECKPOINT,
            "-step_size", STEP_SIZE, "-device", "cuda", "-npp", "2", "-nps", "2", "--disable_progress_bar"]


def publish(pending, target):
    # RENAME_NOREPLACE provides an atomic no-clobber guarantee. Fail closed if unsupported.
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(pending), -100, os.fsencode(target), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))


def run(args):
    audit = check_receipt(args.raw, args.preprocess, args.receipt, args.commit)
    hashes = audit["input_sha256"]
    environment = check_environment(require_gpu=True)

    group, trained, architecture, source = experiments()[args.experiment]
    is_oof = group == "oof"
    cases = expected_cases(source, "train" if is_oof else "test")
    source_images = args.raw / DATASETS[source] / ("imagesTr" if is_oof else "imagesTs")
    source_model = model_folder(args.models, trained, architecture)
    final = args.output / args.experiment
    pending = args.attempt / "publication"
    if os.path.lexists(final):
        raise FileExistsError(final)
    inventory(source_images, cases, "_0000.nii.gz")
    split = None
    if is_oof:
        splits_file = args.preprocess / DATASETS[source] / "splits_final.json"
        split = read_json(splits_file)
        if split != load_folds(load_assignments()) or [len(f["val"]) for f in split] != [42, 40, 41, 40, 40]:
            raise ValueError(f"OOF preprocessing split differs from versioned folds: {splits_file}")
    with tempfile.TemporaryDirectory(prefix="publication-probe-", dir=args.attempt) as probe:
        origin, target = Path(probe) / "origin", Path(probe) / "target"
        origin.mkdir()
        target.mkdir()
        try:
            publish(origin, target)
        except FileExistsError:
            pass
        else:
            raise RuntimeError("Filesystem replaced an existing publication target")
        target.rmdir()
        publish(origin, target)
    report = dict(
        experiment=args.experiment, group=group, dataset=int(trained), architecture=architecture,
        source_dataset=int(source), input_fov="full" if source == "910" else "crop",
        job_id=os.environ["PBS_JOBID"], git_commit=args.commit, **environment,
        audit_receipt_sha256=sha256(args.receipt),
        hostname=os.uname().nodename, container=os.environ.get("BVM_CONTAINER"),
        configuration=CONFIGURATION, trainer=TRAINER, plans=PLANS[architecture],
        checkpoint=CHECKPOINT, folds=FOLDS, tta=True, gaussian=True, step_size=float(STEP_SIZE),
        export_probabilities=False, postprocessing=False, input_count=len(cases),
        npp=2, nps=2, peak_gpu_vram_bytes=None, peak_host_ram_bytes=None,
        export_seconds=None,
        checkpoint_sha256={}, model_metadata_sha256={}, input_sha256={}, commands=[],
        input_case_folds={}, status="running",
    )
    start = time.monotonic()
    report_path = args.attempt / "report.json"
    with tempfile.TemporaryDirectory(prefix="bvm-", dir=args.scratch) as scratch:
        scratch = Path(scratch)
        images, model, output = (scratch / name for name in ("images", "model", "predictions"))
        output.mkdir()
        try:
            for name in ("dataset.json", "plans.json"):
                report["model_metadata_sha256"][name] = stage_file(source_model / name, model / name)
            if read_json(model / "dataset.json")["labels"] != label_map(trained):
                raise ValueError(f"Unexpected model label definition: {source_model}")
            plans = read_json(model / "plans.json")
            if plans["plans_name"] != PLANS[architecture] or CONFIGURATION not in plans["configurations"]:
                raise ValueError(f"Unexpected model plans: {source_model}")
            for fold in FOLDS:
                relative = Path(f"fold_{fold}") / CHECKPOINT
                report["checkpoint_sha256"][relative.as_posix()] = stage_file(
                    source_model / relative, model / relative)
            for case in sorted(cases):
                filename = case + "_0000.nii.gz"
                source_file = source_images / filename
                actual = stage_file(source_file, images / filename)
                if actual != hashes[source_file.relative_to(args.raw).as_posix()]:
                    raise ValueError(f"Input disagrees with the MetaCentrum CPU audit: {source_file}")
                report["input_sha256"][filename] = actual
            report["staging_seconds"] = round(time.monotonic() - start, 2)
            prediction_started = time.monotonic()
            fold_inputs = [(FOLDS, images, cases)]
            if is_oof:
                fold_inputs = []
                for fold in FOLDS:
                    directory = scratch / f"input_fold_{fold}"
                    directory.mkdir()
                    validation = set(split[fold]["val"])
                    for case in validation:
                        name = case + "_0000.nii.gz"
                        (directory / name).hardlink_to(images / name)
                        report["input_case_folds"][case] = fold
                    fold_inputs.append(((fold,), directory, validation))
            completed = set()
            for folds, directory, subset in fold_inputs:
                command = predict_command(directory, output, model, folds)
                report["commands"].append(command)
                write_report(report_path, report)
                print("COMMAND:", subprocess.list2cmdline(command), flush=True)
                # The CLI explicitly initializes and loads every requested weight set.
                subprocess.run(command, check=True)
                completed.update(subset)
                inventory(output, completed, ".nii.gz", PREDICTION_METADATA)
                if is_oof:
                    shutil.copyfile(output / "predict_from_raw_data_args.json",
                                    args.attempt / f"predict_args_fold_{folds[0]}.json")
            report["inference_and_export_seconds"] = round(time.monotonic() - prediction_started, 2)
            empty = validate_predictions(output, images, cases, trained)
            check_receipt(args.raw, args.preprocess, args.receipt, args.commit)
            transfer_started = time.monotonic()
            shutil.copytree(output, pending)
            report["publication_copy_seconds"] = round(time.monotonic() - transfer_started, 2)
            report.update(status="validated", output_count=len(cases), empty_cases=empty, validation={"inventory": True, "geometry": True, "labels": True},
                          execution_seconds=round(time.monotonic() - start, 2))
            write_report(pending / "inference_report.json", report)
            write_manifest({path.name: path for path in pending.iterdir()}, pending / "SHA256SUMS")
            publish(pending, final)
            report["status"] = "published"
        except BaseException as exc:
            report.update(status="failed", error=str(exc), execution_seconds=round(time.monotonic() - start, 2))
            try:
                shutil.copytree(output, args.attempt / "partial_predictions")
            except OSError as copy_error:
                report["partial_copy_error"] = str(copy_error)
            raise
        finally:
            write_report(report_path, report)


def interrupt(signum, _frame):
    raise InterruptedError(f"Received signal {signum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=experiments())
    for name in ("raw", "preprocess", "models", "output", "attempt", "scratch", "receipt"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
