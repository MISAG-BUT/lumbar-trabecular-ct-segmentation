"""Check the existing BVM inference environment without installing packages."""

import importlib
import importlib.metadata
import json
import sys

EXPECTED = {
    "nnunetv2": "2.8.1",
    "dynamic-network-architectures": "0.4.4",
    "torch": "2.13.0a0+8145d630e8.nv26.06",
}


def check_environment(require_gpu=False):
    import torch

    for module in ("numpy", "nibabel", "scipy", "nnunetv2.inference.predict_from_raw_data"):
        importlib.import_module(module)
    versions = {name: importlib.metadata.version(name) for name in (*EXPECTED, "nibabel", "numpy", "scipy")}
    versions["torch"] = torch.__version__
    for name, value in EXPECTED.items():
        if versions[name] != value:
            raise RuntimeError(f"Expected {name} {value}, found {versions[name]}")
    if sys.version_info[:3] != (3, 12, 3):
        raise RuntimeError(f"Expected Python 3.12.3, found {sys.version}")
    result = dict(python=sys.version, versions=versions, cuda_build=torch.version.cuda,
                  cuda_available=torch.cuda.is_available())
    if require_gpu:
        if not result["cuda_available"]:
            raise RuntimeError("CUDA is unavailable inside the PBS container")
        gpu = torch.cuda.get_device_properties(0)
        result.update(gpu=gpu.name, gpu_bytes=gpu.total_memory,
                      compute_capability=f"{gpu.major}.{gpu.minor}")
    return result


if __name__ == "__main__":
    print(json.dumps(check_environment(), indent=2))
