"""Read-only inventory. No package installation, compilation or kernel launch."""
import argparse
import importlib.metadata
import json
import re
import shutil
import sys
from pathlib import Path


def check_device(torch):
    api = torch.musa
    if not api.is_available():
        raise RuntimeError("No MUSA device available")
    index = api.current_device()
    name = api.get_device_name(index)
    if not re.search(r"\bS5000\b", name, re.I):
        raise RuntimeError(f"Expected an MTT S5000, found {name}")
    return {"index": index, "name": name, "properties": str(api.get_device_properties(index))}


def check_target(target):
    if str(target.backend).lower() not in ("musa", "mthreads", "mtgpu"):
        raise RuntimeError(f"Unrecognized Triton backend: {target}")
    if str(target.arch).lower() not in ("31", "mp31", "mp_31"):
        raise RuntimeError(f"Unrecognized architecture: {target}")
    return str(target)


def inspect_stack():
    result = {"status": "unverified", "packages": {}, "tools": {
        name: shutil.which(name) if sys.platform.startswith("linux") else None
        for name in ("mthreads-gmi", "mcc", "mcu", "msys")}}
    for name in ("torch", "torch_musa", "triton", "triton-musa", "flagtree"):
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = None
    try:
        import torch
        import torch_musa  # noqa: F401 - registers torch.musa
        result["device"] = check_device(torch)
        import triton
        result["triton_path"] = triton.__file__
        result["triton_runtime_version"] = getattr(triton, "__version__", None)
        target = triton.runtime.driver.active.get_current_target()
        result["target"] = check_target(target)
        result["target_fields"] = {"backend": target.backend, "arch": str(target.arch),
                                   "warp_size": getattr(target, "warp_size", None)}
        result["status"] = "matched"
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = inspect_stack()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(data["status"], data.get("reason", data.get("target")))
    raise SystemExit(0 if data["status"] == "matched" else 2)
