"""Bind the shared probes to a verified PPU."""
from kda_evidence.microbench_adapter import build_adapter


def build(config):
    import torch
    import triton
    from kda_evidence.common import run
    import importlib.metadata
    if not torch.cuda.is_available():
        raise RuntimeError("没有可用的兼容设备接口")
    name = torch.cuda.get_device_name()
    if not any(word in name.lower() for word in ("ppu", "810")):
        raise RuntimeError("设备未识别为 PPU；拒绝用其他设备冒充 PPU 验证")
    versions = {"torch": torch.__version__, "triton": triton.__version__,
                "triton_path": triton.__file__,
                "runtime_target": str(triton.runtime.driver.active.get_current_target()),
                "driver_status": run(["ppu-smi", "-v"], timeout=5)}
    for package in ("flagtree", "triton-for-sail"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    # The command timestamp is provenance, not a comparison dimension.
    versions["driver_status"].pop("tested_at", None)

    return build_adapter(config, torch.cuda, "cuda", "ppu", name, versions)
