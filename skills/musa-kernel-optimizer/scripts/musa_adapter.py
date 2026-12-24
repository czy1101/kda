"""Bind the common Triton probes to the active native MUSA device."""
from probe_environment import inspect_stack


def build_musa(config):
    stack = inspect_stack()
    if stack["status"] != "matched":
        raise RuntimeError(stack["reason"])
    import torch
    from kda_evidence.microbench_adapter import build_adapter

    versions = dict(stack, backend="musa", runtime_target=stack["target"])
    return build_adapter(config, torch.musa, "musa", "musa", stack["device"]["name"], versions)
