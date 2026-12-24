"""Capture a warmed MUSA workload and validate Chrome trace kernel events."""
import argparse
import json
import math
from pathlib import Path


def kernels(trace):
    rows = []
    for event in trace["traceEvents"]:
        if event.get("ph") != "X" or event.get("cat", "").lower() not in ("kernel", "gpu_kernel"):
            continue
        duration = float(event.get("dur", 0))
        if duration <= 0 or not math.isfinite(duration) or not event.get("name"):
            continue
        args = event.get("args", {})
        rows.append(dict(name=event["name"], duration_us=duration, start_us=event["ts"],
                         stream=args.get("stream"), device=args.get("device")))
    if not rows:
        raise ValueError("No positive-duration device kernels in this trace")
    return rows


def capture(launch, directory, repeat=3):
    import torch
    import torch_musa
    from torch.profiler import ProfilerActivity as A, profile, supported_activities

    activity = getattr(A, "MUSA", None) or getattr(A, "PrivateUse1", None)
    if activity is None or activity not in supported_activities():
        raise RuntimeError("MUSA profiling is unavailable")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for _ in range(3):
        launch()
    torch.musa.synchronize()
    with profile(activities=[A.CPU, activity], record_shapes=True) as prof:
        for _ in range(repeat):
            launch()
        torch.musa.synchronize()
    path = directory / "trace.json"
    prof.export_chrome_trace(str(path))
    rows = kernels(json.loads(path.read_text()))
    result = {"kernels": rows, "iterations": repeat, "diagnostic_only": True}
    (directory / "kernels.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    from idle_guard import before_run
    reason = before_run()
    if reason:
        raise SystemExit(reason)
    import torch
    import torch_musa
    from probe_environment import check_device
    check_device(torch)
    a = torch.ones((512, 512), device="musa", dtype=torch.float16)
    b = torch.empty_like(a)
    c = torch.empty_like(a)

    def launch():
        torch.mm(a, a, out=b)
        torch.add(b, 1, out=c)

    result = capture(launch, args.output)
    if len(result["kernels"]) < 2 * result["iterations"]:
        raise ValueError("Expected both GEMM and add for each iteration")
    torch.testing.assert_close(c, torch.full_like(c, 513))
    print(len(result["kernels"]), "kernel events")


if __name__ == "__main__":
    main()
