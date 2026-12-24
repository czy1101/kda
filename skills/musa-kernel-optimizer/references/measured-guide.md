# MTT S5000 measurement guide

Scope: one S5000, FlagTree Triton 3.6.0, MUSA 5.3.0, native torch_musa.
Treat these observations as starting points. Do not dispatch on test shapes.
Use the same dtype, strides, masks and timing scope as the actual task.

## Obtain a timeline

The tested stack exposes MUPTI 1.4.0 and torch.profiler with MUSA activity.
Check `mthreads-gmi -q -d UTILIZATION,PERFORMANCE --json` for card-level
load. Neither this snapshot nor the installed MUPTI headers provide
per-kernel hardware counters. Do not change system monitoring.
See the [Torch-MUSA profiler documentation](https://docs.mthreads.com/torchmusa/torchmusa-doc-online/optimization/).

Use an authorized executor with a fresh output directory and a writable
task-local cache. S points to this skill's scripts and W to the workspace.

```sh
python "$S/torch_trace.py" --output "$W/trace"
```

The script warms a 512-square FP16 mm and add and captures three iterations.
Open trace.json locally in a Chrome Trace compatible viewer. Inspect the
device stream, CPU submission gaps and duration. kernels.json contains
positive-duration device events in microseconds. For a real operator
import `capture` from torch_trace and call `capture(launch, new_dir, repeat=9)`
after checking correctness and device availability. The callback should use
preallocated buffers. Synchronize dependencies from other streams explicitly.
Check that kernel names and counts match the actual program.

For KernelPilot expose the script through the task's approved paths. A smoke
profile example with S and W defined by the task environment:

```yaml
profile:
  tools:
    torch-musa:
      command: 'python "$S/torch_trace.py" --output "$W/capture"'
      export_command: 'cat "$W/capture/kernels.json"'
```

```sh
python scripts/kernelpilot.py discover-tools --workspace "$W"
python "$S/probe_capabilities.py" --workspace "$W" --tool torch-musa --kernel gemm
python scripts/kernelpilot.py strategy --workspace "$W"
```

Use a unique capture directory and the real symbol for each new task.
A verified timeline is level 2. Use level 1 only with a verified counter
profiler. See [Moore Perf options](profiling.md) if available.
A local shell setup that changes the working directory must return to W.
The tool discovery probe checks package presence. Actual capture and export
remain essential. Avoid treating the standalone smoke command as an operator
benchmark.

## Experiment commands

```sh
python "$S/study.py" --op gemm --dtype float16 --output "$W/fp16" --execute
python "$S/study.py" --op gemm --dtype bfloat16 --output "$W/bf16" --execute
python "$S/study.py" --op copy --output "$W/copy" --execute
python "$S/study.py" --op softmax --output "$W/softmax" --execute
python "$S/study.py" --op transfer --output "$W/transfer" --execute
python "$S/residual_softmax.py" --output "$W/fusion" --execute
```

Omit --execute on study.py to plan. Each group checks device load before
initialization. The check cannot guarantee exclusivity. Run one group at a
time. Review status and any trace-error.json. In a group, configurations
are shuffled for 15 rounds of eight launches. A separate nine-pass timeline
uses the recorded trace order. Keep the event envelope, which includes
submission gaps, separate from instrumented GPU durations. Repeated input
reuse warms caches. Mark CV above 5% as noisy and repeat uncertain cases.
The dtype option is for GEMM only. Other cases are FP32.

## What changed decisions on this machine

* GEMM: compare tiles 32 and 64 before choosing a pipeline. At K step 32
  with four warps, FP16 257 cubed favored 32 (40.72 vs 83.12 us device).
  1024 cubed favored 64 (41.72 vs 62.28 us). BF16 exhibited the same
  ordering. For 1024 FP16 at tile 64, increasing stages from one to three
  raised shared bytes from 16384 to 24576 and duration to 47.64 us.
  Two warps selected WMMA where four selected SQMMA. Check actual TTGIR.
* Copy: at 1,048,576 FP32 outputs, input strides 1/2/4 took 8.36/13.52/22.80
  us on the timeline. The stride changes the accessed footprint. Use matched
  layouts before attributing a change to cache behavior.
* Softmax: for 256 rows of width 4095, 1/4/8 warps took 131.96/15.72/11.56
  us on the timeline. Small widths showed much smaller differences.
* Transfer: a 32-square FP32 descriptor load in a 2048-square copy required
  a process-local Triton allocator. LLVM showed llvm.musa.tme.ld.tile.2d.
  The trace contained an extra KernelFill before each descriptor kernel.
  Record it separately. The descriptor was slower here. This test does
  not settle TME throughput with overlapping compute.
* Fusion: preallocated FP32 residual plus softmax at 2048 by 4096 took
  130.95 vs 81.62 us and 134.81 vs 85.06 us in two processes. The split
  form wrote and reread an intermediate and issued one extra launch.
  Their separate contributions were not isolated.
* TLE: an isolated `tle_scan.py --execute --output NEW_DIR` probe verified
  one-warp int32 exclusive prefix and total for 32, 128 and 256 values.
  This tests one primitive. Apply the project Wiki/API gate before using
  TLE for a task. Compiler markers alone do not validate warp specialization.

For binary inspection start with `llvm-readelf -h FILE` and `llvm-objdump -h FILE`
from the MUSA SDK. Here -d returned help text even with a successful exit.
Reject it as ISA evidence. Use TTGIR, LLVM IR and measured timing instead.
