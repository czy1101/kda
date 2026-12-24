# MCU with an isolated MUSA runtime

A single S5000 with Ubuntu 24.04.4, default MUSA 5.3.0 and MCU 1.3.1
aborted after opening a performance data file. A child process using the
5.2.0 user-mode compute library, GPU compiler libraries, musart 5.2.0 and
MUPTI 1.3.0 completed both native and FlagTree copy captures in the same
container. The kernel driver and default toolchain remained unchanged.
The library combination was tested as a unit. No individual library is
established as the sole cause.

## Route a task

On a new host first test the available MCU. For an isolated installation,
provide an executable named `mcu` in a task-specific bin directory. Point
`MCU52_ROOT` at its parent and `KDA_MUSA_SCRIPTS` at this skill's scripts
through the task launcher's environment. A wrapper may use `MCU_BIN` to
select the real binary. Avoid a recursive wrapper. Apply the alternate
library search path only to MCU and its child. Keep the reference,
correctness and official benchmark on the original stack.

```yaml
environment:
  shell: bash
  setup: |
    export PATH="$MCU52_ROOT/bin:$PATH"
profile:
  tools:
    mcu:
      command: >-
        mkdir capture && mcu --devices 0 -k copy_kernel -c 1
        --metrics gpu__time_duration.max,mp__cycles_elapsed.max,l1__load_requests.sum,ddr__read_bytes.sum,launch__block_size
        -o "$PWD/capture/result.mcu-rep" python triton_check.py >capture/mcu.log 2>&1
      export_command: python "$KDA_MUSA_SCRIPTS/mcu_export.py" capture/result.mcu-rep capture/mcu.log copy_kernel
```

Replace the script, symbol, logical device and fresh output directory for
the actual task. Avoid other profiling sessions or busy GPUs. Run the
following in the KDA controller with W pointing to the task workspace:

```sh
python scripts/kernelpilot.py discover-tools --workspace "$W"
python "$KDA_MUSA_SCRIPTS/probe_capabilities.py" --workspace "$W" --tool mcu --kernel '^copy_kernel$' --timeout 90
python scripts/kernelpilot.py strategy --workspace "$W"
```

The exporter targets a single capture with MCU 1.3.1's English CLI output.
It requires a matching report path, one kernel, nonempty counter and device
tables, positive measured time and cycles. Other metrics can legitimately
be zero. Preserve the matching log with the original report. Analyze the
pair before moving it since the log records an absolute capture path.

A verified capture gives level 1. If no rows or a CLI failure occur, retain
the failure, inspect the task setup and use the verified Torch-MUSA timeline
route when permitted. Avoid using instrumented durations as a formal score.
Check numerical behavior, specialization and launch geometry for each real
operator before interpreting a 5.2.0 profile alongside a 5.3.0 benchmark.
