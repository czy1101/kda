# Profiling on Linux

For a tested torch-musa timeline route see the [measured guide](measured-guide.md).

Run `discover-tools` against the task environment. The backend lists executable
names. Confirm tool identity and version, especially for `msys`. Capture and
export must belong to the same invocation. Use a fresh output path and check
the actual CLI help for that installation.

| Question | Tool and example capture | Evidence |
| --- | --- | --- |
| Which launch or gap dominates? | [Moore Perf System](https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_system/user_guide/), `msys profile ./app` | Trace launch order, stream dependencies, copies, host synchronization and idle intervals. |
| Which kernel resource needs attention? | [Moore Perf Compute](https://docs.mthreads.com/mooreperf/mooreperf-doc-online/moore_perf_compute/quickstart/), `mcu -k matmul -o run.mcu-rep ./app` | Match the selected kernel, device, shape and invocation. Save counter names, units and replay settings. |
| Can the framework isolate the stage? | [Torch-MUSA profiler](https://docs.mthreads.com/torchmusa/torchmusa-doc-online/optimization/) | Import torch_musa before profiler modules. Verify device activities are present. |

The Compute quickstart documents conflicts with MTDCGM monitoring. Record
resource or permission conflicts and fall back when policy permits. Leave
monitoring services unchanged. Keep instrumented runs out of the formal score.

## Verify a contracted tool

Set `profile.tools.mcu.command` and `export_command` in the task, or the
equivalent `msys` fields. The task exporter must read the fresh native report
and print normalized JSON such as `{"kernels":[{"name":"example","duration_us":1.0}]}`
(synthetic schema example) or CSV with explicit columns. Convert units in the
exporter. Native reports and progress messages alone cannot establish success.

```sh
python "$S/probe_capabilities.py" --workspace "$W" --tool mcu --kernel 'actual_kernel_name'
python scripts/kernelpilot.py strategy --workspace "$W"
```

Choose a narrow regex for the real symbol. For CSV use `--format csv`,
`--name-column` and `--value-column`. Check the report identity manually.
The validator requires a positive finite matching measurement. It consumes
the capture budget and records failures. Recompute strategy on failure.
Level 1 means a verified kernel tool, 2 a verified timeline tool and 3 no
verified selected profiler. Use the task stop rule if profiling is required.

## Without counters

Warm the selected specialization and preallocate buffers. Compare an empty
host boundary, synchronized operator timing and a same-stream event interval
after checking event units against a longer synchronized batch. For multiple
streams join dependencies before the end marker. Change one data dependency,
layout or launch dimension at a time. A timing change alone cannot identify
cache hit rate, occupancy or hardware stalls.
