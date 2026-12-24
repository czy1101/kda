# Experiments and compiler evidence

## Before the first baseline

1. Identify the public entry point, vendor registry, benchmark and marker,
   actual imported implementation and dispatched kernels. Follow the project's
   routing model. Keep the vendor implementation independent where required.
   Check the canonical upstream algorithm and its revision, then compare the
   local API and a sibling backend. Resolve differences explicitly. A portable
   implementation or a passing benchmark alone cannot establish semantics.
2. Build small deterministic examples that distinguish plausible interpretations.
   For paged attention, try asymmetric query/key lengths, finite bias extent,
   empty rows, one-sided windows, signed bounds, causal precedence, strided
   pages, grouped heads and different value dimensions. Check caller-provided
   outputs and default arguments. Compare against an independent numerical
   reference. State when only upstream source semantics were checked.
3. Check launch controls separately. Test omitted, explicit single, explicit
   multiple and automatic split settings according to the upstream contract.
   Verify the grid and merge launch as well as the result. A fixed split count
   can still use dynamic tiles. Never override an explicit count to win a
   benchmark. Test aliases, environment defaults, explicit overrides, invalid
   values and unavailable providers through the public API.
4. Trace the timer to its actual implementation. For FlagAttention on MUSA,
   confirm the benchmark reaches `triton.testing.do_bench` when that is the
   selected protocol. If adapting the shared timer is authorized, apply the
   same change to every version **before** measuring the unoptimized kernel.
   Rebase all timings after a protocol change. Never credit timer replacement,
   cache state or removal of synchronization as a kernel speedup.
5. Save the original implementation and distinguish features already present
   from new work. Record seeds, actual layouts, preallocation, token/page
   mapping, precision, compiler revision and the measured call boundary.
   Confirm the device and competing load. A container can see total device
   memory without seeing all owner PIDs. Do not terminate jobs, reset a
   device or leave the authorized container to diagnose this discrepancy.
   Label explicitly requested shared-load runs and repeat when idle if feasible.

## Match the compiled path

For an authorized adapter that exposes the launched kernel and provenance via
`compiled()`, set provenance `backend` to `musa`. Include the source hash,
signature, shape, strides, dtype, grid, config, target, versions and candidate.
Keep all returned assembly keys and binary blobs. For missing outputs record
the compiler version and available keys. Use the actual binary tools shipped
with that compiler. Never decode MUSA binaries as PPU or CUDA objects.

```sh
D=scripts/kda_evidence
python "$D/collect_compiler_artifacts.py" --adapter "$W/adapter.py" --output "$W/profile/new-ir"
python "$D/analyze_compiler_artifacts.py" --manifest "$W/profile/base-ir/manifest.json" --compare "$W/profile/new-ir/manifest.json" --output "$W/profile/diff.json"
python "$D/benchmark_kernel.py" --adapter "$W/adapter.py" --output "$W/profile/new.json"
python "$D/compare_experiments.py" --baseline "$W/profile/base.json" --candidate "$W/profile/new.json" --output "$W/profile/comparison.json"
```

Use the timing adapter contract in `benchmark_kernel.py`. Keep launch and event
recording on the same MUSA stream. Preserve source hashes and inspect how
loads, layout conversions, dot, reductions and waits lower through available
Triton and LLVM IR. Static pattern counts are leads. Check dataflow and
resource metadata for the exact specialization before inferring a mechanism.

## Choose one comparison

| Symptom | Controlled change | Check and reject if |
| --- | --- | --- |
| Strided reads | Keep logical elements fixed and vary input stride, then make the fastest dimension contiguous. Include any repack in the operator total. | A faster kernel loses its gain to repacking, or address alignment changed between controls. |
| GEMM throughput | Fix K and dtype, sweep M/N tiles with one stage count, then vary stages at the best viable tile. Inspect accumulator layout and shared memory. | More staging raises spills or wait time and total latency fails to improve. |
| Reduction or softmax | Compare single-row ownership and split reduction. Include partial writes and the merge launch. | Long rows improve but the weighted matrix regresses, or masked tails alter normalization. |
| Attention | Compare recomputation with storing intermediate scores. Keep scaling, causal masks, accumulation and output dtype fixed. | A second layout transform cancels the saved reads or fully masked rows violate reference semantics. |
| Launch gaps | Compare a fused pair against the original pair with the same producer inputs and final output. | Lost concurrency or extra live state offsets the removed launch. |

Treat SQMMA, TME and warp specialization in the shared TLE notes as
version-dependent hypotheses. Verify primitive support with a minimal
compile and correctness run, then look for the intended lowering and compare
against a matched Triton control. Preserve non-multiple tails, unusual strides,
near-zero values and high dynamic range cases allowed by the contract.

## Validate shape generalization

Different input regimes can have different bottlenecks. Reuse a common kernel
where practical. Specialize only when the task permits it and a measured change
in the algorithm or hardware behavior justifies the extra complexity. Never
dispatch on a benchmark case ID or copy its exact sizes into a lookup table
solely to improve the score.

### Design the experiment before tuning

1. Identify the quantities that change work per block, available parallelism,
   reuse and resource pressure. For attention, consider query rows per KV head,
   visible KV tiles after masking, batch size, head grouping, padded Q/K and V
   dimensions, strides and dtype. A small query grid with many KV tiles may
   benefit from splitting. A larger grid may already saturate the device.
2. Sample representative workloads and stress cases within the authorized
   input domain. Include aligned and ragged tails, short and long sequences,
   and legal sizes immediately below, at and above proposed thresholds.
   Vary one feature at a time near boundaries, then check interactions such
   as batch size and sequence length. Use stratified samples when a full
   product is impractical.
3. Separate offline search, rule selection and independent evaluation by
   shape. Changing only the random seed tests repeatability. Reserve unseen
   shapes for the final check and keep formal acceptance separate. If a
   failure informs a revised rule, evaluate it on fresh held-out shapes.
   If the contract limits testing to a fixed list, state that limitation.

### Search offline and simplify dispatch

- Preserve the original implementation. Sweep feasible tile heights and
  widths jointly, then test warps, pipeline stages and interacting settings.
  Reject invalid configurations with a recorded reason. Verify numerical
  correctness before ranking timings, including partial tiles and empty rows.
- Measure the original, fixed controls and selected policy with identical
  inputs, warmup, synchronization, output allocation and timing boundaries.
  Interleave repeated runs and measure the selected configuration directly
  as a control for dispatch cost and noise. Keep explicit split counts fixed
  during tiling experiments. Measure automatic splitting separately, including
  temporary allocation and merge time. Count a timer change as a new baseline.
- Inspect actual specializations on both sides of a performance cliff.
  On MUSA, reducing a tile can change QK lowering from SQMMA to WMMA even
  when shared memory falls. Check QK and PV separately in Triton GPU IR,
  then compare layout conversions, generated code and matched profiler
  evidence for grid size, registers, shared memory and memory requests.
  Distinguish observed differences from inferred causes.
- Select the strongest viable fixed control on tuning data using the task
  weights. Fit a small number of rules to stable crossovers on validation
  shapes. Prefer features already available on the host. Avoid device
  synchronization for dispatch. Retain a rule only when repeatable benefit
  or required resource coverage justifies it. Compare against the same
  frozen fixed control on held-out inputs.

### Report the cost of a selection

For each shape `s`, use the same latency statistic for every correct,
feasible candidate measured on that shape. Compute

```text
best(s) = min latency(s, c) over the measured candidates
regret(s) = selected_latency(s) / best(s) - 1
fixed_speedup(s) = fixed_latency(s) / selected_latency(s)
```

Report the search space and coverage, per-regime sample counts, mean, P95
and worst regret, the worst shape, and the fraction within a stated tolerance
of the measured best. Include repeat variation, the original baseline and the
fixed comparison. Record unsupported, failed and unmeasured cases separately.
Never drop a policy correctness failure from acceptance or silently change the
denominator. The per-shape best is a diagnostic lower bound on measured
candidate latencies, not a deployable fixed configuration.

For example, 105 microseconds against a measured best of 100 gives 5% regret.
A project may track coverage within 5% when timing noise permits. Choose
tolerances and workload weights before evaluation. Follow the task contract
for promotion and keep diagnostic scores separate from formal results.

## Verify the implementation to ship

- Keep only supported paths with measured benefit or a correctness purpose.
  Remove experiments and redundant checks. Preserve required input constraints
  and the public signature. Use project naming conventions for kernels.
- For optional compiler flags, inspect the installed backend's accepted
  options and upstream tagged sources. Record first confirmed support per
  branch when relevant. Development builds and backports make version strings
  unreliable. Detect paired features together at import time when safe, or
  once per relevant target. Do not initialize a device just to probe an import.
  Keep required flags independent. Test full, partial and missing capability
  sets and distinguish simulations from tests on real older compilers.
- Validate the final source after every compatibility or routing change.
  Exercise the real public import, correctness suite, marker benchmark and
  affected edge cases. If asked for a terminal command, verify the marker and
  working directory and include pytest output capture disabling (`-s`).
- For a cold-cache optest run, use an isolated snapshot matching the intended
  commit or staged tree, a new process, fresh tool/runtime cache directories
  and the requested base data. Never clear shared caches. Verify the selected
  operator, hardware, base-data keys, units, per-row factors and aggregate
  against the harness output. Report skipped tests separately. Cold compilation
  and the benchmark's warmed latency describe different measurements.
- Keep original-to-optimized speedup on the same device, optional algorithm
  comparisons, and hardware-normalized optest scores separate. When a change
  affects benchmarking for other operators, disclose its scope. If only
  targeted tests were repeated after an edit, label older optest scores with
  their tested revision and avoid attributing them to the new code.
