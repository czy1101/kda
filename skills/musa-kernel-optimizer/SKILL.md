---
name: musa-kernel-optimizer
description: Diagnose, optimize and review Triton operators on Moore Threads MTT S5000 (MUSA mp_31). Use for S5000 porting, profiling, compiler compatibility, controlled benchmarks, cumulative ablations and pre-PR verification.
---

# MTT S5000 operator optimization

Read the operator workspace's `.kernelpilot/task.yaml`. Preserve the original
source and best correct checkpoint. Keep outputs in the separate task workspace.
Use the contracted execution environment and KDA controlled transport for remote work.
A minimal target fragment is

```yaml
target:
  backend: musa
  arch: mp_31
  device: "MTT S5000"
  language: triton
```

1. Check the [device and software stack](references/s5000.md). Resolve the
   current MUSA ordinal, device model, compiler target and package versions.
   If they disagree, keep the result unverified and limit work to static review.
2. [Verify semantics and lock timing](references/experiments.md#before-the-first-baseline)
   before measuring version zero. Reproduce the formal reference and unmodified implementation on the entire
   required shape, stride and dtype matrix. Save tolerances, seed, source hashes,
   warmup, timing boundary and aggregation. Resolve correctness failures first.
3. Run KernelPilot `discover-tools` and `strategy`. Follow the
   [profiling procedure](references/profiling.md) to validate capture/export,
   or use synchronized stage timings when profiling is optional and unavailable.
4. Rank critical-path stages by contribution. For a serial fraction f accelerated
   by s, estimate total speedup as `1 / (1 - f + f / s)`. Account for overlap
   before applying this estimate. Capture the exact launched specialization.
5. Pick a [controlled experiment](references/experiments.md). State a competing
   explanation and a result that would reject the hypothesis. Change one factor
   or ablate an interacting set. Recheck generated code, numerical behavior,
   kernel time and total time on representative regimes, then the full matrix.
   When tuning tiles, split counts or dispatch, follow the
   [shape generalization procedure](references/experiments.md#validate-shape-generalization).
   Compare a simple fixed configuration with the proposed policy on unseen
   shapes. Explain each boundary with measurements on both sides. Report the
   worst regression and limit claims to the coverage actually tested.
6. Compare matched runs, interleaving parent and candidate for small differences.
   Record raw samples, slowdowns, rejected candidates and missing evidence.
   Report measured effects separately from inferred causes. Apply the task's
   promotion rule and restore the best approved candidate on rejection.
7. [Verify the implementation to ship](references/experiments.md#verify-the-implementation-to-ship).
   For cumulative reports, include every agreed shape after every retained step.
   For PR work, follow the [review and submission guide](../operator-optimization-report/references/pull-request.md).
   Keep reporting, committing, pushing and opening a PR within the requested scope.

For all candidates, including experiments, avoid inline assembly and manual
caching or reuse of compiled launchers. Use ordinary Triton JIT launches.
Do not add TLE paths without a demonstrated benefit and supported implementation.

Use [shared TLE notes, section 6](../tle-optimization/references/tle-backends.md)
only for candidate ideas. Enable TLE only under the task policy after
`assess-tle` confirms the project Wiki and the API in the actual environment.
For reporting, use [operator-optimization-report](../operator-optimization-report/SKILL.md).

## MCU hardware counters

Use the [isolated MCU guide](references/isolated-mcu.md) for a tested
single-kernel capture, report validation and optional per-process MUSA
runtime selection. Classify empty reports as unverified.

## Measured experiments and GPU timeline

Follow the [measured guide](references/measured-guide.md) for Torch-MUSA
capture and export, a bounded GEMM/softmax/copy/descriptor matrix, TLE scan
checks and a two-kernel versus fused comparison. Prefer a verified timeline
when hardware counters are unavailable.

## Verified S5000 path

Read [S5000 compiler evidence](references/s5000-verified.md) before interpreting
SQMMA, binary output, resource metadata or the no-counter route. Check the
current workload before initializing the runtime. On a busy shared machine
work from archived manifests and defer new device tests.

## Helper entry points

Run from the KDA checkout with `W` set to an absolute task workspace. Use a
fresh output directory per experiment. Shared timing, export validation and compiler
helpers live in [kda_evidence](../../scripts/kda_evidence/).
Use the MUSA entry points below to select the correct device adapter.

```sh
S=skills/musa-kernel-optimizer/scripts
D=scripts/kda_evidence
python "$S/probe_environment.py" --output "$W/profile/environment.json"
python scripts/kernelpilot.py discover-tools --workspace "$W"
python scripts/kernelpilot.py strategy --workspace "$W"
python "$S/run_microbenchmarks.py" --output "$W/profile/copy-plan" --modes copy --sizes 65536 1048576
python "$S/run_microbenchmarks.py" --output "$W/profile/gemm-plan" --modes gemm --sizes 256 512 --blocks 32 64 --dtype bf16
```

Use `--batch 8` for short kernels after confirming that reusing the same
buffers is appropriate. Record batch size and compare only matched protocols.
The MUSA launcher checks a single S5000 through `mthreads-gmi` before each
worker. A busy, ambiguous or unavailable device produces a blocked plan
and exit code 2. The conservative default requires 0% reported utilization
and at most 512 MiB in use. This is a local scheduling heuristic. It cannot
reserve the device or rule out another job starting later.

Summarize a completed or blocked matrix offline with
`python "$S/summarize_run.py" "$W/profile/run" --output "$W/profile/summary.json"`.
Check per-case status, verified artifact hashes, sample variation and static
instruction evidence. The summary is diagnostic only.

The probe returns 2 on an unverified stack. Microbenchmarks only plan by
default. To execute an approved matrix, repeat with a new directory and
`--execute`. Check every result status, including budget skips. Run helpers
on the executor only through approved commands. No driver, clock or service changes.
