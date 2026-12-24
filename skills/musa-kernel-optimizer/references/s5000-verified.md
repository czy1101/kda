# S5000 evidence from a single Linux container

## Runtime observed on 2026-12-17

The native torch_musa stack reported MTT S5000, capability 3.1, 60
multiprocessors and 60 MB L2. FlagTree Triton 3.6.0 reported
`GPUTarget(backend='musa', arch=31, warp_size=32)`. The torch and torch_musa
builds were `2.13.0.post1+musa20261110`, with MCC 5.3.0. Package metadata
alone missed Triton. Record `triton.__version__` and the module path.
Use the effective compiler target to interpret warp layouts in this build.
Neither Moore Perf executable was on PATH. No counters were collected.

## Reproducible lowering example

A 256 × 256 × 256 FP16 GEMM with FP32 accumulation, 32 × 32 × 32 tiles,
four warps and one stage produced a correct constant-input smoke result.
The launched specialization exposed `source`, `ttir`, `ttgir`, `llir` and
`mubin`. Archive the binary as bytes. Preserve the original manifest and
check its hashes before comparing runs.

| Stage | Observed evidence | Interpretation |
| --- | --- | --- |
| TTGIR | `#ttg.musa_sqmma`, `mtgpu.sqmma` and `mtgpu.sqmma_wait` | The encoding, compute operation and wait are separate features. |
| LLVM IR | Eight call sites for `llvm.musa.sqmma.fmma.m32n32k32.mma` | Inspect the unrolled reduction. Exclude declarations, descriptor creation and waits from the call count. |
| Metadata | 24 registers, 0 spills, 4096 shared bytes | Compare against matched builds. These fields alone cannot establish achieved occupancy. |
| FP32 copy control | 16 registers, 0 spills, 0 shared bytes, no SQMMA matches | Check for false positives in the static analyzer. |

The shared compiler helper now expects `mubin` for MUSA. Earlier manifests
may list missing `asm` despite a valid binary. Check the artifact inventory.
The example establishes a generated code path only. It does not validate
TME, general BF16 correctness, TLE availability, matrix throughput or peak utilization.

## BF16 edge smoke test

After a busy-device deferral, a 257 × 257 × 257 BF16 GEMM with FP32
accumulation passed the constant-input check on 64 × 64 output tiles,
K step 32, four warps and one stage. The compiler reported 145 registers,
0 spills and 16384 shared bytes. The TTGIR contained one SQMMA operation
and a wait. The LLVM body contained one matching matrix call site.
Different shapes, precision and tiling prevent direct speed comparisons
with the FP16 example. Retest nonuniform values before using the pattern
in a production operator.

## Next controlled tests

1. Verify numerical behavior using nonuniform inputs and an independent
   reference before adopting a candidate. Include nonmultiples of K and
   masked M/N edges. Constant fixtures detect only a subset of errors.
2. For the same workload compare 32 and 64 output tiles. Hold stages and
   warps fixed. Inspect SQMMA shape, conversion count, spills and waits.
3. Vary stage count separately and look for movement of loads and waits.
   Require direct evidence before attributing a change to TME.
4. For copy tests use a working set larger than reported L2 before studying
   sustained bandwidth. Short repeated copies are launch/cache diagnostics.
5. Reject noisy results as evidence for promotion. Preserve raw samples and
   rerun under stable load. A batch changes the timing boundary and must be
   identical on both sides.
