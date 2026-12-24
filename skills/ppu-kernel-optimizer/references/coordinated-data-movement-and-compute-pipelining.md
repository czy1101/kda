# Coordinated data-movement and compute pipelining

Use this candidate pattern for PPU matrix loops whose measured cost suggests
exposed operand supply, layout conversion, or operand lifetime pressure. It
coordinates when data enters Shared memory, when fragments enter compute
registers, and how adjacent iterations overlap. It does not change the operator
algorithm or guarantee a gain. Read [compiler analysis](compiler-analysis.md)
and [matrix and transfer lessons](matrix-and-transfer-lessons.md) first.

## Establish the opportunity

Measure the actual slow kernel, its share of the formal invocation, and its
iteration regimes before editing. Trace each operand through global memory,
Shared memory, register layout, matrix instructions, and waits. Identify which
operand is invariant, reused, small, or consumed late. Static load/wait counts
alone do not identify a runtime bottleneck.

Write competing explanations and falsifying observations. A small-vector load
may add a dependency or layout conversion; an early fragment load may extend
register lifetimes; a pipeline may lack independent buffers. Use profiler
results or controlled probes to distinguish these explanations. Do not infer
bandwidth saturation merely because the source contains many loads.

## One coordinated candidate

| Data role | Candidate arrangement | Required check |
|---|---|---|
| Regular bulk tiles | Prefetch global-to-Shared data early across iterations | Async lowering, alignment, masks and wait dependencies |
| Small gate or metadata vectors | Read directly into registers when Shared staging is an evidenced cost | Load semantics, layout, compiler effects and duplication |
| Late-consumed matrix operand | Materialize compute fragments near their consumer | Shared-to-register load position and live ranges |
| Adjacent iterations | Provide independent Shared buffers and suitable stages | Physical allocation, tokens, waits and resources |

For an attention-like loop, Q/K feed the first matrix operation and V feeds a
later one after score processing. Prefetch bulk tiles early but move V fragment
materialization closer to the second matrix operation. Gate vectors may follow
a separate register path. For other chained matrix loops, derive these roles
from dependencies rather than operand names or benchmark case IDs.

Conceptual schedule, not literal Triton code:

```text
prologue: stage bulk tiles into independent Shared slots
iteration i:
    maintain safe prefetch for future iteration(s)
    wait for the operands required by this iteration
    materialize early fragments; perform first matrix operation
    read small vectors; perform dependent elementwise/reduction work
    materialize late fragments; perform second matrix operation
    advance buffer indices and dependency tokens safely
```

Moving a source `tl.load` later does not prove the global transfer starts later.
A pipeline pass can hoist global-to-Shared copies while delaying the
Shared-to-register `local_load`. Inspect both paths and final ISA. Do not claim
shorter register lifetimes from source ordering alone. Set stages and tiles to
support the dataflow hypothesis after inspecting the hardware path; changing
`num_stages` alone is not the method.

## Compiler side effects are part of the mechanism

One observed FlagTree/Triton lowering made a small gate load consequential.
Memory-reading inline assembly used `is_pure=False`. That compiler revision
conservatively modeled the opaque assembly with both Read and Write memory
effects. Its loop-invariant code motion (LICM) would hoist loads only from loops
without writing effects. An otherwise invariant Q load therefore remained in
the loop, and a later pipeline pass included Q in the double-buffered bulk path.
This changed much more than the bytes used by the gate vector.

This is a version-specific observation to revalidate, not a recommendation to
inhibit LICM or reload invariant operands. Trace dumps immediately before and
after LICM and pipelining; inspect the compiler pass and memory-effect
implementation. A conservative Write effect does not mean the native load
actually modifies Q or any other input.

Never mark a memory-reading operation pure to obtain desired hoisting. Preserve
truthful memory effects. For justified native assembly, verify address width,
constraints, packing, dtype conversion, predicates, and zero initialization of
masked lanes when zero is the original neutral value. Opaque operations can
also survive as duplicated layout paths. Inspect their number and placement;
assembly is not automatically a register-saving or layout-preserving primitive.

Record compiler version, source hash, specialization, launch options and
binary/artifact identity. Reassess after compiler upgrades. Do not patch the
compiler unless separately authorized.

## Verify buffering inside nested loops

When the outer loop establishes a reusable operand and the inner loop streams
independent tiles, scope `tl.range(..., num_stages=...)` to the streaming loop.
Keep the launch configuration fixed for the first comparison. Check the
compiled specialization for each relevant dtype and tile layout.

Trace each streamed operand from `ttg.async_copy_global_to_local` to its shared
memory descriptor, commit, wait and first consumer. A single reusable slot
with a full wait at loop entry and the next copy after the final dot can
serialize successive tiles despite async instructions in the ISA. Look for
distinct rotating slots and a wait that permits later groups to remain in
flight. Wait counts refer to groups, not buffer slots. Verify final ISA too.
Neither count measures runtime overlap.

Compare a shallow loop, the compiler default and a deeper pipeline. A further
increase can raise peak shared memory and lose time even with fewer reported
spills. Unrolling alone can duplicate work or increase register pressure.
Check loop prologue and drain costs before flattening nested loops. A flatter
schedule can win for one layout and lose for another. Validate only defined
regions of partial workspaces and compare the complete output on replay.

## Evidence needed to retain the candidate

Compare the same specialization of parent and candidate:

1. **Dataflow and passes:** archive source, TTIR, TTGIR, LLVM IR, available ISA,
   and pass snapshots where paths diverge. Follow bulk copies, direct vector
   loads, fragment loads and consuming matrix instructions.
2. **Physical buffers:** verify allocations such as a `2 x tile` Shared
   descriptor, prologue copies, ring indices, carried tokens and waits. Three
   software stages can produce two physical buffers in a particular lowering.
   A stage count or async opcode alone does not prove overlap.
3. **Wait scope:** determine which operands share a wait and which future groups
   remain in flight. An async wait group count is not a cycle count, tile count,
   or proof that every transfer is hidden.
4. **Resources:** compare registers, spills, Shared bytes, layout conversions
   and fragment-to-consumer placement. Separate prologue, steady-state loop and
   epilogue. Static instruction sites and instruction distance are not dynamic
   counts, cycles or stall measurements.
5. **Timing:** measure uninstrumented device kernel time and the formal complete
   invocation. Use a verified profiler such as asys when available. Graph timing
   can diagnose host enqueue gaps but does not replace the formal benchmark.
6. **Correctness:** preserve masks, strides, boundaries, pruning, precision,
   accumulation, reduction and output semantics. Reordering arithmetic can
   change FMA contraction and rounding; preserve the numerical contract rather
   than relaxing tolerances for a speedup.

A candidate can win with more Shared bytes, static waits, or registers. Fewer
instructions or registers need not improve latency. Do not claim higher
occupancy, fewer hardware stalls, better cache hit rate, or less DRAM traffic
without evidence for that specific claim. Repeated Q transfers alone do not
reveal cache behavior.

## Attribute the interaction with matched ablations

After establishing the combined result, remove one arrangement at a time while
holding shapes, inputs, tiles, launch parameters and numerical behavior fixed.
Where practical, add pairwise or small factorial experiments. Retain negative
results. Each component need not win alone for the coherent candidate to work.

Recheck compiled paths after every ablation: one source edit can change LICM,
async eligibility, buffers and register pressure simultaneously. If those cannot
be separated, report a coupled software effect rather than assigning a fraction
of the gain to each line. A counterfactual restoring invariant-load hoisting
can test whether that difference matters, but must retain correctness and
disclose other compilation differences.

Follow [causal mechanism verification](causal-mechanism-verification.md) to
separate measured speedup, effective software change and proposed hardware
mechanism. Double buffers plus lower kernel latency support the candidate but
do not quantify how many transfer cycles were hidden.

## Applicability, counterexamples, and fallback

Masked or poorly aligned dimensions can prevent the expected async path. In an
observed masked lowering, the opaque load still blocked invariant-load hoisting,
but bulk copies did not become asynchronous; registers and spills increased
and kernel latency regressed. Verify eligibility across dtypes, alignment,
strides and tails instead of copying a favorable specialization or adding a
benchmark-specific dimension exception.

For short traversals or decode, prologue and drain may dominate. Derive actual
iteration counts from loop bounds, causal/window pruning and padding; sequence
length alone can misrepresent work. A short-sequence threshold or stage count
from one operator is not a PPU rule. Justify fallback dispatch using the operator
contract, compiled behavior, representative measurements and task authorization.
Validate branch boundaries and the unchanged fallback too.

Run the full required matrix, including small workloads, masked dimensions,
allowed noncontiguous layouts and all semantic modes. Report every regression,
repeat unstable comparisons and apply the current acceptance policy. Ordinary
full-call timing can include host enqueue gaps: do not label every small-case
change CPU noise or infer kernel regression solely from that timer.

Keep raw timings, per-shape tables, compiler dumps and task-specific code in the
task workspace. This reusable reference stores the method and counterexamples,
not a fixed performance promise. Separate measured facts, inferences and open
questions; identify the version and workload regime for each conclusion.
