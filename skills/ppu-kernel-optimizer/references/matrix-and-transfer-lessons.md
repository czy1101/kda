# PPU matrix and transfer lessons

The original observations came from PPU-ZW810E work on 2026-11-01 using
PyTorch 2.10, Triton 3.6 and the installed FlagTree PPU backend. Sections 8–11
add patterns from later PPU experiments. Recheck lowering on the active stack.
Hardware capabilities, compiler implementation details, and performance outcomes
are different kinds of evidence. Compiler conditions below describe that observed
stack, not an ABI or a promise about another FlagTree revision. Use existing
capability knowledge directly; inspect the current lowering when a candidate
depends on its exact conditions. Keep task-specific sources, results and compiler
dumps in the task workspace rather than this skill.

## 1. Chained GEMMs: make the accumulator feed operand A

A dot result in MMA accumulator layout does not automatically become an efficient
input to the next dot. On the observed PPU compiler, the C-to-A conversion path
can reuse/repack the fragment through native half-precision MMA instead of a
general Shared round trip. Operand B does not have the same conversion path.

The observed `matchMmaV1AndDotOperandLayout` requires:

- MMA encoding version 1 and dot operand index 0 (A).
- `warpsPerCTA[1] == 1` and `vecSize == 1`.
- Non-FP32 elements and `kWidth == 32 / element_bit_width`.

Inspect `third_party/ppu/lib/TritonPPUGPUToLLVM/Utility.cpp` and
`ConvertLayoutOpToLLVM.cpp` for the actual revision. Inspect
`third_party/ppu/lib/TritonPPUGPUTransforms/AcceleratePPUMatmul.cpp` (or locate the
file by name if it moved) for warp assignment. In the observed implementation,
an eligible chain with M at least `16 * num_warps` can use an M-major
`[num_warps, 1]` warp distribution. This condition alone does not prove selection.

For a measured expensive chain, consider algebraically transposing its state or
intermediate so that the persistent accumulator becomes the next dot's A operand.
For example, changing a K-by-V state into a V-by-K state can align the value rows
with the warp distribution. A V tile of 64 and four warps is one tested pattern,
not a universal optimum. Compare task count and head/batch parallelism before
reducing the number of V tiles; small grids may need the prior orientation.

For a recurrent panel with independent value columns, test widening the
value tile and increasing the warp count proportionally. This keeps the
nominal accumulator rows per warp fixed while fewer programs request the
same key and transform panels. Count the remaining programs and check
TTGIR warp distribution, Shared allocation and final MMA instructions.
Compare both the recurrent kernel and the whole call, including state
stores. In a PPU test this helped a wide state but regressed a narrower
one. Holding the warp count fixed or keeping every key fragment live for
reuse also regressed. Reduced logical requests alone do not establish a
change in physical memory traffic.

Trace the exact selected TTGIR layout conversions into final ISA. Useful observed
signatures include `v.mma.f32.f16.m16n16k16` for FP32-accumulating FP16 GEMM and
`v.mma.f16.f16.m16n16k16` in the FP16 fragment-repack path. BF16 has its own
instruction variants. Attribute repack instructions to their lowering context:
an FP16 repack MMA does not mean that the numerical state accumulation was changed
to FP16. Conversely, absence of that literal FP16 mnemonic does not diagnose BF16.
The ordinary output GEMM may already use this path even when the state GEMM does
not; inspect both instead of assuming a pipeline-wide deficiency.

## 2. Control fragment lifetime, not just tile size

Transposing a persistent state can enable the native chain yet make the kernel
slower because a large operand-B fragment is replicated across M warps. The
observed compiler produced heavy spilling for a direct full-K transformation.

A useful alternative is to partition the contraction dimension into native-sized
pieces, retain separate FP32 state blocks, and stream the B tiles:

```text
prediction = dot(cast(state0), transpose(keys0))
prediction = dot(cast(state1), transpose(keys1), acc=prediction)
...
state0 = dot(weighted_values, reload(keys0), acc=state0 * decay)
state1 = dot(weighted_values, reload(keys1), acc=state1 * decay)
```

Splitting K128 into K64 pieces is a tested instance. Reloading a short-lived B
tile can be cheaper than keeping the replicated full-K operand live. Confirm
actual lifetimes and generated loads; source-level reloads may be eliminated.
Passing the decayed state as dot's accumulator also avoids an unnecessary separate
FP32 product where supported. Reassociation changes rounding, so check output and
final state against the unchanged numerical contract and independent reference.

More registers or nonzero spill can coexist with a faster operator. Fewer
registers can coexist with a slower one. Evaluate the complete tradeoff: fragment
conversion, live state, reloads, Shared buffers, synchronization, grid size and
end-to-end time. Do not optimize resource metadata as a standalone score.

## 3. Native-tile algebra can shorten serial solves

For a strictly lower triangular n-by-n matrix L, `L**n == 0`. This permits an
exact finite series in real arithmetic:

```text
(I + L)^(-1) = I - L + L^2 - ... + (-L)^(n-1)
P = -L
R = I + P
repeat log2(n)-1 times, when n is a power of two:
    P = P @ P
    R = R + R @ P
```

For n=16, three doublings cover powers through 15. Native 16-by-16 diagonal
solves and blockwise off-diagonal composition can replace a long serial row
extraction/reduction chain. Use only when strict triangularity, signs and block
dependencies are established. This is a finite polynomial, not a convergent
infinite-series approximation; its floating-point evaluation still introduces
rounding and can perform more matrix work than the serial method.

For FP32 block products, IEEE lowering may use scalar FMA while `tf32x3` can use
Tensor Cell instructions. TF32x3 is a numerical choice, not an equivalent alias
for IEEE FP32. Keep task tolerances fixed, preserve required FP32 accumulation,
compare precision modes with identical geometry, and test slow decay or other
error-amplifying inputs. Do not replace FP32 products with FP16 merely to trigger
MMA. Eliminating a full global KKT scratch is a separate dataflow opportunity;
verify both the saved allocation/traffic and the new solve cost.

## 4. AIU descriptors must describe physical pitch

In the observed TLE AIU lowering, a tensor-pointer async load forwarded base,
shape, offsets and order into AIU but did not preserve arbitrary strides.
Inspect `third_party/ppu/spec_cpp/lib/Dialect/Triton/Transforms/RewriteTensorPointer.cpp`,
especially `rewriteAIULoadOp`, before relying on strided descriptors in that stack.

A head-interleaved tensor `[B,T,H,K]` has time pitch `H*K`, even if the requested
logical tile is T-by-K. Simply marking its usual `(T,K)` block pointer async can
therefore read incorrect elements. Where the installed lowering requires packed
descriptors, describe the physical row width `(T,H*K)`, strides `(H*K,1)`, and
put the head offset in the physical column coordinate. Keep requested block
width K (or its partition). Apply the same reasoning separately to values and
inverse matrices; their physical pitches may be `Hv*V` and `Hv*BT`.

If instead retaining a head-shifted base, prove the descriptor's maximum address
and boundary checks are valid for every requested tile; a correct pitch alone
does not justify out-of-bounds descriptors. Test nonzero heads, multiple batches,
tails and masks as applicable. A contiguous single-head test cannot expose this
error. Do not modify the installed compiler to make one operator pass.

`triton.experimental.tle.language.load(..., is_async=True)` generated AIU on the
observed PPU stack. Confirm `vmem.aiu.ld.tsm...` plus matching Shared consumption
and waits in the actual binary. Compare global-to-Shared instructions separately:
ordinary async copy is not AIU, and generic Shared loads are not proof of native
swizzle consumption. PLA-style `tsm.ld.swzl...` requires a compatible layout.

AIU can increase staging space and extend the critical path even while reducing
register use. Test it at an identified transfer edge, preserving other factors.
Reject it when the whole operator regresses; do not enable AIU everywhere merely
because the ISA now contains a specialized instruction.

## 5. Explicit Shared APIs and compiler transformations are separate capabilities

The observed PPU TLE whitelist supported `gpu.alloc` and `gpu.local_ptr`, but not
`gpu.buffered_tensor.load/store`. Supported access was a `gpu.local_ptr(buffer)`
view used by normal `tl.load` and `tl.store`, with correct producer/consumer
synchronization. Check `get_supported_primitives('ppu')` or the installed
`tle_supported.py` for the active version. Do not patch the whitelist or assume
that an API's presence implies backend support.

For that API revision:

- Pass a real element dtype such as `X.dtype.element_ty` to `gpu.alloc`; a wrapped
  dtype constexpr parameter failed its frontend type check.
- Request a PPU-compatible Shared encoding, not the default NVIDIA MMA encoding.
  The observed explicit constructor was
  `swizzled_shared_layout(vectorSize, perPhase, maxPhase, order, numCTAs,
  numCTAsPerCGA, numCTASplit, numCTAOrder)`, used with
  `nv_mma_shared_layout=False`. These are version-specific API details; choose
  layout parameters for the consumer rather than copying them blindly.
- A successful small Shared round-trip proves API lowering and data access, not
  an efficient fused GEMM or legal transformation inside its persistent loop.

In the observed fusion, the compiler promoted a global-load/Shared-store pair to
async copy and then failed in `TritonTleDowngradeInvalidAsyncCopy` with
`cannot downgrade invalid async copy with non-trivial async token users`.
Inspect the triggering load and transformation, not only the final pass name.
The observed `TleOptimizeLocalPointerAsyncStores.cpp` excludes volatile loads;
an explicit synchronous `tl.load(..., volatile=True)` avoided that promotion in
the experiment. This is a narrow compiler workaround with possible performance
cost, not an optimization recipe or a replacement for barriers. Preserve the
reproducer and benchmark any workaround before retaining it.

## 6. Fusion and chunk length must be judged as a full dataflow

An internal chunk length of 32 can reduce local quadratic products relative to
64 while doubling serial chunk iterations. Fusing output with state can remove
global state snapshots and updated-value intermediates, but adds live Q/K/V
fragments, Shared scratch, conversions and synchronization. Removing bytes or a
launch does not establish a net gain. Compare the complete public invocation,
including final-state production and reference conversions in their original
timing scopes. Keep a fallback selected by real algorithmic and resource regimes,
not a whitelist of public benchmark cases.

For a fair comparison with a native reference, inspect the exact launched binary
specialization. Its context partitioning, state correction and auxiliary kernels
may differ from its visible main GEMM. Include these costs and dependencies;
comparing only the main kernel or grid dimensions can misidentify the bottleneck.

Validate every newly selected dispatch path with independent numerical cases;
small-head tests can pass while never exercising a new large-head kernel. Include
final state, multiple seeds and relevant layout/boundary regimes. Use same-run
reference timings and interleaved parent/candidate processes for final reporting.
Distinguish an aggregate win from winning every shape, and distinguish a marginal
aggregate per-shape win from winning that shape in each paired process. Keep raw
samples and static artifacts; do not infer measured DRAM bytes, occupancy, bank
conflicts or stall percentages from their absence.

## 7. Predicated native gather/add can preserve the dot-to-softmax layout

An observed PPU-ZW810E attention optimization on PyTorch 2.10 / Triton 3.6
replaced only relative-bias loading and addition with
`tl.inline_asm_elementwise`. The computation remained
`score = dot(Q, transpose(K)) * scale + relative_bias`, followed by the original
attention mask, online softmax and PV. Consider this pattern when compiler
evidence identifies layout conversions or duplicated elementwise/reduction
work between matrix operations; do not introduce assembly just because it
permits lower-level control.

### Diagnose the actual layout chain

MMA layout describes which thread/register owns each matrix accumulator element;
it is not the input tensor's memory layout. In the observed parent TTGIR:

1. QK already produced FP32 scores in `#mma` layout.
2. Ordinary masked `tl.load` produced bias in `#blocked`, followed by
   `convert_layout` to `#mma`. The addition itself was already in MMA layout.
3. Masked scores were also converted from MMA to blocked layout. The compiler
   retained two row-maximum/normalization paths and two probability expressions:
   blocked for the denominator and MMA for the PV consumer.

The candidate made score, per-element bias address and validity predicate share
MMA layout in a single native load/convert/add operation. The resulting TTGIR
kept the downstream maximum, exponentiation and sum in MMA layout, removing the
duplicated paths. Inline assembly does not universally force MMA layout; verify
the chosen encodings for every relevant specialization and compiler revision.

### Narrow implementation pattern

For BF16 bias, the observed implementation was:

```python
scores = tl.inline_asm_elementwise(
    "{ .reg .pred p; .reg .b32 raw; .reg .f32 bias; "
    "ppu.mov.b32 raw, 0; ppu.setp.ne.u32 p, $3, 0; "
    "@p ppu.ld.global.u16 raw, [$2]; "
    "ppu.shl.b32 raw, raw, 16; ppu.mov.b32 bias, raw; "
    "ppu.add.f32 $0, $1, bias; }",
    "=f,f,l,r", [scores, rel_ptr.to(tl.uint64), bias_valid.to(tl.int32)],
    dtype=tl.float32, is_pure=False, pack=1,
)
```

`$0` is the FP32 output, `$1` the FP32 score, `$2` the 64-bit address and `$3`
the integer predicate. The memory-reading operation is marked `is_pure=False`;
`pack=1` processes corresponding scalar elements within the existing kernel,
without another kernel launch. BF16 conversion shifts the loaded bits into the
high half of an FP32 representation. FP16 requires its own conversion, observed
as `ppu.cvt.f32.f16 bias, raw`; do not apply the BF16 bit shift to FP16 or silently
route other dtypes through the FP16 branch.

Initialize the temporary to zero before the predicated load so invalid bias
contributes zero. Preserve the original address arithmetic, strides, safe index
construction and validity conditions. A bias distance outside its extent means
zero bias, not exclusion of that KV token. Keep bias validity distinct from
causal, window and KV-tail attention masks. Treat pointer bounds, predicate
behavior, alignment and dtype as correctness obligations of the assembly.

### Verify effects rather than assuming them

Archive parent and candidate for the same source specialization, input layout,
tile, warps, stages, split count, grid and compiler version. Check TTIR/TTGIR,
LLVM IR, final ISA and resource metadata together. One observed BF16 example
with BM16, BN128, eight warps, one stage and splits=1 had:

| Static compiler feature | Parent | Candidate |
|---|---:|---:|
| TTGIR `convert_layout` | 5 | 2 |
| TTGIR reduction operations | 3 | 2 |
| TTGIR `math.exp2` | 4 | 2 |
| Shared allocation per CTA, bytes | 45,056 | 40,960 |
| ISA `s.blksyn.defer` | 19 | 12 |
| ISA `tsm.ld.b16` | 8 | 0 |
| ISA `tsm.ld.b32` | 19 | 10 |
| ISA `tsm.st.b32` | 23 | 10 |
| ISA `v.exp2.f32` | 19 | 10 |
| ISA `v.mma.f32.bf16.m16n16k16` | 16 | 16 |

These are an illustrative observed lowering, not target counts or dynamic
instruction/traffic measurements. Matrix instructions were already present in
the parent. Shared staging for other operands, including the probability-to-PV
conversion, remained in the candidate. Do not claim all intermediates stay in
registers, all Shared transfers disappear, occupancy improves, or spill decreases
without corresponding evidence.

Validate supported BF16/FP16, noncontiguous layouts allowed by the API, query/KV
tails, bias-extent boundaries, causal/window modes and split paths against the
unchanged reference. Compare the candidate with its immediate parent while
holding host-launch optimizations fixed, then run the formal matrix. Work saved
inside a KV loop can matter more for long traversals, but short workloads may
show little benefit or regress; support for multiple query tokens does not prove
general performance benefit. Keep every run, regressions and measurement noise.
Task-specific speedups and artifacts belong in the task workspace.

Native assembly restricts portability and can inhibit compiler optimization or
increase register pressure. It specifies local instructions and constraints,
not physical register allocation, global scheduling or cache behavior. Retain a
small, evidence-backed implementation only when correctness and measured whole-
operator performance justify the maintenance cost.

## 8. Apply a shared linear map after combining panels

Look for a preparation kernel that applies the same small linear map to
multiple wide panels, writes them to global memory and feeds a later GEMM.
For A [M,M], X [M,N], Y [M,K] and S [K,N], compare

```text
before    (A @ X) - (A @ Y) @ S
after     A @ (X - Y @ S)
```

With one use and dense products, the rewrite saves about 2 M² K FLOPs.
It moves one M-by-M product onto the consumer's dependency chain. If S
changes repeatedly while A, X and Y stay fixed, the original transformed
panels may be reusable. Count actual executions across iterations and CTAs,
including replication of A across N tiles. Check for intervening clipping,
normalization, rounding or other consumers that require the original panels.

Try keeping the difference in an MMA accumulator and orienting the next
dot as in section 1. If panels must cross a kernel boundary, let the producer
write contiguous tiles in consumer traversal order. Compare producer stores,
consumer loads and total time against the original layout. Packing unlike
panels together can increase address work or fragment lifetime. Check TTGIR
conversions and spills. Count eliminated logical bytes separately from measured
device traffic. Validate cancellation-heavy inputs against a wider reference.

## 9. Factor exponential differences with a range guard

For a weighted contraction with a factor `2^(p[i,k] - p[j,k])`, choose a
center c[k] shared by every row participating in that dot. In real arithmetic,

```text
L[i,k] = X[i,k] * 2^(p[i,k] - c[k])
R[j,k] = Y[j,k] * 2^(c[k] - p[j,k])
score  = L @ transpose(R)
```

This moves exponentials outside the pairwise reduction and exposes dense
Tensor Cell products. Reuse R across compatible left panels. For natural
exponentials convert exponents to base two once. A midpoint of the valid
minimum and maximum bounds both centered exponents. Endpoint estimates need
monotonicity or a separate check of the actual range.

Guard both scaled operands **before** casting, including input magnitudes,
underflow, accumulation range and the allowed error. Exclude padding from
range estimates. For unsafe tiles evaluate valid differences directly in
wider precision, masking invalid exponents before exponentiation. This fallback
also needs a range check if valid differences can grow large. Test extreme
ranges, mask boundaries and mixed tiles. Inspect the actual MMA dtype and
measure guard cost and fallback frequency on representative inputs.

### Preserve prefix differences across kernel boundaries

When consumers subtract nearby prefix sums before exponentiation, inspect
the storage type between the scan and the subtraction. A large negative step
can move both prefixes into a range where their low-precision spacing exceeds
the next increment. Casting the rounded values back to FP32 loses that
increment permanently. An FP32 scan alone was insufficient in a PPU test.

Compare two runs that change only the prefix buffer precision. Retain FP32
through the last difference and cast any public prefix result at the API
boundary. Check the producer store and both consumer loads in TTIR. Test
isolated large steps followed by small increments, ordinary inputs and zero
increments against an independent FP32 recurrence. Measure sequence output
and terminal error separately, then include the extra traffic and any public
cast in the end-to-end timing.

### Verify state handoff and partial tiles together

For a causal recurrence, compare a single call with a split at an interior
non-tile boundary. Feed the returned accumulator directly into the second
call. Check both concatenated outputs and the terminal state against an
independent recurrence. Also compare an implicit zero state with an explicit
zero and toggle the optional state output. These switches can select paths
with different intermediate rounding even on identical data.

Mask invalid lanes before reductions and select the last valid prefix for
state decay. Use a compile-time option for terminal writes when possible.
In TTIR check that disabling the output removes the pointer and stores,
then compare full-tile matrix operations and shared memory with the parent.
Static counts alone cannot establish a latency improvement.

## 10. Preserve low bits only where rounding propagates

For triangular recurrences with correlated inputs, test repeated and nearly
parallel rows against an independent sequential reference. A finite power
series can produce large intermediate terms that cancel in exact arithmetic
and overflow in the kernel. Compare a hierarchical block solve before
increasing the precision of every product. Check both outputs and carried
state across a split sequence.

If precision depends on data, keep the arithmetic decision local to the
affected tile. A flag aggregated over the entire sequence can select a
kernel, but switching arithmetic for earlier tiles based on a later tile can
change an already computed prefix. Append a difficult suffix to the same
prefix and measure the difference. Compare a shared branch with separate
specializations using TTGIR layout conversions, ISA matrix instructions,
scratch space and combined launch time. Include inactive launches and
temporary allocations. Calibrate any heuristic on independent inputs and
document that it provides no worst-case error bound.

When a computed FP32 panel must feed a BF16 MMA and the result is reused
over many steps, compare a single cast with two BF16 terms. Keep the same
BF16 right operand B and FP32 accumulator in both runs.

```text
hi  = bf16(X)
lo  = bf16(X - fp32(hi))
acc = dot(hi, B, acc)
acc = dot(lo, B, acc)
```

This approximates X more closely when the remainder is representable. It
cannot recover precision already lost upstream or in B. Check finite range
before splitting. A single-use output and a persistent accumulator may need
different precision. Validate both independently, including long horizons,
near cancellation and repeated inputs. Preserve any required consistency
between outputs and stored state.

Disable only the second term for the control. Verify BF16 MMA with FP32
accumulation in ISA, then compare live fragments, spills, waits, kernel time
and interleaved operator time. Removing an MMA can change scheduling and may
even slow the kernel. A static instruction count cannot explain that outcome
alone. Keep the simplest variant meeting the accuracy and performance goals.

## 11. Compare transfer paths with the same consumer

On an observed PPU lowering, explicit AIU loads reached ISA yet the loop ran
slower than ordinary loads. A staged async variant improved it. Separate the
choice of transfer engine from the choice of buffering and schedule.

1. Start with ordinary block loads. Inspect whether the compiler already
   generated async copies. Observed signatures include `vmem.ld.tsm.zfill`
   and `vmem.acp.commit.grp`. Trace the destination and first consumer.
2. Compare an explicit AIU path where supported. Check physical pitch and
   tails as in section 4, then trace `vmem.aiu.ld.tsm` to the same operand.
   Match tile geometry, warp assignment, precision, grid and buffering where
   possible. Record unavoidable changes as confounders.
3. Vary pipeline depth separately. Check distinct Shared slots, issue-to-use
   distance, waits before consumption and synchronization before slot reuse.
   Compare short and steady-state loops. Include setup, drain, spills and
   producer-side layout costs in the decision.

Use [the pipeline guide](coordinated-data-movement-and-compute-pipelining.md)
for combined changes. Report overlap as a hypothesis until a timeline,
counters or a controlled dependency experiment supports it.

## 12. Reuse panels without extending every live range

For repeated products of blocks from the same matrix, try loading both
operands in the same physical layout and transposing the right operand at
the dot. Compare a rolled reduction loop with static expansion over a
small number of panels. Inspect TTGIR loads, loops and layout conversions
and check shared memory in the compiled metadata. A shorter static load
list alone does not establish that fewer bytes reached device memory.

Measure narrow and wide reductions separately. Full expansion can help
with a short reduction but regress when the live panel count grows.
Keeping every panel until a later state update can also cost more than
reloading it. Compare outputs, carried state and precision flags on partial
tiles and packed sequences before accepting a timing improvement.

## 13. Test single-panel reductions together with warp ownership

When a bounded reduction can fit into one panel, compare the streaming
update with a direct reduction. Prove which rows are complete and which
still need masks. Check the tails, empty groups and tie rules separately.
Preserve accumulator precision and verify downstream outputs because a
different reduction order may change rounding.

Use a two-by-two experiment crossing panel width with the number of warps
sharing the output. In a PPU test, widening alone increased the compiled
stack and slowed the kernel. Redistributing the fragment removed the stack
allocation and made the wider panel faster. Inspect the selected TTGIR
warp layout and loop bounds, the final MMA instructions, dynamic shared
memory in the compiled metadata, and vreg_number and STACK SIZE from
hgobjdump --dump-resource-usage=all. Stack size is not a runtime spill count.

For a second independent operand, compare issuing the load before the
first product with issuing it immediately before consumption. Recheck the
combination with a larger output tile. Both changes helped individually
in one test but their combination regressed. Compare instruction order,
waits, resource use and actual time before claiming overlap.

## 14. Generate work descriptors during grouped scatter

For contiguous runs produced by prefix sums, a scatter lane that owns a
run-local tile start can also write its descriptor. Given global position
p, monotonically assigned group ordinal g and tile width B, use slot
g + floor(p / B). Starts in the same group differ by multiples of B.
Across groups the ordinal increases while the quotient never decreases.
This proves uniqueness without a global descriptor counter. Allocate
ceil(capacity / B) + group_count slots, mark holes invalid and have the
consumer check validity before reading other fields. Guard index width.

This requires unique scatter positions and a stream dependency before
consumption. Test empty groups, adjacent partial runs, highly skewed sizes
and capacity tails. Interleaving independent groups in the producer can
also reduce contention. Measure both producer and consumer: the new order
can slow gathers or leave many empty programs even if scatter gets faster.
Verify the removed launches in a timeline and include any transpose cost.

## 15. Measure the work moved into a recurrent loop

When a parallel projection consumes a sequence of boundary states, fusing
the projection into the recurrence can remove a history buffer but also
move independent work into a serial loop. Check how many output partitions
repeat each product and whether the original projection ran over a larger
grid. Compare separate projection, in-loop projection, and precomputing
the state-independent products in parallel. Keep the same state precision,
tail masks and final state contract across all three.

Inspect loop-body dots and stores in TTGIR, shared memory metadata and
matrix instructions in the compiled binary. Count the separate projection
when comparing end-to-end cost. On the PPU, both in-loop projection and
precomputation have regressed even when the fused kernel emitted fewer
stores. A larger shared allocation alone cannot establish an occupancy
or stall rate. Recheck intermediate rounding and state handoff before
accepting a faster variant.

## 16. Decouple product and consumer tile sizes

When several small triangular products traverse the same long reduction,
group neighboring row panels for the product only. For a Gram matrix with
row halves X and Y, load each pair once per reduction step and accumulate
XXᵀ, YXᵀ and YYᵀ together. Split the resulting quadrants back into the
consumer's smaller tiles. This can avoid repeated walks over the operands
while preserving a warp-local triangular solve. Account for extra upper
triangle arithmetic and the cost of splitting the larger accumulators.

Compare against the original small products for short reductions, where
the compiler may already eliminate repeated loads and the larger products
can regress. Inspect the number of reduction loops, loads inside each
loop, layout conversions, shared allocation and matrix instructions.
Compare the isolated stage and the complete operator. Check partial rows,
partial feature panels, diagonal masking, packed offsets and any precision
predicate computed from the result. A change in accumulation order can
change that predicate even when average output error is small.

## 17. Price the composition step of parallel prefix scans

For an affine recurrence, write each segment as a linear map plus an
offset. Compose segments in temporal order. Test the cost of building,
writing and combining the maps before tuning the scan tree. A thin update
can become a dense square matrix after composition. In that case reducing
dependency depth may increase both arithmetic and live storage. Try a
two-segment coupling in the smaller update space as a separate control.

On PPU, compare each variant against an interleaved serial control. Include
the coupling kernel, propagation of incoming states, history writes and
final consumer. Inspect TTIR dots, TTGIR conversions, shared bytes and
matrix instructions for every launch. Static counts alone cannot establish
a bandwidth bottleneck. Both dense composition and local pairing have
regressed in controlled tests. Compare intermediate outputs and terminal
state, including near-identity transitions and partial segments, before
adopting a reassociated reduction. Never drop prior contributions based
on typical decay.

## 18. Separate block coordinates from global element offsets

When a multi-dimensional workspace crosses the signed 32-bit element
limit, promote the multiplication that forms the linear address before it
overflows. Keep block coordinates within the integer type accepted by the
backend. On the PPU Triton backend, widening the row coordinate supplied
to make_block_ptr can fail compilation even when that coordinate fits
comfortably in 32 bits. For a row coordinate that itself exceeds the
limit, rebase the pointer or use explicit masked accesses.

Exercise the large-address specialization on hardware. Compare a single
large invocation with smaller disjoint pieces that preserve all boundary
conditions and carry any incoming state. Check the last part and terminal
state explicitly. Verify in IR that the widened multiply precedes pointer
addition. A smaller case with the same tile sizes can miss both overflow
and compilation failures.

For optional intermediates that involve cancellation, validate against
an independent higher-precision calculation. Deriving the reference from
another rounded output of the same kernel can hide the same error in
both quantities. Reuse a higher-precision internal operand before casting
the public result, and leave the work out of specializations that do not
request the intermediate.

## 19. Validate a dispatch boundary with matched inputs

For short recurrences on PPU, compare a direct loop against a staged
matrix implementation on both sides of the proposed cutoff. Vary the
number of independent workgroups separately from the loop length.
Inspect the launch trace and generated matrix instructions to verify
which work each path performs. Repeat the comparison through the public
entry point with identical layout conversions and requested outputs.

Before selecting by size, hold dimensions and dtype fixed and replace
independent inputs with correlated or repeated updates under weak decay.
Check the final state separately against a wider reference. A staged
path can win on random inputs yet fail this paired test. Widening
intermediate buffers alone can increase runtime while leaving the
failure intact. Inspect the operand types at each dot and state write
and repeat the paired test before enabling that path.

## 20. Delay the final reduction of a rescaled running sum

When a streaming loop updates a row sum as `s = a * s + sum(x)` and
only consumes the result after the loop, partition the columns into
disjoint groups. Keep one FP32 partial per group, multiply every partial
by the same row factor on each step, and combine the partials once at
the end. The identity requires that no in-loop consumer needs the full
sum and that the factor is independent of the group. Preserve the row
maximum and empty-row policy separately.

On ZW810E, compare the scalar and grouped variants at identical tile,
warp and pipeline settings. Check TTGIR for the final reduction outside
the loop, and inspect the ISA and resource metadata for changes to
shuffles, register allocation and spills. A wider group count regressed
in a measured case. Static instruction counts alone cannot establish
the speedup. Measure both kernel and API latency, and check long streams
and late changes of scale against a wider reference because regrouping
changes floating-point summation order.
