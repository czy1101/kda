# 天数 V150：算子优化与模型推理所需的硬件特性

适用设备：**BI-V150 OAM，ivcore11**。本文对应实卡为 32 GiB 显存版本，软件环境为 CoreX/Driver 4.4.0、PyTorch 2.7.1、Triton 3.6.0。2026-10-15 已在物理 2 号卡运行独立探针，核对设备属性、计算与搬运指令、特殊函数、原子操作、数据带宽及代码触发条件。本文按“有什么、做什么、如何触发、如何确认、已知边界”组织；指令能力与端到端性能分开记录。

## 1. 硬件特性总表

| 有什么 | 是什么 | 优化和推理中有什么用 |
| --- | --- | --- |
| **16 个 SM** | 承载线程块、寄存器与共享内存的执行资源 | 将矩阵、token、head、专家任务切成足够多的 block，分布到各 SM |
| **Warp64** | 64 个线程组成一个 warp，支持组内数据交换与投票 | 设计归约、softmax、归一化、路由统计与线程布局 |
| **TCU 矩阵单元** | 执行 FP16、BF16、FP32、INT8 矩阵乘加 | GEMM、Attention 的 QK/PV、MLP、MoE 专家计算 |
| **SME 矩阵搬运路径** | 按二维 tile 加载和组织矩阵操作数，具有专门搬运及等待指令 | 为 TCU 准备数据，减少普通逐线程 load/store 和中间寄存器占用 |
| **普通算术与逻辑指令** | 浮点运算、整数运算、比较、位操作、地址计算 | 激活、量化、反量化、索引、mask、位置编码与融合计算 |
| **特殊函数指令** | 指数、平方根、倒数平方根、倒数 | softmax、RMSNorm、LayerNorm、缩放与概率归一化 |
| **128 KiB shared memory / SM** | 同一 SM 内按 block 分配的片上共享存储 | 缓存复用 tile、数据重排、跨 warp 归约、矩阵 staging |
| **VRF + SRF 两类寄存器** | 每线程向量寄存器与每 warp 标量寄存器 | 保存累加器和中间值，减少访存；控制 tile 与并发驻留 |
| **16 MiB L2 + 32 GiB HBM** | 全局数据的缓存与显存 | 存放模型权重、KV cache、中间激活；通过复用减少显存访问 |
| **全局原子操作** | 多个线程安全更新同一地址 | scatter-add、路由计数、分块结果合并与并行状态更新 |
| **线程同步与访存完成等待** | 协调线程执行、等待数据搬运完成 | 正确实现 shared 数据交换与分阶段计算 |
| **主机与设备数据传输** | 支持 pinned host memory 与非阻塞拷贝调用 | 输入预取、权重或 KV offload、结果回传 |

### 1.1 调用与触发速查

把触发方式分成三类读：**显式内建/API**（如 `tl.fma`、`__dp4a`）、**普通表达式匹配**（如 FP16 打包加法）、**布局和消费者驱动**（如 SME）。编译参数、tensor 元数据和中间转换也会影响最终选择。下面列的是目标环境已执行或已有实测的入口，不是完整 ISA，也不是峰值性能表。

| 特性或数据路径 | 代码入口 | 触发时要满足什么 | 看什么确认 |
| --- | --- | --- | --- |
| TCU 矩阵乘加 | `tl.dot(a,b,acc)` | 合法 dtype、矩阵 tile 和 operand 布局；所测半/单精度 K 粒度 16，INT8 为 32 | `ml_matrix_mad_*`，并完整对拍 |
| FP16 打包加/乘/min/max | `a+b`、`a*b`、`tl.minimum/maximum` | 值保持 FP16，生成布局允许配对元素 | `ml_pk_add/mul/min/max_f16` |
| FP16/BF16 打包 FMA | `tl.fma(a,b,c)` | operand 保持对应精度；普通表达式不保证融合 | `ml_fma_v2f16` / `ml_fma_v2bf16` |
| 4 路 INT8 点积累加 | C++ `__dp4a(int,int,int)` | 两个 int 分别打包四个有符号 INT8，accumulator 为 INT32 | `llvm.bi.idot4` 加实卡正确性；不是 `tl.dot` 入口 |
| 指数/平方根/倒数平方根 | `tl.exp2/sqrt/rsqrt` | 所测为 FP32；高层组合函数可能展开 | `ml_exp_f32` / `ml_sqrt_f32` / `ml_rsq_f32` |
| 字节重排、位计数等 | `libdevice.byte_perm/popc/brev/mulhi` | 使用匹配的整数类型和 selector | 实际重排、位操作或宽乘指令 |
| FP32→FP16/BF16 | `.to(tl.float16/bfloat16)` | 显式转换；同时计入 packing、舍入和临时值成本 | `ml_cvt_f16_f32` / `ml_cvt_bf16_f32` |
| 普通 Global↔寄存器 | `tl.load/store` | 连续性、真实对齐、mask 和线程布局共同决定打包宽度 | `ml_lsa_*`；不能只看源 tensor 连续 |
| SME Global→Shared 矩阵搬运 | dot operand 的 load；必要时 `stride=` | 自动选择还看 host tensor 元数据；显式 stride 仍需匹配消费者与布局 | `sl_sme_load_*` 和 `g2scnt` 等待 |
| 显式 Shared↔寄存器 | `tle.gpu.alloc/local_ptr/copy` | `smem`、`nv_mma_shared_layout=False`，使用已验证的 shape | `ml_slb_*`；普通 copy 不等于 SME/硬件异步 |
| Warp64 寄存器交换与投票 | C++ `__shfl*` / `__ballot` | 正确的宽度、参与 lane 和 64-bit mask | shuffle 的 `SPERMUTE.B32`、实际 ballot 结果 |
| load 缓存策略 | `cache_modifier=".ca/.cg/.cv"` | 按实际复用模式选择，不能仅按名字推断缓存层级 | load 编码及受控缓存/时间指标 |
| 原子更新和内存顺序 | `tl.atomic_*`，`sem=` / `scope=` | 数据类型和地址合法；语义满足算法的数据依赖 | atomic 指令、附加等待及 `wbinv` |
| 分阶段 staging | K-loop 与 `num_stages` | shared、寄存器、数据生命周期和同步均可承受 | 缓冲布局、load/dot/wait 序列及正式计时 |
| 主机↔设备传输 | pinned buffer、非阻塞 copy、stream | 明确数据生命周期与依赖；异步接口不证明计算重叠 | copy 正确性、Event/timeline |

验证链固定为：**写法与条件 → TTGIR/LLVM IR → 实际汇编 → 正确性 → 性能**。仅存在 API、intrinsic 名称或 `async` 属性，只能确认相应软件层的信息。（2026-10-15）

## 2. TCU：矩阵计算

**是什么：**专门执行矩阵乘加的计算单元。Triton 使用 `tl.dot` 调用，矩阵操作数分配给线程参与计算，累加结果保存在寄存器中。

本次实测以下路径均通过正确性校验，并生成对应矩阵机器指令：

| 输入精度 | 累加精度 | 实测矩阵指令 | 主要用途 |
| --- | --- | --- | --- |
| FP16 | FP32 | `ml_matrix_mad_f32_f16_m16n16k16` | 半精度 GEMM、Attention、MLP |
| BF16 | FP32 | `ml_matrix_mad_f32_bf16_m16n16k16` | BF16 模型计算、较大动态范围的中间结果 |
| FP32 | FP32 | `ml_matrix_mad_f32_f32_m16n16k16` | 需要 FP32 输入精度的矩阵计算 |
| INT8 | INT32 | `ml_matrix_mad_i32_i8_m16n16k32` | 量化矩阵计算，后续融合 scale、bias、激活 |

这里的 `m16n16k16`、`m16n16k32` 表示所测指令的矩阵形状。FP16/BF16/FP32 的 K 分块至少按 16 元素组织，INT8 至少按 32 元素组织；程序 tile 可以由多个指令片段组成。

**怎么用：**

- 矩阵计算尽量组织成规则的二维 tile，使用 TCU 完成主要乘加。
- FP16/BF16 输入配 FP32 累加，可兼顾数据量与累加精度。
- INT8 路径显式使用 INT32 累加和 `out_dtype=tl.int32`，量化 scale 与输出转换尽量在相邻计算中融合。
- tile 增大会增加 operand 和 accumulator 寄存器占用，需要同时检查寄存器、shared memory 和并发 block 数。

本次 `512×512×512` GEMM、tile `32×32×32`、4 warps、1 stage 的上述四种精度全部通过。INT8 完整输出与 INT32 参考逐元素一致。矩阵 tile 的其他配置需要独立验证正确性。

### FP8 在当前卡上的实际执行方式

FP8 E4M3 可以用于压缩存储，载入后转换成 FP16/BF16 计算。

本次直接给 `tl.dot` 输入 FP8 的 `32×32×32` 小核通过校验，但最终生成的是 **FP16 矩阵指令**。显式 FP8→BF16 的 `512³` GEMM 生成 **BF16 矩阵指令**，也通过校验。

**用途：**压缩权重或 KV cache 的存储容量及读取数据量。选择 FP8 时，需要把反量化、布局转换、寄存器和 scale 的成本一起计入；不能按 FP8 数据类型估算矩阵算力。

## 3. SME：二维矩阵搬运与操作数准备

SME 是面向二维矩阵 tile 的搬运与布局准备路径，TCU 执行矩阵乘加。要触发当前 Triton 的 SME，需同时考虑前端候选选择、load 的布局和后续 dot operand；**二维 load 或单独传 `stride=` 都不保证触发**。

**自动选择规则（已检查安装版源码，并用下表核验）**：

- CoreX 环境 `torch.corex == True`，且未设置 `TRITON_DISABLE_SME=1`。
- 支持候选 dtype 为 FP16、BF16、FP32、INT8；host tensor 原始 rank 至少为 2，去掉 size=1 维度后仍至少二维。
- 前端行主序候选：tensor contiguous，最后一维可被 `64/element_size` 整除。列主序候选：tensor 非 contiguous，倒数第二维满足该粒度。FP16/BF16 为 32 元素，FP32 为 16，INT8 为 64。
- 后端还要求可识别的矩阵 operand、允许 SME 的布局和有效行跨度。安装版 `SmeLoad.cpp` 检查 dot operand 的 `useSme`，优先取显式 input stride，否则尝试从地址表达式恢复。

这是候选与 lowering 规则，不是任意 stride、非 contiguous 或所有 mask 都成立的硬件承诺；64B 也不据此解释为 cache line 或所有访存的最小事务。

安装版编译器对 ivcore11 使用 SME version 1，并运行 `add_matmul_smeload` pass；源码中的 FP16/BF16 布局名为 `rowxfb16/colxfb16`，FP32 为 `rowxfb32/colxfb32`，INT8 为 `rowxfb8`。这些是实现线索，具体布局是否执行仍以生成产物为准。已测普通 TLE `gpu.copy` 不走 SME。该路径主要用于 GEMM、Attention 的矩阵 operand staging。

**已验证的触发矩阵**：每项在独立进程中运行；FP16 输入 A/B 均为 `32×32`，地址仍按相同二维 tile 构造，4 warps、1 stage，FP32 输出。dot 与 FP32 参考按 `atol=rtol=0.025` 校验，正常 dot 最大误差 7.6294e-6；逐元素加法按半精度加法后转 FP32 对拍。

| 变化 | 生成 SME | 正确性与含义 |
| --- | --- | --- |
| host 输入保持二维，自动选择 | 是 | 通过；已生成 `sl_sme_load_16x1b64_rowxfb16` |
| 同一数据 flatten 为一维传入，自动选择 | 否 | 通过；变为普通 global load，矩阵仍用 TCU |
| 一维输入，在 dot operand load 显式传正确 `stride=32` | 是 | 通过；恢复 SME |
| 二维输入，在 dot operand load 显式传 `stride=32` | 是 | 通过 |
| 二维 load 只用于逐元素 `a+b` | 否 | 通过；没有 dot 消费者 |
| 上一行的 load 再加 `stride=32` | 否 | 通过；stride 不是通用二维搬运加速开关 |
| dot 的 K 维只保留前 29 项，其他项 masked load 为 0 | 是 | 自动/显式 stride 两种均通过，最大误差 3.8147e-6；另有普通 load/修补指令，不推广为任意 mask 无成本 |
| 二维输入，在启动参数传 `use_sme=0` | 是 | 本路径 metadata 仍为自动重算的 `use_sme=7`，不能据启动实参判断是否关闭 |
| 一维输入，在启动参数传 `use_sme=3` | 否 | 本路径 metadata 被重算为 `use_sme=4`，不能据启动实参判断是否打开 |
| 新进程设置 `TRITON_DISABLE_SME=1`，二维自动路径 | 否 | 通过，metadata 的 `use_sme=0`；可用于受控对照 |

`use_sme` 是按函数实参索引的候选位图，不是是否发出 SME 的最终证据；上述 7/4 还包含输出 tensor 对应的候选位。行跨度 `stride` 以元素为单位，必须与实际地址表达式一致，不能为错误对齐或越界访问兜底。

**已验证写法**：下面是单 CTA `32³` FP16 矩阵乘的完整 kernel。示例不带边界 mask，调用方必须保证 A/B/C 所有地址合法；`lda/ldb` 是实际行跨度，输出 C 为行连续 `32×32` FP32。

```python
import triton
import triton.language as tl

@triton.jit
def dot_tile(A, B, C, lda: tl.constexpr, ldb: tl.constexpr):
    m = tl.arange(0, 32)
    n = tl.arange(0, 32)
    k = tl.arange(0, 32)
    a = tl.load(A + m[:, None] * lda + k[None, :], stride=lda)
    b = tl.load(B + k[:, None] * ldb + n[None, :], stride=ldb)
    acc = tl.dot(a, b, input_precision="ieee")
    tl.store(C + m[:, None] * 32 + n[None, :], acc)

# 连续 32×32 FP16 A/B、32×32 FP32 C：
# dot_tile[(1,)](a, b, c, 32, 32, num_warps=4, num_stages=1)
```

检查汇编是否同时有 `sl_sme_load_16x1b64_rowxfb16`、`ml_matrix_mad_f32_f16_m16n16k16` 和 `sl_wait ... g2scnt(0)`；IR 中相应有 SME load 与 `llvm.bi.sl.waitcnt`。线程到达 barrier 不等于 SME 已完成，buffer 消费与复用必须满足搬运等待条件。

**资源例子（已验证）**：另一组 FP16/BF16 `512³` GEMM、tile `32³`、4 warps、1 stage 中，显式指定两个输入行跨度后，普通 global load/shared store 减少，VRF 从 20 降到 16/thread，shared 均为 4096 B/block。只确认该 kernel 的资源变化，不宣称普适性能收益。

**明确数值失败**：同一 `32³` FP16 load/dot 探针中，把 A/B load 结果都 `.to(tl.float32)` 后再 dot，最大绝对误差约 **31.99448**；SME 消失，所测汇编仍出现 FP16 matrix mad。根因未定位，不能当作正确路径，也不能据此推断所有 FP32 dot 或所有类型转换错误。调整 operand 类型、转换位置和布局后必须重新对拍。（2026-10-15）

## 4. 普通算术、特殊函数与地址计算

**是什么：**除矩阵乘加之外，V150 能执行普通浮点/整数运算、比较、位操作及专用数学函数。

本次对 1,048,576 个 FP32 元素分别执行下列操作，全部通过校验：

| 运算 | 实测核心指令 | 用途 |
| --- | --- | --- |
| `exp2(x)` | `ml_exp_f32` | softmax、指数衰减 |
| `sqrt(x)` | `ml_sqrt_f32` | 标准差、距离、归一化 |
| `rsqrt(x)` | `ml_rsq_f32` | RMSNorm、LayerNorm 的归一化因子 |
| 正确舍入的 `1/x` | `ml_rcp_f32` 加 FMA 修正 | 概率归一化、缩放 |

**怎么用：**

- softmax 可用 `exp(x)=exp2(x×log2(e))` 组织计算，缩放可与前面的乘法合并；需要重新验证数值误差。
- RMSNorm、LayerNorm 可使用 `rsqrt` 直接形成归一化因子。
- 正确舍入的倒数在本次汇编中包含额外 FMA 修正，因此应根据精度要求选择运算形式。
- 在矩阵计算外融合 scale、bias、激活或量化，可减少中间结果写回和再次读取。
- 整数索引、位操作、mask、数据转换都消耗执行资源。复杂 KV 寻址或量化路径即使减少显存流量，也可能增加这些指令的成本。

**特殊函数的计数口径已实测确认：**相同规模的恒等拷贝 SFU 计数为 0；加入上述任一数学函数后，SFU 为 16,384。`exp2` 与恒等拷贝的 BFU 计数相同，因此这里的 `exp2` 应按 SFU 路径分析，不能用 BFU 指令数量代替指数运算数量。

### 4.1 普通半精度打包运算

**已验证**：保持 FP16 数据参与普通逐元素表达式时，当前编译器可以把两个元素放入一个 32-bit 寄存器，生成打包运算。BF16 必须按具体操作分别核对：

| 运算 | Triton 写法 | FP16 实测核心指令 | BF16 所测执行路径 |
| --- | --- | --- | --- |
| 加法 | `a+b` | `ml_pk_add_f16` | FP32 add + BF16 转换/重排 |
| 乘法 | `a*b` | `ml_pk_mul_f16` | `ml_pk_mul_bf16` |
| 最小值 | `tl.minimum(a,b)` | `ml_pk_min_f16` | FP32 min + BF16 转换/重排 |
| 最大值 | `tl.maximum(a,b)` | `ml_pk_max_f16` | FP32 max + BF16 转换/重排 |

触发依赖值类型、每线程元素分配和编译器模式；无需仅为了写出 FP16 加法而手工构造 half2，但任意布局不保证自动打包。若先转为 FP32，源代码已经改变计算精度，不能期待相同指令。

测试为每种 dtype 各 65536 个元素、BLOCK=1024、4 warps；输入为有限数，输出与对应目标精度参考逐元素一致。FP16 四种操作和 BF16 乘法为 8 VRF/thread；BF16 加法 10、min/max 11。没有覆盖 NaN、Inf 或次正规数的完整语义，也没有测定峰值吞吐。适用于激活、裁剪、缩放等逐元素融合；选择精度时把转换成本与模型误差一起考虑。（2026-10-15）

### 4.2 打包 FMA 与融合触发

**已验证有对应硬件指令**：V150 的逐元素算术路径提供 `ml_fma_v2f16` 和 `ml_fma_v2bf16`。每个操作数将两个 16-bit 元素装入一个 32-bit 寄存器，一条指令分别执行 `d0=a0*b0+c0`、`d1=a1*b1+c1`；不是将两个乘积相加，也不是 `tl.dot` 的矩阵乘加。按运算数记作两次 FMA、4 FLOPs/线程指令，但这不是每周期吞吐或整卡峰值。（2026-10-15）

环境同本章硬件探针；对 65536 个元素执行 `d=a*b+c`，tile=1024、4 warps，FP16/BF16/FP32 分别测试显式 `tl.fma`、普通表达式及浮点融合选项。以下为实际汇编：

| 输入与写法 | 生成的核心算术指令 | 结论 |
| --- | --- | --- |
| FP16 `tl.fma(a,b,c)` | `ml_fma_v2f16` | 已生成打包半精度 FMA |
| FP16 `a*b+c`，`enable_fp_fusion=True` | `ml_fma_v2f16` | 所测普通表达式可融合 |
| FP16 `a*b+c`，`enable_fp_fusion=False` | `ml_pk_mul_f16` + `ml_pk_add_f16` | 所测路径变成独立打包乘法与加法 |
| BF16 `tl.fma(a,b,c)` | `ml_fma_v2bf16` | 已生成打包 BF16 FMA |
| BF16 `a*b+c`，融合选项开/关 | `ml_pk_mul_bf16` + FP32 add/转换 | 所测路径未融合，不能只靠普通表达式或融合开关保证使用 BF16 FMA |
| FP32 `tl.fma(a,b,c)` | `ml_fma_f32` | 普通 FP32 FMA 指令路径 |

显式 FP16/BF16 FMA 的向量寄存器均为 10/thread；这里确认指令能力与生成路径，没有测定其峰值算力或相对其他实现的端到端加速比。

**调用方式**：Triton 使用 `tl.fma(a,b,c)`，三个 operand 保持所需 FP16/BF16 类型，再检查实际汇编是否打包。CoreX 4.4.0 的 `iluvatar_fp16.hpp` 还提供 `__hfma(__half,...)` 和 `__hfma2(__half2,...)`：前者源码用 `__fp16` 表达式，后者用 `v2f16` 表达式。这里只核对了 C++ 头文件实现，C++ 调用的最终指令仍取决于实际编译参数；本节硬件指令证据来自已执行的 Triton 核。

**用途**：将 scale/bias、反量化、逐元素仿射变换或多项式激活组织为乘加，减少独立乘、加及部分临时结果。只有误差允许时才在半精度中间结果上使用；需要 FP32 累加的归约或矩阵任务仍按其精度要求选择路径，不能据“两个元素打包”直接认定算子会快两倍。

**数值边界（已验证）**：参考是在 CPU 上先用 FP64 计算量化后输入的乘加，再转换回目标 dtype。BF16 显式 FMA 的 65536 个结果全部与该参考相等；FP16 显式 FMA 有 1 个元素不逐位相等，最大绝对差为 `0.0009765625`，通过 `atol=rtol=0.001` 对拍。普通分离乘加存在中间舍入，不能要求它与融合结果逐位一致。

FP16 差异样例：`a=-0.389404296875`、`b=0.184326171875`、`c=-1.8525390625`；实卡输出 `-1.9248046875`，FP64 后转 FP16 的参考为 `-1.923828125`。该样例也不同于本次 FP32 中间结果后转 FP16 的参考；尚未定位舍入差异的根因，不能宣称所测 FP16 FMA 对所有输入均等同于严格参考的一次舍入。若算子要求逐位一致，应将此样例加入正确性校验。（2026-10-15）

### 4.3 打包整数点积与位操作

**已验证 4 路 INT8 点积累加入口**：CoreX C++ 的有符号 `__dp4a` 将两个 32-bit 输入各看成四个 INT8，执行 `acc + Σ(a[j]*b[j])`，结果为 INT32。输入在寄存器内打包，不要求调用者组织成完整二维矩阵。

```cpp
int result = __dp4a(packed_a, packed_b, accumulator);
// 三个参数均为 int；packed_a / packed_b 的四个字节是有符号 INT8。
```

使用 CoreX `clang++ -x ivcore --cuda-path=/usr/local/corex --cuda-gpu-arch=ivcore11 -O3` 编译后，4096 个线程结果与 CPU 四个 signed-byte 乘积加 acc 的参考完全一致，测试含负字节；编译所得 LLVM IR 调用 `llvm.bi.idot4(i32,i32,i32)`。这是逐线程打包整数点积入口，与 `tl.dot` 的矩阵 TCU 路径分开记录；本次未测其峰值或量化算子端到端收益。

**明确编译失败**：`__dp2a_lo(int,int,int)` 在同一工具链报：

```text
<inline asm>:1:2: error: invalid instruction
        dp2a.lo.s32.s32 v0, v0, v3, v4;
clang++: error: llc command failed with exit code 1
```

SDK 有声明不等于这张卡的当前编译路径可用，不将 `dp2a` 记为已支持。

**位操作与寄存器内数据整理（已验证）**：Triton 的安装版入口如下：

```python
from triton.language.extra.corex import libdevice
v = libdevice.byte_perm(a, b, 0x5410)  # 两个 32-bit 值中选取字节
count = libdevice.popc(a)             # 统计置位 bit
reversed_bits = libdevice.brev(a)     # bit 顺序反转
high_product = libdevice.mulhi(a, b)  # 整数乘积的高位，类型决定有/无符号
```

| 功能 | 实测指令或实现 | CoreX C++ 复核入口 |
| --- | --- | --- |
| 字节重排 | `ml_byte_permute_b32`；反汇编显示 `PRMT` | `__byte_perm` |
| 置位计数 | `ml_bcnt1_b32` / `POPC.ONE` | `__popc` |
| bit 反转 | `ml_brev_b32` / `BREV` | `__brev` |
| 乘积高位 | Triton signed INT32 为 `ml_mul_i64_i32` | 无符号 `__umulhi` 也已正确运行 |
| 漏斗移位 | 所测结果由 shift/OR 指令组合实现，不写成单条原生 funnel 指令 | `__funnelshift_r(a,b,5)` |

Triton 四项各对 65536 个 INT32 元素与整数参考对拍，全部相等；byte selector 为 `0x5410`，mulhi 使用 signed INT32。C++ 复核各 4096 元素，byte perm、popcount、bitreverse、unsigned mulhi 和 funnelshift 均完全正确。它们可用于量化打包/解包、mask 计数、索引与位布局整理；字节重排在同一线程的值内进行，跨 lane 交换需用 shuffle。（2026-10-15）

### 4.4 类型转换与复合数学函数

**已验证触发与实现**：

| 操作 | 写法 | 所测实际路径 |
| --- | --- | --- |
| FP32→FP16 | `x.to(tl.float16)` | `ml_cvt_f16_f32`，另有 packing/重排 |
| FP32→BF16 | `x.to(tl.bfloat16)` | `ml_cvt_bf16_f32`，另有 packing/重排 |
| FP32 对数 | `tl.log2(x)` | 多条 FMA、乘加、比较等，不能按一次专用 log 指令估价 |
| FP32 双曲正切 | `libdevice.tanh(x)` | `ml_exp_f32`、`ml_rcp_f32` 与算术/分支组合 |

每项 65536 个元素、BLOCK=1024、4 warps；输入 `x` 为 `[0.1,1.1)` 范围的有限 FP32，输出与所测 PyTorch 参考完全相等。该范围不是完整特殊值覆盖；这里确认当前实现，不排除其他入口、参数或版本有不同 lowering。

`log2` 所测 VRF 为 16/thread，`tanh` 为 11，两个转换均为 10。数据转换、packing、复杂数学函数可能成为融合 kernel 的指令成本；应以实际生成序列判断，不将高层调用数当机器指令数。FP8 存储解码仍按其已验证的软件转换与 FP16/BF16 计算路径评价。（2026-10-15）

## 5. Warp64：线程组织、交换与归约

**是什么：**一个 warp 含 **64 个线程**。设备查询已确认，完整 Warp64 shuffle 与 ballot 均已有正确性测试；本轮 C++ `__shfl_xor(a,32,64)` 和偶数 lane ballot 又以 4096 个线程复核，结果全部正确，shuffle 反汇编为 `SPERMUTE.B32`。

**有什么用：**

- 一个 warp 内可以用 shuffle 交换寄存器数据，完成 sum、max 等归约，减少 shared memory 往返。
- softmax、RMSNorm、LayerNorm、top-k 等行级算子可以按 64 lanes 分配数据，再进行组内协作。
- `ballot` 可将 64 个线程的条件压缩成 **64-bit mask**，用于筛选、计数和路由。
- shuffle 指定 `width=32` 时，可将一个 warp 分成两个独立子组，处理较短的行或两个小任务。

线程配置换算：

| `num_warps` | block 线程数 |
| --- | ---: |
| 1 | 64 |
| 2 | 128 |
| 4 | 256 |
| 8 | 512 |

归约范围、lane 编号和 ballot 类型都应按实际参与线程设计。对短行增加 warp 数可能扩大同步和数据交换开销，应按每行元素数选择。

## 6. Shared memory：片上复用与布局变换

### 6.1 各级搬运的入口与限制

| 数据从哪里到哪里 | 触发入口与作用 | 证据和边界 |
| --- | --- | --- |
| Global→寄存器 | `tl.load`，或 C++ 普通 pointer/vector 读取 | `ml_lsa_load_*`；实际粒度受对齐、mask、布局影响 |
| 寄存器→Global | `tl.store` | `ml_lsa_store_*`；与上游计算融合可减少中间写回 |
| Global→Shared 矩阵 staging | 符合条件的 dot operand load，必要时显式 `stride=` | `sl_sme_load_*` + `g2scnt` 等待；普通二维 copy 不保证 SME |
| 寄存器↔Shared | `tle.gpu.alloc(...,scope=tle.gpu.smem,nv_mma_shared_layout=False)`，再 `local_ptr` 读写或 `copy` | 普通路径为 `ml_slb_*`，实际插入 barrier；不是自动获得矩阵布局或硬件异步 |
| 同 warp 不同 lane 的寄存器 | `__shfl*`，本次 `__shfl_xor(x,32,64)` | 完整 Warp64 正确，反汇编显示 `SPERMUTE.B32` |
| 主机↔Global | pinned buffer 和非阻塞 copy | 功能和单向带宽已测，计算重叠要另验 |

**宽类型不保证等宽机器指令**：本次 C++ `uint4` 读取并 XOR 四字段，4096 个输出均正确；其 LLVM IR 为一次 `<2 x i32>` load 加两次 i32 load，没有保留成一条 128-bit load。只能说 vector 接口可用，不能据 `uint4` 名字宣称发出一条 128-bit 指令。

**跨 lane 与线程内整理分开选**：量化字节 packing 先看 `byte_perm`，lane 之间交换看 shuffle，跨 warp/矩阵 staging 再看 shared/SME。额外层级意味着可能增加搬运、同步和片上资源占用。（2026-10-15）

### 6.2 Shared 容量、用途与冲突

**是什么：**每 SM **128 KiB** 的共享存储，驻留 block 从中分配各自的数据区。同一 block 的线程共同访问其分配区；单 block 的上限也是 **128 KiB**。普通 block barrier 可用 CoreX C++ `__syncthreads()` 表达；Triton 中由 shared 数据依赖插入对应同步，实际看 `sl_barrier`。

**有什么用：**

- 在 GEMM/Attention 中缓存 tile，让多个线程重复使用，减少 HBM 读取。
- 进行转置、线程间数据重排、矩阵 operand staging。
- 在多个 warp 之间交换数据、合并局部归约结果。
- 为下一轮数据预留 staging 空间；双缓冲需要同时预算两份数据占用。

容量约束可先估算为：

```text
shared 限制的驻留 block 数 ≤ floor(131072 / 每 block shared 字节数)
```

例如，每 block 使用 64 KiB 时，shared 容量最多容纳两个 block；使用 128 KiB 时最多一个。静态与动态 shared 要合并计算。

**访问布局特性：**知识库已测得，64 lanes 访问连续、互异的 32-bit word 时读写均无 bank conflict；`word_index=lane×64` 会产生严重冲突，读写同时改成 `(lane×64) XOR lane` 后冲突归零。

**怎么用：**避免大量线程同时访问冲突地址；可尝试 padding、转置或 XOR swizzle。写入布局与后续读取布局必须配套，尤其要检查矩阵 consumer 的读取方式。上述标量探针的映射规律只用于对应访问方式，BF16 向量和 SME 路径按实际读写指令验证。

## 7. 寄存器与并发驻留

**有什么：**

| 资源 | 数值或组织方式 | 用途 |
| --- | --- | --- |
| 向量寄存器 VRF | 每 SM `262144×32-bit`，约 **1 MiB** | 每线程数据、矩阵累加器、中间值 |
| 标量寄存器 SRF | 与 VRF 独立，按 warp 分配和统计 | warp 统一的基址、循环变量等 |
| 最大驻留线程 | 运行时上报 **8192 线程/SM**，即 128 个 Warp64 | 估算并发上限 |
| block 线程上限 | 知识库已验证 **4096 线程/block** 可启动 | 限制合法配置范围 |

**怎么用：**把频繁使用的累加器与中间值保存在寄存器中；同时缩短临时值生命周期，控制 tile、展开和 staging 引入的寄存器压力。

估算 VRF 约束：

```text
每 block VRF 需求 ≈ 每线程向量寄存器数 × block 线程数
VRF 限制的驻留 block 数 ≤ floor(262144 / 每 block VRF 需求)
```

实际驻留还受分配粒度、SRF、shared、线程数等共同限制。最终看 Runtime 的驻留预测与 ixKN 的资源限制字段。

在所有线程均达到最大驻留数的资源预算下，每线程平均只有 `262144/8192=32` 个向量寄存器。较大的 accumulator tile 往往需要以降低并发换取数据复用。

寄存器不足时可能使用 local memory，增加设备内存流量。知识库中观察到 256 registers/thread 的高压配置和 spill；**256 只是已测配置值**。优化时直接检查当前 kernel 的 `n_regs`、`n_spills` 和 local load/store。

### 7.1 统一值、广播与标量化

**已验证统一值复用，但不保证自动标量化**：`scale=tl.load(S+tl.program_id(0))` 后广播到当前 program，与 `scale=tl.load(S+i)` 的逐元素版本相比，所测 kernel 中 scale 的普通数据 load 从 4 个静态位置减为 1 个，VRF 从 13 降到 11/thread，均 shared=0。

测试为 65536 个 FP32 元素、BLOCK=1024、4 warps，`x=1`、`S=arange(N)*0.001`，分别按 program 或按元素取 scale，两个结果均与各自参考完全相等。广播版本的 scale 实际仍通过 `ml_lsa_load_dword` 读入向量寄存器，**不能从“所有线程相同”直接推断该 load 已走 SRF/Single-Lane 路径**。

编写代码时将同一 program/warp 的公共 scale、page 基址、行跨度放在统一表达式中复用；scalarization 是否发生仍看指令与寄存器统计。这里只验证复用和资源差别，没有测端到端提速。（2026-10-15）

## 8. 显存与缓存：权重、KV cache 和激活的访问

**有什么：**目标卡有 **32 GiB HBM、16 MiB L2**，并有可在 ixKN 中观察命中率的 L1 Vector Cache。

**有什么用：**

- HBM 承载模型权重、KV cache 和中间激活；容量决定能放下多少参数、token 与 batch。
- L2 可复用重复访问的数据；相邻任务复用同一权重或 KV tile 时，可通过调度和分块减少后端读取。
- 对低算术强度的向量算子与小 batch decode，减少读写字节数、避免临时张量通常很有价值。
- KV cache 的连续维、page 大小与 head 布局会影响访问跨度、加载效率及地址计算量。

本次 FP32 copy 探针的有效带宽：

| 有效输入规模 | 读取方式 | 有效带宽 |
| --- | --- | ---: |
| 4 MiB | 连续读取 | 约 881 GB/s |
| 32 MiB | 连续读取 | 约 554 GB/s |
| 32 MiB | 每隔 4 个元素读取一个 | 约 194 GB/s |
| 256 MiB | 连续读取 | 约 578 GB/s |

带宽按“有效读取字节+输出写入字节”除以时间计算，使用同一输入重复执行；小工作集可复用缓存。它们是**实际 kernel 的有效带宽**，用于估算工作负载时间，不是 HBM 理论峰值。跨步实验同时扩大了输入地址范围。

**怎么用：**让相邻线程尽量读取连续数据；尽量复用已经加载的 tile；融合反量化、scale 和后续计算，减少中间张量落地。评估压缩存储时，同时计算解码和布局转换的成本。

## 9. 原子操作：并行更新与结果合并

**是什么：**多个线程竞争同一地址时，以原子方式完成更新。本次实测以下操作全部正确：

| 操作 | 实测执行方式 | 用途 |
| --- | --- | --- |
| INT32 原子加 | `ml_lsa_atomic_add_a64_i32` | 路由计数、直方图、索引分配 |
| FP32 原子加 | `ml_lsa_atomic_add_a64_f32` | scatter-add、分块累加 |
| FP16 原子加 | `ml_lsa_atomic_add_a64_f16` | 半精度结果并行汇总 |
| BF16 原子加 | `ml_lsa_atomic_add_a64_bf16` | BF16 结果并行汇总 |
| INT32 CAS | `ml_lsa_atomic_cmpswap_a64_b32` | 状态竞争、条件更新 |
| FP32 atomic max | 整数 min/max 原子指令组合 | 最大值汇总；本次含正负数校验 |

原子加探针使用 65,536 次更新汇总到 256 个地址，结果全部准确；它确认功能与指令路径，不用于推断不同精度的数值误差上限或高竞争吞吐。

**怎么用：**先在寄存器或 shared 内聚合，再减少向全局内存发出的原子更新数量。浮点结果需要考虑累加顺序；高竞争地址会串行化，不能仅因有原子指令就假定吞吐高。

### 9.1 原子操作的内存顺序

**已验证内存顺序会改变等待与缓存维护指令**。当前入口可写：

```python
# 仅在算法不依赖该原子操作发布/获取其他数据时考虑 relaxed：
tl.atomic_add(counter_ptr + offsets, values, sem="relaxed", scope="gpu")
```

| `sem` | 相同 INT32 atomic add 之外的所测序列 |
| --- | --- |
| `relaxed` | 没有该测试中 acquire/release 所增加的等待与 `wbinv` |
| `release` | 原子操作前增加 `sl_wait vmcnt(0) smcnt(0)` |
| `acquire` | 原子操作后增加等待和 `ml_lsa_wbinv` |
| `acq_rel` | 同时出现前后等待及 `ml_lsa_wbinv` |

四组均 `scope="gpu"`，65536 次 INT32 加 1 汇总到 256 个地址，每 CTA 256 线程；kernel 完成后由主机读取，四组计数均为 256，VRF=4/thread、shared=0。这里只验证该用法下的指令变化与结果，不覆盖完整内存一致性语义，也不将缺少 `wbinv` 直接写成性能收益。

`sem` 决定原子操作对其他内存访问的排序，不改变计数更新本身的原子性。锁、发布数据后置 flag、生产者/消费者等协议不能仅为减少指令改成 relaxed；按算法需要选语义，并先验证协议正确性。（2026-10-15）

## 10. 同步与主机数据传输

### 线程同步与访存完成等待

**有什么：**普通线程块同步使用 `sl_barrier`；访存路径可见 `sl_wait`，SME 的 IR 有专门 wait-count。

**有什么用：**block 内 shared 数据交换需要正确安排线程同步；消费者读取搬运结果之前，需要满足该搬运路径的完成条件。多个 warp 协作及 shared buffer 循环复用时，尤其要明确生产、消费和复用的先后顺序。

### 主机与设备传输

**有什么：**pinned host memory 与 `non_blocking=True` 拷贝调用在本次实卡测试中工作，往返数据校验通过。Runtime 上报 `async_engine_count=1`。

本次 64 MiB pinned buffer、单向传输、9 次 CUDA Event 测量的中位数：

| 方向 | 时间 | 有效带宽 |
| --- | ---: | ---: |
| 主机→设备 | 约 4.51 ms | 约 14.9 GB/s |
| 设备→主机 | 约 2.35 ms | 约 28.5 GB/s |

**有什么用：**输入预取、权重/KV offload 和回传结果。主机传输的有效带宽明显低于卡内大块 copy，应尽量批量搬运、复用设备数据；实际收益还受主机 NUMA、pinned buffer 和传输方向影响。上述测试确认非阻塞调用及传输功能，不包含拷贝与计算重叠收益测量。

## 11. 迁移后继续优化要补看的特性

除前面的计算单元和容量外，下面这些特性会改变同一段算法的实际执行代价。本节的加载、矩阵与流水线结论已于 2026-10-15 补测。

| 特性 | 对优化的直接影响 | 优先检查的位置 |
| --- | --- | --- |
| **地址对齐影响打包加载** | 切片偏移可增加加载指令和寄存器 | KV page、量化数据、head 切片与变长 metadata |
| **可编码的缓存访问策略** | load 的 `.ca/.cg/.cv` 能改变实际指令 | 一次性权重流、重复 KV 读取、缓存工作集 |
| **精度选项对应的实际计算路径** | 相似选项可能生成同一种指令，也可能增加多次计算与寄存器 | FP32 dot、精度补偿、量化后的累加 |
| **矩阵存储布局影响 operand 准备** | 数学形状相同，转置布局仍可改变寄存器与搬运 | QK/PV、线性层权重、MoE 权重布局 |
| **流水线深度占用片上资源** | 多 stage 增加缓冲区，改变并发驻留 | K-loop、KV staging、shared 双缓冲 |
| **Warp64 的执行掩码** | 同 warp 的有效线程与分支路径决定资源利用 | 短行、尾部 mask、不等长序列与稀疏任务 |
| **SM 级任务数量与尾波** | tile 过大或任务过少会限制设备并行度 | 小 batch decode、窄矩阵、单 head、少量专家 |
| **运行时并发与 Graph 路径** | 多 stream 的接口可用性和实际重叠必须分别验证 | 多请求并发、预取、跨 stream Graph |

### 11.1 对齐与打包读取

**是什么：**地址对齐会影响每条加载指令读取的数据宽度。连续 tensor 切出一个 view 后，即使 shape 不变，首地址也可能失去原来的对齐。

本次 FP16 copy 对同样 8,388,608 个元素测试：

| 输入首地址 | 实际数据加载 | 静态数据 load 数 | 向量寄存器/线程 |
| --- | --- | ---: | ---: |
| 原始对齐地址 | `ml_lsa_load_dword`，32-bit 打包读取 | 2 | 6 |
| 偏移 1 个 FP16 元素，即 2B | `ml_lsa_load_ushort`，16-bit 读取 | 4 | 8 |

两者均正确。数量是所测汇编中的静态指令位置数，不是整次 kernel 的动态访存条数。

**怎么用：**设计 KV page、量化 block、head stride 和 packed 数据时，保留适合数据类型的对齐。不要为了省少量 padding，把每一行都变成不利于打包加载的起始地址。`multiple_of` 等提示只能声明真实成立的对齐。

### 11.2 缓存访问策略

**是什么：**当前后端支持 `tl.load(..., cache_modifier=...)`，会把策略编码到数据加载指令中。本次 FP16/FP32 copy 的默认、`.ca`、`.cg`、`.cv` 均正确：默认与 `.ca` 的数据 load 使用 `ca|mie`，另两种分别使用 `cg|mie`、`cv|mie`。

**怎么用：**可将缓存策略作为优化变量，分别评估一次性大块读取和重复读取。保持工作集、复用次数与访问布局一致，再看缓存命中和时间。这里已确认策略进入机器指令；具体绕过哪级缓存、是否带来收益，要依据目标负载的计数与计时，不能只按参数名称判断。

### 11.3 FP32 精度模式与计算代价

**是什么：**`input_precision` 是编译器选择计算路径的入口，同名精度选项在本机不一定对应不同硬件模式。

本次 `256³` FP32 GEMM、tile `32³`、4 warps、1 stage，同一输入的结果如下：

| 模式 | 实际矩阵指令类型 | 寄存器/线程 | shared/block | 相对 FP32 参考的最大绝对误差 |
| --- | --- | ---: | ---: | ---: |
| `ieee` | FP32 matrix mad | 26 | 8 KiB | 0 |
| `tf32` | FP32 matrix mad | 26 | 8 KiB | 0 |
| `tf32x3` | FP32 matrix mad | 26 | 8 KiB | 0 |
| `bf16x3` | BF16 matrix mad | 57 | 4 KiB | ≈3.36e-4 |
| `bf16x6` | BF16 matrix mad | 86 | 4 KiB | ≈4.20e-5 |

**怎么用：**先确认实际指令、误差和寄存器成本，再选择模式。这组测试里 `tf32` 没有切换成另一种矩阵指令；BF16 多项补偿路径虽然 shared 更少，却显著增加寄存器，并且耗时高于直接 FP32 路径。它们不能作为无需验证的加速开关。

### 11.4 矩阵转置布局与数据准备

**是什么：**TCU 的计算形状相同，A/B 的行列存储方式仍会改变输入准备。

本次 BF16 `256³` GEMM 的 `A×B`、`A×Bᵀ`、`Aᵀ×B`、`Aᵀ×Bᵀ` 都通过校验，全部使用 BF16 matrix mad。B 按转置方式读取时，每线程寄存器从 16 增至 19；四种 shared 均为 4 KiB。

**怎么用：**线性层权重、Attention 的 K 和 MoE 权重应连同 consumer 一起选择布局。把运行时转置或重排移动到可复用的预处理阶段，是否值得，取决于后续消费次数与准备成本；不能只比较转置前后的数学 shape。

### 11.5 流水线深度与驻留

**是什么：**stage 控制编译器流水线及缓冲安排，会消耗 shared memory。它是利用搬运和计算路径的编译参数。

本次相同 BF16 `256³`、tile `32³` 测得：

| `num_stages` | shared/block | 寄存器/线程 | 正确性 |
| --- | ---: | ---: | --- |
| 1 | 4 KiB | 16 | 通过 |
| 2 | 8 KiB | 16 | 通过 |
| 3 | 12 KiB | 16 | 通过 |
| 4 | 16 KiB | 16 | 通过 |

**怎么用：**用 stage 隐藏数据准备开销时，同时计算驻留减少的代价。先测试较浅流水，再在 shared 容量允许的范围增加；这组小 GEMM 的耗时没有随 stage 增加而持续下降。上表的线性容量关系只对这组 kernel 成立。stage=1/2/3/4 的所测汇编都可见 `g2scnt(0)` 等待；不能单凭 stage 数或更多 SME load 静态位置推断已有多请求重叠。

### 11.6 执行掩码、任务颗粒度与地址计算

**执行掩码：**本机汇编使用 `tmsk` 和相关保存/恢复指令管理 lane 的执行条件。对不等长序列、尾块与稀疏任务，应尽量让同一个 Warp64 的线程具有相近工作量。能将相似长度、相似稀疏度的任务放在一起时，可减少无效 lane 和路径分化。

**SM 级颗粒度：**设备只有 16 个 SM，需要同时考虑每个 SM 能驻留多少个 block。以每 SM 只能驻留一个 block 为例，17 个等长 block 会形成一个完整波次和一个仅有一个 block 的尾波。小 batch decode 或窄矩阵可尝试沿 token/head、输出维或 K 维增加并行；split-K 还需要计入合并、原子更新或额外输出的成本。

**统一地址计算：**SRF 可承载 warp 一致的地址与循环数据。page 基址、行跨度等尽量在同一组线程间复用；不规则逐元素 page 查表、除法和取模会增加指令。布局重排应把这部分计算成本一起计入。

这三项用于指导分块和调度，不代表不经测试就应排序任务、启用 split-K 或增加 warp 数。

### 11.7 多 stream 与 Graph 的当前实测边界

**是什么：**多 stream 和 Graph 是使用硬件执行资源的运行时入口；接口存在与任务实际重叠是两个问题。

本次使用两个独立、各一个 CTA 的长计算 kernel，11 次计时，计算结果通过 `atol=rtol=1e-6` 校验：未捕获 Graph 时，串行两个任务约 1.56 ms，两个 stream 约 1.60 ms，**该配置没有测到并发收益**。不能据此推出芯片完全不支持 concurrent kernel。

单 stream Graph 可运行；所测双 stream fork/join 捕获在当前软件栈报 `capturing stream has unjoined work`。

**怎么用：**小任务优先把单 kernel 的 grid 与工作分配做好。需要多请求重叠或跨 stream Graph 时，先验证对应执行图和时间线，不把“用了两个 stream”计作已获得硬件并发。

## 12. 如何确认能力已经触发

能力确认按下面顺序进行，不把不同证据混成一个支持结论：

1. **表达层**：记录 API、dtype、tensor rank、stride、对齐、mask、消费者、launch 参数与环境开关。更换这些条件可能选择不同编译路径。
2. **IR 层**：Triton 看 `kernel.asm["ttgir"]`、`["llir"]` 与 metadata；候选位图、类型转换和 intrinsic 声明不等于最后已执行相应机器指令。
3. **机器指令层**：Triton 看 `kernel.asm["asm"]`；C++ 可对已编译 binary/fatbin 使用 `ixobjdump --dump-sass`。汇编文本的 `ml_* / sl_*` 与反汇编的大写名字属于不同表示方式。
4. **功能层**：完整对拍，并覆盖实际 tile、尾块与数值范围。编译成功但数值错误的路径不能进入性能比较。
5. **性能层**：检查资源、动态计数与无 profiler 时间。专用指令可能被转换、重排、同步或驻留下降抵消；有指令不等于已提速。

本次 `ixobjdump --dump-sass` 虽正常返回，也存在部分指令地址没有输出助记符的情况，不能把未显示当作不存在。INT8 dot4 的证据保留为已运行的 C++ 接口、`llvm.bi.idot4` 和正确性；不补造缺失机器助记符或每周期吞吐。

**SDK 声明的边界**：已扫描安装版 `llvm/IR/IntrinsicImpl.inc` 等文件，提取出 547 个 `llvm.bi.*` 名称，其中有更多 matrix、SME、SMEX、TMA、WGMMA、barrier 与 async-copy 声明。它们跨多代目标，547 不是 V150 可执行指令数，更不能从声明直接认定本卡可用。当前高层 TLE 的 WGMMA/相关 barrier 仍按已有失败记录处理。

**本轮探针范围**：16 项 Triton 普通算术/整数/转换，10 项 CoreX C++ 接口，12 项独立进程 SME 触发组合，6 项统一值/原子语义，共 44 个功能配置。42 个通过，2 个明确失败分别是 `dp2a_lo` 编译失败与所测 FP16 load→FP32 cast→dot 数值失败。除此以外的 SDK 声明没有被扩写成已确认硬件能力。（2026-10-15）


---

实测与复核：2026-10-15，`baai-v150-temp / sc-flagtree36`，物理 GPU 2。计算与 copy 探针使用无 profiler CUDA Graph，7 组样本；每组分别包含 10 次 GEMM 或 5 次 copy。新增 44 项功能配置主要核对 lowering 与正确性，没有据此发布峰值算力或新的加速比。特殊函数的计数来自独立 ixKN Instruction 采集。探针代码、运行输出、LLIR、汇编和计数器原始结果保存在 `control-workspaces/v150-hardware/` (external archive)。Warp 通信、shared 冲突和历史资源压力的补充依据为 [原知识库](./v150-knowledge.md)。

实现入口可查 [FlagTree Iluvatar 后端](https://github.com/flagos-ai/FlagTree/tree/main/third_party/iluvatar)，SME 搬运实现可查 [MemoryOpToLLVM.cpp](https://github.com/flagos-ai/FlagTree/blob/main/third_party/iluvatar/lib/Conversion/TritonGPUToLLVM/MemoryOpToLLVM.cpp)。本文以目标安装版本的实际产物为准。
