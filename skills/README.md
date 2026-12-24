# KDA skill directory

Start with the task's target and the matching [backend profile](../backends/).
Use the profile's stage rules to select skills. Each first-party folder is
a directly discoverable skill with a matching name in its SKILL.md header.

| Target | Task backend | Optimization | Additional evidence |
|---|---|---|---|
| [MTT S5000](../backends/mthreads-s5000.yaml) | musa / mp_31 | [MUSA](musa-kernel-optimizer/SKILL.md) | [Verified compiler path](musa-kernel-optimizer/references/s5000-verified.md), [timeline](musa-kernel-optimizer/references/measured-guide.md), [isolated MCU](musa-kernel-optimizer/references/isolated-mcu.md) |
| [ZW810E](../backends/thead-zw810e.yaml) | ppu / ppu001 | [PPU](ppu-kernel-optimizer/SKILL.md) | [Architecture](ppu-kernel-optimizer/references/ppu-architecture.md), [matrix and transfers](ppu-kernel-optimizer/references/matrix-and-transfer-lessons.md) |
| [BI-V150](../backends/iluvatar-ivcore11.yaml) | corex / ivcore11 | [V150](iluvatar-v150-optimization/SKILL.md) | [ixKN](iluvatar-ixkn-analysis/SKILL.md), [hardware](iluvatar-v150-optimization/references/v150-hardware.md) |
| [H100 / H800](../backends/cuda-sm90.yaml) | cuda / sm90 | [Triton CUDA](triton-cuda-optimization/SKILL.md) | [KernelWiki](KernelWiki/SKILL.md), [NCU](ncu-report-skill/SKILL.md), [profile comparison](nvidia-profile-comparison/SKILL.md) |

## Shared workflow

1. Use [profiler discovery](backend-profiler-discovery/SKILL.md) to check tools
   in the execution environment. Verify capture and export on the target kernel.
2. Load [TLE](tle-optimization/SKILL.md) only when enabled by the task and
   confirmed by the project documentation and API probe.
3. Follow the [operator report](operator-optimization-report/SKILL.md) for
   baselines, ablations, regressions and [PR preparation](operator-optimization-report/references/pull-request.md).

## Maintenance

- Put device knowledge in the owning skill's references/ and link to it from
  other skills. Keep device probes and launchers in the skill's scripts/.
- Keep [shared evidence code](../scripts/kda_evidence/) with the checkout.
  Run run_microbenchmarks.py and probe_capabilities.py through the selected
  skill to bind its device checks and tool list. Planning is the default.
- KernelWiki and ncu-report-skill are pinned Git submodules. Initialize them
  with `git submodule update --init` before CUDA research or NCU analysis.
- Keep measurements in a separate task workspace. Recheck the device and
  software versions before applying a historical finding to a new run.
