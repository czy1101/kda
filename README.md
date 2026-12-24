# Kernel Design Agents

Kernel Design Agents (KDA) is an agent-centric workflow for using coding agents to research, implement, verify, and iterate on performance-sensitive GPU kernel tasks across CUDA, MUSA, PPU and CoreX.

This repository documents an early research prototype and remains under active development. Community feedback and contributions are welcome. If you are interested in HAN Lab Mafia's solutions ranking #1–3 on tracks at the MLSys Kernel Contest, see [mit-han-lab/mlsys2026-flashinfer-contest](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest) for performance evaluation and reproduction.

Start with the [skill directory](skills/README.md) to select a backend, profiling tools and reporting workflow.

## Contents

| Path | Purpose |
|---|---|
| `docs/agent-flow.md` | Minimal end-to-end KDA workflow. |
| `AGENTS.md` | Repository-facing agent instructions for Codex. |
| `CLAUDE.md` | Repository-facing agent instructions for Claude Code. |
| `prompts/README.md` | How to use prompt templates. |
| `prompts/basic-flow.md` | Generic starter prompt for a new task. |
| `prompts/optimize-kernel.md` | Entry point for a full optimization run. |
| `prompts/analyze-kernel.md` | Understand the operator without editing code. |
| `prompts/profile-kernel.md` | Produce profiling evidence and one hypothesis. |
| `prompts/final-review.md` | Summarize the best candidate and the evidence. |
| `workflows/kernel-optimization.yaml` | Declarative definition of the optimization loop. |
| `schemas/task.schema.yaml` | Task contract schema. |
| `schemas/candidate.schema.json` | Candidate ledger record schema. |
| `schemas/run-result.schema.json` | Structured result returned by automated Codex runs. |
| `schemas/backend.schema.yaml` | Contract for backend-to-skill routing profiles. |
| `docs/evidence-format.md` | Canonical benchmark and candidate ledger format. |
| `docs/backend-extensions.md` | How to add a chip backend without growing prompts. |
| `backends/` | Backend/architecture matching and stage-specific skill routing. |
| [T-Head ZW810E](skills/ppu-kernel-optimizer/SKILL.md) | [PPU profile](backends/thead-zw810e.yaml), [hardware notes](skills/ppu-kernel-optimizer/references/zw810e-knowledge.md) and PPU diagnostics. |
| [Moore Threads MTT S5000](skills/musa-kernel-optimizer/SKILL.md) | [MUSA profile](backends/mthreads-s5000.yaml), [hardware notes](skills/musa-kernel-optimizer/references/s5000.md) and native MUSA adapter. |
| [TLE backend notes](skills/tle-optimization/references/tle-backends.md) | Shared background for T-Head and Moore Threads. Task-local TLE assessment still applies. |
| `templates/task.yaml` | Fill-in task contract. |
| `templates/operator-workspace/` | Files to drop into an operator repository. |
| `scripts/kernelpilot.py` | Minimal task validator, environment-aware command runner, and Codex driver. |
| `scripts/controlled_ssh.py` | Allow-listed, hash-guarded adapter for execution-only GPU hosts. |
| `CONTRIBUTING.md` | Contribution process and DCO sign-off requirements. |
| `THIRD_PARTY_NOTICES.md` | Third-party component and license disclosures. |
| `third_party_licenses/` | Verbatim upstream license files for distributed third-party components. |

## Community Kernel Wishlist

Have a kernel that needs optimization? [Submit a request](https://github.com/NVlabs/kda/tree/wishlist#submit) directly as a pull request to `wishlist`, with a reproducible definition, representative workloads, and your best-known baseline implementation. No issue is required. The community wishlist currently supports NVIDIA B200 and B300 GPUs only.

[Browse and upvote requests](https://github.com/NVlabs/kda/pulls?q=is%3Apr%20base%3Awishlist), [discuss an idea](https://github.com/NVlabs/kda/issues/new?title=%5Bwishlist%5D%20) if you need help preparing the files, or visit the [project website](https://nvlabs.github.io/kda/). Keep request details in `requests/<github-username>-<kernel-name>/README.md` and use the [wishlist PR template](.github/PULL_REQUEST_TEMPLATE/wishlist.md) for the short description. Merging records the request, while optimization progress and result links remain on the original pull request. Website source lives on `pages`; the PR template and issue chooser settings are maintained on `main`.

## Getting Started
Install the agent workflow dependencies before starting the agent session:

```bash
git clone --recurse-submodules https://github.com/mit-han-lab/kernel-design-agents.git
cd kernel-design-agents

# link skills
mkdir -p ~/.claude/skills
ln -s "$(pwd)/skills/ncu-report-skill" ~/.claude/skills/ncu-report-skill
ln -s "$(pwd)/skills/KernelWiki" ~/.claude/skills/KernelWiki

# or clone the independently licensed ncu skill directly
mkdir -p ~/.claude/skills && cd ~/.claude/skills
git clone https://github.com/mit-han-lab/ncu-report-skill.git
```

Use KernelWiki from this repository's pinned submodule. A direct upstream
checkout may contain artifact snapshots governed by additional terms that are
omitted from this distribution.

## Using KDA with Codex

The workflow assets here are agent-agnostic: Markdown prompts, a declarative
workflow, JSON Schemas, and `SKILL.md` directories. Two naming differences
matter when the driver is Codex instead of Claude Code.

| Purpose | Claude Code | Codex |
|---|---|---|
| Repository instructions | `CLAUDE.md` | `AGENTS.md` |
| Skills | symlink into `~/.claude/skills/` | symlink into `~/.codex/skills/` |
| Start a task | paste `prompts/basic-flow.md` | paste `prompts/optimize-kernel.md` |

Install the skills for Codex:

```bash
mkdir -p ~/.codex/skills
ln -sfn "$(pwd)/skills/KernelWiki"       ~/.codex/skills/KernelWiki
ln -sfn "$(pwd)/skills/ncu-report-skill" ~/.codex/skills/ncu-report-skill
ln -sfn "$(pwd)/skills/backend-profiler-discovery" ~/.codex/skills/backend-profiler-discovery
ln -sfn "$(pwd)/skills/triton-cuda-optimization" ~/.codex/skills/triton-cuda-optimization
ln -sfn "$(pwd)/skills/nvidia-profile-comparison" ~/.codex/skills/nvidia-profile-comparison
ln -sfn "$(pwd)/skills/tle-optimization" ~/.codex/skills/tle-optimization
ln -sfn "$(pwd)/skills/iluvatar-v150-optimization" ~/.codex/skills/iluvatar-v150-optimization
ln -sfn "$(pwd)/skills/iluvatar-ixkn-analysis" ~/.codex/skills/iluvatar-ixkn-analysis
ln -sfn "$(pwd)/skills/ppu-kernel-optimizer" ~/.codex/skills/ppu-kernel-optimizer
ln -sfn "$(pwd)/skills/musa-kernel-optimizer" ~/.codex/skills/musa-kernel-optimizer
ln -sfn "$(pwd)/skills/operator-optimization-report" ~/.codex/skills/operator-optimization-report
```

Skills are user-level: they become available to every Codex session, not only to
sessions started in this repository. Verify inside a Codex session with
`/skills`.

For Zhenwu 810E, declare `target.backend: ppu`, `target.arch: ppu001`,
`target.device: PPU-ZW810E`, and `target.language: triton`; the
`thead-zw810e` profile loads `ppu-kernel-optimizer` even without a profile
command. These are hardware routing identifiers, independent of Triton's CUDA
compatibility target. Read the skill's references for bounded no-PCM analysis,
Windows link setup, and functional capture/export validation. Installation
discovery does not prove profiler usability. `runs/analysis-functional.json`
retains failures for the same environment and prevents automatic retries;
`auto` may fall back while `required` remains an unmet contract requirement.

For Iluvatar BI-V150 tasks, set `target.backend: corex`,
`target.arch: ivcore11`, `target.device: BI-V150 OAM`, and the permitted
`target.language` (for example, `triton`). The `iluvatar-ivcore11` backend
profile routes the hardware optimization skill before diagnosis and the ixKN/IR
analysis skill when profiling. Set `target.profile: iluvatar-ivcore11` explicitly
when desired. The hardware skill assesses native compute/staging opportunities
and verifies their triggers; task correctness and unprofiled benchmarks still
decide which candidates are retained.

Initialize the task in the operator repository, not here, then let KernelPilot
construct the full Codex prompt with absolute KDA paths:

```bash
python3 <kda>/scripts/kernelpilot.py init <operator-repo>
# Fill <operator-repo>/.kernelpilot/task.yaml, then:
python3 <kda>/scripts/kernelpilot.py optimize --workspace <operator-repo>
```

The repository now includes a deliberately small execution layer. It validates
the contract, applies the declared environment setup, launches Codex in
non-interactive mode, captures JSONL events, checks required evidence, and
rejects runs that modify explicitly forbidden paths. The agent still owns
optimization judgment; the runner owns reproducibility and gates.

```bash
# Validate the task and its environment preflight.
python3 <kda>/scripts/kernelpilot.py validate --workspace <operator-repo>

# Run a contracted command with the exact environment setup.
python3 <kda>/scripts/kernelpilot.py run correctness --workspace <operator-repo>

# Discover backend tools and inspect the selected analysis route.
python3 <kda>/scripts/kernelpilot.py discover-tools --workspace <operator-repo>
python3 <kda>/scripts/kernelpilot.py strategy       --workspace <operator-repo>

# Inspect the Codex invocation without running it.
python3 <kda>/scripts/kernelpilot.py optimize --workspace <operator-repo> --dry-run

# Run the optimization loop. Codex authentication must already be configured.
python3 <kda>/scripts/kernelpilot.py optimize --workspace <operator-repo>
```

### Local Codex with a remote GPU executor

The remote server does not need Codex. Put the task contract and evidence in a
small local control workspace, set `execution.transport: ssh`, and declare the
SSH alias and absolute remote repository path. KernelPilot materializes only
`constraints.allowed_paths` under `remote-worktree/` and rejects a push when a
path is not allow-listed or its remote hash changed since pull.

```bash
python3 <kda>/scripts/kernelpilot.py remote inspect --workspace <control-workspace>
python3 <kda>/scripts/kernelpilot.py remote pull    --workspace <control-workspace>
# Codex edits <control-workspace>/remote-worktree/<allowed-path>
python3 <kda>/scripts/kernelpilot.py remote push    --workspace <control-workspace>
python3 <kda>/scripts/kernelpilot.py run correctness --workspace <control-workspace>
python3 <kda>/scripts/kernelpilot.py run benchmark   --workspace <control-workspace>
# When TLE is enabled, inspect its Wiki through the read-only adapter.
python3 <kda>/scripts/kernelpilot.py remote list-wiki --workspace <control-workspace>
```

The adapter is the normal execution boundary, not a substitute for operating
system isolation: the agent instructions and Codex approval policy must also
disallow direct `ssh`, `scp`, and `rsync` calls.

`codex exec` is launched with `--sandbox workspace-write`, JSONL event capture,
and a structured final-output schema. The runner does not bypass the Codex
sandbox or approval model. See OpenAI's
[non-interactive mode documentation](https://learn.chatgpt.com/docs/non-interactive-mode)
for the underlying CLI contract.

## Submodules

The following third-party projects are included as Git submodules. The source URLs and revisions below are intentional and match the gitlinks recorded in this repository.

| Path | Source | Pinned revision | License |
|---|---|---|---|
| `skills/KernelWiki` | [mit-han-lab/KernelWiki](https://github.com/mit-han-lab/KernelWiki.git) | Based on [`76d27b56f804e7e7295d4c570e1e5d7eef4b0a75`](https://github.com/mit-han-lab/KernelWiki/commit/76d27b56f804e7e7295d4c570e1e5d7eef4b0a75), with the repository-maintained release sanitization recorded by the gitlink | MIT for original material; embedded artifacts retain their upstream terms; restricted CuTe DSL artifacts are omitted |
| `skills/ncu-report-skill` | [mit-han-lab/ncu-report-skill](https://github.com/mit-han-lab/ncu-report-skill.git) | [`d1887948c7d53690cfe6605f59c1329b8a1c6bb5`](https://github.com/mit-han-lab/ncu-report-skill/commit/d1887948c7d53690cfe6605f59c1329b8a1c6bb5) | MIT |

These submodules are not covered by this repository's first-party license. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the applicable license text and additional details.

Install the `humanize` Claude Code plugin from the Claude Code plugin UI:

```text
/plugin marketplace add PolyArch/humanize
/plugin install humanize@PolyArch
```

## Minimal Flow

1. Create a separate implementation workspace for the target task.
2. Define the task contract: objective, constraints, validation command, and promotion criteria.
3. Start an agent session in the implementation workspace.
4. Give the agent `prompts/basic-flow.md`, filled in with the task-specific details.
5. Ask the agent to write a short plan draft to `docs/draft.md` in the implementation workspace.
6. Convert the draft into an executable plan, either manually or with a planning tool such as Humanize.
7. Implement in small iterations, verifying after each meaningful change.
8. Record candidates, benchmark or evaluation results, profiling evidence, and final promotion decisions.

The workflow is intentionally independent of any single benchmark harness or hardware target. A downstream task can add its own evaluator, datasets, profiling tools, and domain-specific references.

Validated CuTe candidates can be [exported as Hugging Face kernels](docs/huggingface-export.md).

## Recommended Workspace Layout

Use this repository as reference material, then do implementation work elsewhere:

```text
task-workspace/
  docs/
    draft.md
    plan.md
  runs/
  outputs/
  profile/
  runs/
    benchmark.csv
    candidates.jsonl
    workflow-state.json
    stage-events.jsonl
```

The exact files can change by domain. The important rule is that the agent records enough context for another engineer to understand what was tried, what passed validation, and why the final candidate was selected.

## Contributing

This project accepts outside contributions under the Developer Certificate of Origin process. See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## License

Except for the third-party submodules identified above, first-party documentation, prompts, skills-style content, and assets are licensed under the [Creative Commons Attribution 4.0 International License](LICENSE), and first-party source code is licensed under the [Apache License 2.0](LICENSE).
