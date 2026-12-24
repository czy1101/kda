# Operator pull requests

## Review the exact change

1. Establish the requested scope: review, draft, commit, push or open a PR.
   Use the project's contribution instructions. Read the upstream PR template
   and a recently merged PR for the same operator on a sibling backend, or
   the closest comparable change. Follow its language, title convention and
   section order. Write new text based on the actual patch and measurements.
2. Check the current branch, intended upstream base, push destination,
   tracked edits, staged diff and untracked files. Verify the backend registry,
   package exports, signatures and runtime dispatch. Confirm new modules will
   be included and that temporary experiments, logs and credentials will not.
3. Compare lint findings with the unmodified base. Keep unrelated pre-existing
   issues outside the patch unless explicitly requested. Review shared timer
   changes separately and disclose their impact. Run repository lint and
   whitespace checks on the exact staged files, including additions.
4. Match the reviewed tree to the tested sources. Report concrete findings
   by severity, location, reproduction and impact. Distinguish actual device
   tests, mocked checks and unverified assumptions. Never count skips as passes.

## Draft a copyable description

When requested, return a title and one fenced Markdown block containing the
entire body. Respect the user's latest formatting request per section. For
FlagAttention-style submissions, use the following outline when consistent
with the upstream example. Replace every field with verified content.

```markdown
## Summary

Describe the operator, hardware, supported semantics and public integration.

## Changes

Explain the retained mechanisms and their hardware rationale. Group related
tile choices together. Identify any shared benchmark infrastructure change.

## Correctness

Give the tested revision, actual pass/skip counts, coverage and limitations.

## Benchmark configuration

Specify device, software stack, dtype, layout, scale, page size, provider,
algorithm settings, timer, warmup, measurement budget, statistic and units.

## Optimized performance

| Case | Batch | Q length | KV length | Q heads | KV heads | QK dim | V dim | Bias extent | Window | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
```

- By default include only the final implementation's full official shape and
  absolute latency for each case. Adapt the columns to the operator. Preserve
  ragged lengths in sequence order, both window bounds and explicit split
  settings where relevant. Move invariant fields to the configuration section
  if needed for readability. Keep optional experiments out of the official table.
- If speedup is requested, use the unoptimized implementation on the same
  device with the same timing protocol. Identify the comparator and aggregation.
  A request to remove speedup from the table also removes its aggregate row.
  Omit speedup throughout when the user asks for timings only. Do not substitute
  a normalized hardware score for a same-device comparison.
- Check each value against final raw results, convert units once, and keep
  historical results distinct. A PR draft must not claim tests of a newer
  revision that were performed only on a previous revision.

## Publish only within authorization

- A readiness question or request for text calls for a review or draft.
  A push request authorizes the named destination, without opening a PR
  unless requested. Respect the authorized environment and transfer method.
- Confirm repository owner, remote branch head, authenticated account, author
  and committer. Apply a requested identity per commit without changing global
  Git settings. Never put credentials in output or transferable artifacts.
- Inspect divergence before pushing. Preserve remote-only commits. For a
  clean transplant, verify the intended paths, file modes and content hashes
  on the new parent. Resolve conflicts without dropping concurrent changes.
  Revalidate affected behavior if the new base changes dependencies or paths.
  Use a normal fast-forward push. Reinspect a moved target before retrying.
- Verify the remote head, parent, diff scope and author/committer after push.
  Report the branch and commit links and any difference from the local commit.
  For an authorized PR, verify the actual base/head comparison includes only
  intended changes and return the created PR URL. Never call a comparison
  link an opened PR.
