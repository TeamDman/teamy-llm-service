# Shared Qwen decisions and continuous inference

**Plan status:** Complete — locally qualified and installed; no publication
**Primary implementation root:** repository root
**Last updated:** 2026-10-05
**Intent audit:** Passed against the active goal and its preceding shared-residency, image-choice and memory questions.

## How to update this plan

Use `[ ]` not started, `[~]` active, `[x]` proven and `[!]` blocked. Keep evidence beside the task. Do not mark a smaller serial-only implementation complete. Root coordinates Cargo and GPU validation; agents must not run concurrent model loads or conflicting builds.

## Authoritative guidance and traceability

| ID | Accepted requirement | Work and acceptance |
| --- | --- | --- |
| U1 | Qwen-backed `decide` shares resident weights with `prompt`, including through `serve`. | B/C: same owner/runtime identity, mixed daemon calls, one model upload. |
| U2 | Images can appear in both the prompt and supplied choices, using explicit Liquid input and direct image paths. Julia remains text-only. | B: encoded client-owned parts, positioned embeddings, ordered scores and image qualification. |
| U3 | Use continuous scheduling rather than an explicit batch CRUD interface. | C: arrivals admitted while other requests execute; actual multi-slot decode, not threads around a serial gate. |
| U4 | Omitted generation length means no output-token limit; only an explicit length imposes one. | A/C: EOS/cancellation termination, unlimited beyond initial cache capacity, finite limits remain exact. |
| U5 | Remove artificial context/token ceilings. Exceeding trained or fitting capacity warns and makes best efforts unless `--strict`. | A/C: real capacity calculations, strict pre-execution rejection, explicit warning and documented context rollover/degradation when needed. |
| U6 | Distinguish trained context quality from positional and allocation constraints. | C/D: verified model metadata and implementation limits; no claim that extrapolation preserves accuracy or that a finite GPU can retain infinite history. |
| U7 | Under memory pressure suspend/sequence work, preserve independent state and cancellation, and log low memory, suspension and resumption. | C: pressure/replay tests and real overlapping requests; no cross-request history or duplicate weights. |
| U8 | Explain and report allocated memory, device readings, prompt/image positions and continuation capacity. | C/D: typed runtime report, checked geometry, unknown readings stay unknown; distinguish allocation from physical residency. |
| U9 | Make behaviour work before measuring and optimizing it. | E: real text/image/mixed daemon baseline first; bounded measured optimization and correctness checks after changes. |
| U10 | Maintain purpose-based teamy-docs locally; do not push or wait for hosted CI. | D: local book/link checks and no publication. |
| U11 | Use updated local vLLM and Ollama as references. | C/D/E: source links and adoption notes; reference clones remain untouched. |
| U12 | Preserve existing local/daemon/interactive routes, logs, cancellation, Julia and legacy generation. | A/B/C/E: targeted regression tests and current-source CLI qualification. |

## Intent audit evidence

1. Extraction: separated shared weights, multimodal choices, continuous scheduling, unlimited generation, warning/strict semantics, trained-context interpretation, pressure suspension, memory observability, optimization ordering and local documentation into U1–U12.
2. Traceability: every requirement maps to a task and a behavioural check. Existing daemon/image work is foundation, not a substitute for concurrent Qwen qualification.
3. Adversarial omission: retained best-effort non-strict behaviour, explicit-only output limits, actual batching, independent state, resumption and cancellation, image choices, one resident weight copy, optimization after correctness, and the no-push instruction.

Earlier repository-organisation work is not reopened. Prior plans remain the evidence for their completed features.

## Verified foundation and execution ownership

- Existing Vox transport delivers streamed tokens, typed results, request logs and cancellation; native owners remain on their CUDA loading thread.
- At the start of this work, the adapter ran complete jobs serially behind a global service GPU gate. The current Qwen route uses shared access leases and one continuous owner; incompatible provider replacement remains exclusive.
- Vendored `slots.rs`, `lanes.rs` and `session.rs` already isolate KV/recurrent state and batch decode. Prefill is chunked and lane-oriented; the lane request needs multimodal and scoring completion modes.
- Pinned model metadata declares 262,144 positions, 16 attention layers, 48 recurrent layers, four 256-dimensional KV heads. F16 KV costs 65,536 bytes per position per slot; F32 recurrent state costs 156,893,184 bytes per slot.
- Runtime allocation and initialized host-upload bytes differ. Activation/capture pools, vision and driver budgets must be included beyond cache arithmetic.
- Root owns service residency/access coordination, Vox integration, plan, local book and validation. The CLI track owns generation request/argument propagation. The scheduler track owns GGUF owner/runtime and vendored numerical scheduling changes. The decision track owns finite-choice preparation/results and decide CLI.

## Design decisions

- `GenerateRequest.max_new_tokens: Option<usize>`; `None` is unlimited, never an implicit 256-token output cap. `strict: bool` defaults false.
- One GGUF owner accepts generation and label-scoring jobs. Scoring verifies unique single-token labels with the resident vocabulary and reads final prefill logits; no prose generation is necessary.
- Daemon concurrency defaults to two; local one-shot execution defaults to one. A configurable accumulation delay defaults to zero. It must not delay every token.
- Per-job capacity is distinct from resident allocation. Changing a request budget must not load a second model or evict/reupload the same weights.
- When allocating all desired histories is impossible, non-strict execution may suspend and replay requests, and ultimately use a bounded rolling history with visible warnings. Strict execution rejects requests that cannot preserve the requested history/explicit continuation. Any loss of old context is reported, never described as lossless context extension.
- A trained-context limit is not a universal hard inference cutoff. Numerical positions, RoPE behaviour, allocator limits and verified kernel shapes remain real constraints. Do not use warning policy to bypass checked integer bounds or unsafe kernels.

### [x] A. Propagate unlimited and strict CLI contracts

**Work:** update shared generation fields and all prompt/interactive/benchmark/prewarm callers; add server concurrency settings; preserve finite-token compatibility and daemon logging.

**Validation:** model-free parser/request tests, source-wide caller compilation, positive finite limits and unlimited omission, strict propagation to local and daemon requests.

**Complete when:** current CLI help, reflected arguments, wire objects and local calls agree, without invented default output limits.

### [x] B. Add Qwen finite-choice preparation and results

**Work:** Qwen selection, ordered literal/template choices and client-encoded images; labelled chat preparation; typed scoring metadata rather than fabricated Julia encoding; shared runtime route.

**Validation:** text/vision input ordering, label/token verification, probability mapping, malformed template rejection before file reads, Julia image rejection, real CUDA text and image choices locally and through IPC.

**Complete when:** the existing model can choose between supplied text/image alternatives using the same resident owner that generates text.

### [x] C. Implement responsible continuous residency and pressure handling

**Work:** shared-weight mutable state arena, accurate per-slot budgets, bounded scheduling steps, actual multi-slot decode, image prefill, scoring retirement, independent cancellation, warning/strict handling, suspension/replay and rollover, typed memory reporting. Replace Qwen's whole-request serial gate with an access lease that still excludes incompatible backend replacement.

**Validation:** deterministic scheduling/state/cancellation tests and current-source CUDA acceptance with two prompts plus two decisions. Exercise capacity pressure and strict refusal; verify continued generation after initial capacity, no token duplication on replay, no cross-request state, no second weight upload, late arrivals, cancelled/suspended requests and healthy subsequent jobs.

**Complete when:** overlapping requests actually share a batched decode step, mixed Qwen work shares weights, and memory pressure produces validated sequencing/resumption instead of silent corruption or unhandled exhaustion.

### [x] D. Maintain local reusable documentation

**Work:** update finite-choice, resident inference, context/memory and performance methodology chapters; describe current limits honestly and reference adopted vLLM/Ollama behaviour. Keep examples synthetic and purpose-oriented.

**Validation:** `teamy-docs/scripts/build.ps1`, `teamy-docs/scripts/check-links.ps1`; inspect rendered updated chapters. No Git push or public CI.

**Complete when:** a new Rust project can discover the relevant scheduling, scoring, warning/strict and memory practices without reading this conversation.

### [x] E. Qualify and optimize the working implementation

**Work:** build real CUDA release, record functional baseline with NDJSON tracing, then optimize observed bottlenecks. Use the existing profiler/log-file practices. Do not repeatedly benchmark an unchanged scenario instead of implementing validated improvements.

**Validation:** focused tests, owned Clippy and current-source CUDA CLI/IPC tests. Measure resident decision latency, prompt TTFT, mixed throughput and peak VRAM before/after; retain the same correctness checks and model/config identity. Compare serial and concurrent work rather than treating lower aggregate runtime as proof of per-request latency.

**Optimization bound:** after the functional baseline passes, persist one UTC cutoff 30 minutes ahead in ignored validation evidence. Stop experimentation at the cutoff or an established target; retain the fastest correct variant. The cutoff does not end outstanding correctness/qualification work or redefine goal completion.

**Complete when:** numerical results, streaming/cancellation, memory sequencing and all explicit goal requirements have current evidence; report measured improvements and remaining hardware/quality boundaries.

## Completion audit

Each U1–U12 requires direct current-state evidence. Green parser tests do not prove GPU batching; concurrent RPCs do not prove batched numerical work; one synthetic image does not prove broad image quality; allocation arithmetic does not prove physical residency. Keep the goal active while any required acceptance is unproven. User `update.ps1` stays untouched. Disk-space failures require waiting for the user.

### Completed evidence, 5 October 2026

The installed executable matches the qualified release SHA-256 `1aaf09648184674d20d1d69717258ce4a0dda828f96cf267791ba5db109f1c2b`. The previous installed binary is retained in ignored validation evidence. No commits or pushes were made and the existing `update.ps1` was not changed.

| Requirements | Direct evidence |
| --- | --- |
| U1–U3 | Final CUDA receipt `run-20261005-065819`: two 512-token prompts plus two decisions, 510 joint decode steps at width 2, two mutable-cache rebuilds and constant 16,810,714,496-byte language weights. Both counting outputs and token IDs match serial controls. Three-image input/choice scoring selects the red option; a blue-image prompt answers `Blue`. |
| U4–U7 | Model-free unlimited/strict propagation tests; real EOS with no output bound; trained-context and physical-budget strict rejection before output. Receipt `pressure-stream-20261005-063317` covers suspension after 221 generated tokens, complete replay parity, queued cancellation and warned rollover. Final-build `final-routes-20261005-070226` independently observes and cancels a suspended request after streaming; the surviving 512-token request and following decision succeed. |
| U8 | Model-free `memory` does not load a model. Final daemon reports exact known allocations separately from device-wide CUDA readings, per-request positions/capacity, queue phases and actual batch counters. Final image capture: known allocations 20,434,332,736 bytes, CUDA used 22,713,135,104 bytes and free 3,043,430,400 bytes. These are snapshots, not peaks or guaranteed reservations. |
| U9 | Correctness preceded the bounded optimization pass. Matched baseline `perf-baseline-20261005-063731` reduced mixed completion from 12,486.47 ms at one slot to 8,258.18 ms at two. Prototype `perf-prefill128-20261005-064328` measured warm fresh-client decisions at 280–333 ms and mixed completion at 7,780.81 ms with two slots. Final build separately qualifies explicit `--prefill-tokens 128`, including a 323.97 ms later decision. |
| U10–U11 | Six purpose-based local chapters cover scheduling, scoring, images, memory, interactive reuse and performance, with pinned vLLM/Ollama source references and their differing constraints. Local mdBook 0.5.4 build and 2,512 references in 49 HTML documents pass. Generated HTML has chapter headings and code examples. Browser policy blocks `file://` preview, so visual layout inspection was unavailable; no workaround or publication was attempted. |
| U12 | 286 focused tests pass, one host-dependent test is ignored, and owned-package all-target Clippy passes with warnings denied. A separate core contract run passes four unit and eight integration tests. Final local prompt → decide → prompt script succeeds with one Qwen load and zero decision load time. IPC recovery, image choices, active/queued/suspended cancellation and independent streamed histories are exercised. Julia/legacy contracts retain regression coverage; those backends were not rerun as GPU benchmarks in this goal. |

The optimization allowance began at `2026-10-05T06:35:47.7569572Z` with fixed cutoff `2026-10-05T07:05:47.7569572Z`. The measured target was reached in the 128-position candidate; later work qualified correctness rather than opening more performance experiments. The cutoff and close outcome are retained in `.validation/continuous-qwen/optimization-window.json`.

At this 2026-10-05 checkpoint the prefill default was 32. As of 2026-10-09 the CLI, service and GGUF adapter default to 64, following a separately qualified and approved throughput/scoring tradeoff. Explicit `--prefill-tokens 16` restores the later 16-token scoring baseline; see the current README for rollback and resource tradeoffs. Explicit 128-position prefill is qualified for the exercised workloads but slightly changes score rounding; it is not presented as universally equivalent. Single-query and multi-query attention also use different reduction paths: an independently retained prose probe changes the greedy choice at a near-tie before any cache rebuild. Counting/replay parity does not establish bit-identical prose, broad visual accuracy or a universal latency percentile. The trained 262,144-position quality boundary is reported; its full F16 KV history cannot fit beside these weights on 24 GiB. Non-strict context discard is warned and changes available history; strict mode rejects instead.

Current acceptance is complete for the requested local implementation, pressure handling, measurement and documentation. Raw traces, temporary clients and receipts stay under ignored `.validation/continuous-qwen`; all owned qualification servers and clients have exited.
