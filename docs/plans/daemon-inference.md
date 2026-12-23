# Daemon inference and request diagnostics

**Plan status:** Complete
**Primary implementation root:** repository root
**Last updated:** 2026-10-04
**Intent audit:** Passed against the current daemon request and its optional-value clarification. Earlier completed image work is recorded in `liquid-image-prompts.md`.

## How to update this plan

Use `[ ]` not started, `[~]` in progress, `[x]` complete and `[!]` blocked. Keep decisions and validation below the affected task. A task is complete only when its stated behavior is proven.

## Authoritative user guidance

| ID | Guidance | Coverage |
| --- | --- | --- |
| U1 | Explain how another CLI instance connects to the existing `serve` command. | Client commands, help and documentation; real IPC validation. |
| U2 | Run `prompt`, `interactive` and `decide` through the server instead of in-process inference when selected. | Shared client helpers, retained server runtimes, scripted interactive validation. |
| U3 | Use MFT's `--daemon`/`--no-daemon` prior art, defaulting to local inference. | Explicit route selection before input acquisition; no silent fallback. |
| U4 | Forward request tracing from server to invoking client using MFT prior art. | Bounded request-scoped capture, client replay through its existing tracing outputs and TUI buffering. |
| U5 | Replace the client address option with optional-value `--daemon`: omitted, bare flag or explicit endpoint, using `Option<Option<String>>` if Figue supports it. | Pinned Figue support verified; common reflected `DaemonArgs`, parser tests and examples explaining optional-value lookahead. |

## Intent audit evidence

1. Extraction: separated connection help, all three command routes, default-local behavior, request logging and the latest optional-value correction into U1–U5.
2. Traceability: each entry maps to an implementation task and runtime or parser acceptance below.
3. Adversarial review: preserved bare and explicit daemon forms, default false, MFT as prior art, and the distinction between server listening address and client daemon selection.

## Foundation and decisions

- Existing Vox local IPC supports streaming generation and cancellation. Preserve its result/event drain and native-work shutdown guarantees.
- Pinned Figue revision `d0c3140ec6683f80249d50d74fa073911e0dfeb9` supports named `Option<Option<String>>`. No parser fork or dependency refresh is needed.
- Optional values consume the next non-flag token. Unambiguous bare usage is `prompt "Question" --daemon` or `prompt --daemon -- "Question"`; explicit endpoints may use `--daemon=local://…`.
- `serve --address` configures the listener. Invocation commands use `--daemon` and `--no-daemon`; specifying both fails before reads or connection attempts.
- Connect to an already running local server. Automatic Windows service installation, restart and silent local fallback are outside this change.
- Local IPC carries encoded image bytes from the established Liquid prompt feature; client file paths are not resolved by the server.
- Public documentation uses synthetic examples. Existing untracked user material remains untouched.

## Parallel ownership and execution

Root owns CLI route arguments/client helpers, Vox integration, service wiring, GGUF owner-thread trace propagation and all Cargo/GPU validation. The decision track owns shared decision extraction and its permanent CUDA owner actor. The logging track owns typed capture/replay and output-layer filtering. The interactive track owns worker/TUI/script routing. These tracks join at shared API compilation and IPC acceptance.

### [x] 1. Implement reflected daemon selection and common clients

**Work:** implement three-state arguments, conflict/endpoint validation, server-side default selection and shared generation/decision RPC helpers. Preserve local behavior and literal/template/stdin inputs.

**Validation:** model-free CLI parser tests cover omitted/bare/spaced/equals/no-daemon/conflicting/invalid endpoints and the optional-value positional ambiguity.

**Completion criteria:** the selected route is explicit and all three command help surfaces agree with examples.

### [x] 2. Retain decision inference on a server owner thread

**Work:** move inference/configuration out of CLI coupling; retain one configuration on a permanent thread; serialize with the shared GPU gate. Per-call cancellation must work after reuse. Keep shutdown tracking alive until native work finishes.

**Validation:** shared decision tests, actor queue/cancellation tests and real native Julia repeated requests; prompt → decide → prompt qualification.

**Completion criteria:** subsequent decision requests reuse the runtime without moving CUDA tensors between OS threads.

### [x] 3. Forward bounded request diagnostics

**Work:** capture only each request's span descendants with its client's filter. Replay owned events through existing CLI tracing subscribers and NDJSON/TUI writers. Transfer span/dispatch to actual GGUF and decision owner jobs. Avoid blocking inference on diagnostic backpressure; report dropped diagnostics.

**Validation:** capture isolation/filter/bounds tests and IPC client NDJSON containing server timing/owner events while server console uses a different filter.

**Completion criteria:** clients receive their own diagnostics without other requests' data or unsolicited stdout output.

### [x] 4. Route interactive sessions through the same daemon

**Work:** script/TUI prompt and decide routes use common clients; remote model defaults resolve once on the server; retain local worker behavior. Preserve terminal ownership and cancellation.

**Validation:** protocol and route tests; a real scripted session includes prompt, decide and a second prompt against one server.

**Completion criteria:** remote interactive workers relay IPC without loading local model runtimes.

### [x] 5. Validate, document and install

**Work:** run scoped formatting, affected model-free tests, owned Clippy, CUDA release build and real IPC acceptance. Update purpose-based daemon/logging/TUI documentation and install the qualified CLI using the existing workflow.

**Validation:** `scripts/cargo-cuda.ps1 -CargoArguments @('test','--locked','-p','teamy_llm_cli','--lib')` and corresponding affected service/core tests; Clippy with `--no-deps`; unique owned IPC endpoints for real tests. Record exact commands and outcomes below. No disk cleanup is authorized if space runs out.

**Completion criteria:** source/help/docs/installed CLI agree, no fallback, client disconnect/cancellation and server shutdown drain native work, and user untracked files remain untouched.

## Completion evidence — 2026-10-04

- Scoped formatting passed for CLI, service, core, Makepad adapter and ONNX Julia.
- `scripts/cargo-cuda.ps1 -CargoArguments @('test','--locked','-p','teamy_llm_cli','-p','teamy_llm_service','-p','teamy_llm_core','-p','teamy_llm_makepad_gguf','-p','teamy_llm_onnx_julia','--lib')`: **220 passed**, zero failed. Includes cancellation-before-channel-binding, terminal log/result draining, source-filtered worker replay, owner-thread retention, teardown under the GPU lock and queued cancellation preserving an untouched engine.
- Owned Clippy passed for those five packages with `--locked --no-deps --all-targets -- -D warnings`; release CUDA build passed. Two existing dependency dead-code warnings remain outside this owned-source check.
- Real Windows local-pipe qualification passed on an RTX 4090: Qwen cold and fresh-client/default reuse, native CUDA Julia reuse with second-call `load-ms = 0`, prompt → decide → prompt without language reload, mixed scripted interactive session, in-flight client cancellation/recovery, encoded Liquid image transfer with vision owner tracing, and absent endpoint rejection without local fallback. The intentionally timed-out server drained and exited nonzero using the cancellation convention.
- The server console used `warn` while clients requested `debug`; client NDJSON contained request identities and original phase/owner timings. Interactive parent logs retain the formatted child metadata under `worker_log`; direct prompt/decide retain structured `daemon_*` fields. Source-specific child filtering survives the parent output layer.
- Live evidence is ignored local material under `.validation/daemon-inference/20261004T051612-736be9da/summary.json`; `failure` is null. The cold sandbox capture had no persistent Julia kernel cache. This is functional qualification, not a new cold-latency benchmark or a claim that earlier cold performance targets were re-established.
- Installed the qualified CLI after retaining the previous executable in ignored validation storage. Release/installed SHA-256: `9d271e5dbf55c80e08339eb7154ed6ab75c32cd642b9a20c4628efabf66e0fac`. Installed short help and inert Liquid preview passed.
- The purpose-based resident-inference chapter and links were added to the local documentation book. Publication is separate from these local changes. User `update.ps1` remains untracked and untouched (SHA-256 `f22505a6b52f435d22b75df3d0cee50df772d378cb750c70bf4f7d7a40ee7f0c`).

Native CUDA decision routing was qualified with real artifacts. ONNX routing and platform-neutral lifecycle logic were validated with source/model-free checks; a live ONNX daemon workload and other-host runtime qualification remain outside the tested scope. Pinned Figue automatically offers boolean negation for explicit `no_daemon`, so its generated help shows `--[no-]no-daemon`; no dependency fork was introduced to change that existing parser behavior.

## Risks and acceptance boundaries

| Risk | Guardrail |
| --- | --- |
| Bare optional daemon flag consumes prompt text | Document and test Figue's established grammar; endpoint validation fails instead of using an unintended route. |
| CUDA objects transferred across threads | One permanent decision owner; GGUF already owns its thread. |
| Handler drops while native work continues | Cancellation-on-drop and completion guard held through the actual job; shutdown drains completion. |
| Logs leak between clients or block inference | Dedicated request root span, bounded nonblocking queue, close/drain lifecycle. |
| Target-specific client filter drops replay | Capture applies source filter; client output layers explicitly preserve authorized forwarded events. |
| Retained Julia/text models exceed GPU memory | Shared GPU serialization and real mixed-mode qualification. |

This change qualifies Windows local named-pipe IPC. Platform-neutral model-free logic remains tested; other hosts require their own runtime qualification.
