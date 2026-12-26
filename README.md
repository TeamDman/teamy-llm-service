# Teamy LLM Service

Persistent local LLM service for Teamy tools.

V1 exposes Facet-serializable request/response/event models, extracts the Teamy-Studio Burn Qwen3.5 path, and keeps the Vox-facing service boundary isolated from backend internals.

## Workspace

- `teamy_llm_core`: shared service types.
- `teamy_llm_prompt`: bounded Liquid rendering into ordered text and local-image parts, without file reads.
- `teamy_llm_burn_qwen35`: Teamy-Studio Burn Qwen3.5 backend extraction and Python reference/export harness.
- `teamy_llm_julia_common`: shared publisher-compatible Julia encoding and qualification fixtures.
- `teamy_llm_burn_julia` and `teamy_llm_onnx_julia`: native and ONNX finite-choice providers.
- `teamy_llm_makepad_gguf`: resident quantized CUDA generation with pinned weight and prompt-token checks.
- `teamy_llm_service`: in-process service facade, model registry/cache, serialized per-model generation, and optional Vox trait/API.
- `teamy_llm_cli`: typed Figue commands, model preferences, batch inference and resident scrollback chat sessions.

The workspace pins `facet`, `figue`, and `vox` to TeamDman/facet revision
`d0c3140ec6683f80249d50d74fa073911e0dfeb9`. The CLI follows the typed command and
module conventions demonstrated by `teamy-rust-cli` and Cloud-Terrastodon; those
projects are structural prior art and have independent dependency pins.

## Finite-choice core contract

The additive [finite-choice module](crates/teamy_llm_core/src/finite_choice.rs)
defines Facet request/result types and a provider seam. Input and candidate options
can each contain text and encoded visual bytes. Each provider declares supported
modalities independently. Unsupported visual input fails before provider invocation.
Results preserve option IDs and order, finite logits and normalized softmax probabilities.
Those probabilities are not calibrated confidence.

The [complete example](crates/teamy_llm_core/examples/finite_choice_contract.rs)
uses fixed synthetic logits. It compiles and checks the contract without weights,
an image decoder, a GPU or network access:

```powershell
cargo run --offline --locked -p teamy_llm_core --example finite_choice_contract
cargo test --offline --locked -p teamy_llm_core
```

Julia-1's declared profile is text-only with 2 to 20 choices. The core module is independent
of model execution. The local `teamy-llm decide` command connects it to native Burn and ONNX
adapters; `--daemon` also invokes those providers through the typed resident service RPC. It does not add Julia image interpretation. Both adapters have passed
six independent publisher-reference cases with exact encoding/order and fixed numerical tolerances.
This validates the tested cases, rather than establishing calibration or full-context performance.

## Real decision models

Supply text with `--prompt` and repeat `--choice` for each of 2–20 answers. The typed
`choice: Vec<String>` preserves input order. The default report shows choice labels, normalized
percentages and a histogram. Text remains the default when redirected; ANSI styling is
terminal-only. Julia-1, native inference and CUDA are the text interface defaults. Add `--output-format json` for the complete versioned result.

```powershell
teamy-llm decide --help
teamy-llm decide --prompt "How to add structured logging to a Rust command-line application." --choice "Writing programs" --choice "Playing games" --choice "Managing photos"
"A note about writing a Rust program" | teamy-llm decide --prompt - --choice "Writing programs" --choice "Playing games"
```

The short command uses the version 1 `julia-native-model.json` location record in the
runtime configuration directory. Its `model-dir` must be an absolute path to already
acquired native Julia artifacts. `--model-dir '<native-model-dir>'` overrides that record;
missing or invalid configuration fails with guidance to supply the flag. The record is
independent of the generation model's `default-model.json`. Neither inference nor location
resolution downloads weights, searches directories or writes configuration.

Existing version 1 `--request` JSON and JSON stdin callers retain their default JSON output.
Keep request input separate from the text flags; ONNX requires an explicit model directory
and runtime library:

```powershell
Get-Content choice.json -Raw | teamy-llm decide --provider native --model julia-1 --model-dir '<native-model-dir>' --device cuda
teamy-llm decide --provider onnx --model julia-1 --model-dir '<onnx-model-dir>' --runtime-library '<onnxruntime.dll>' --device cuda --allow-cpu-fallback --request '@choice.json'
```

The ONNX CUDA flag explicitly permits mixed placement: the qualified graph runs matrix
operations on CUDA and integer shape/index operations on CPU. Without that flag, this graph
fails strict CUDA preparation. `--profile-prefix` records placement and returns its timestamped
trace path in the JSON result. `--repeat` reuses the loaded provider and records each inference
duration. Machine results remain on stdout; logs remain on stderr, including with JSON output.

Native CUDA uses explicit FP32 tiled matmul and retains the vocabulary in an immutable
host mapping, uploading only the ordered embedding rows needed by a request. Tokenizer
parsing and checkpoint validation overlap CUDA setup; the provider is published only
after its workers join successfully. Capability and policy checks precede startup;
encoding must succeed before inference, although numerical preparation can start sooner.

The native provider automatically persists compiled CUBIN kernels beneath its resolved
cache home. Compatibility includes the executable, CUDA toolkit contents and device
architecture; an exclusive lease protects writes. Missing or unusable entries compile
again. The first request for a new executable can therefore take longer than subsequent
fresh processes, even though each process loads its own model. The cache is trusted local
executable material; its checksum detects accidental corruption, not hostile replacement.

Use `--debug --log-file 'julia-timing.ndjson'` for phase diagnostics. Measure complete
process exit and output EOF separately when assessing latency, and distinguish an empty
kernel cache, populated kernel cache and GPU-resident provider. See the purpose-based
[performance guide](https://teamdman.github.io/teamy-docs/performance-analysis.html#diagnose-julia-with-ndjson-before-timing)
for tracing boundaries and the distinction from Tracy capture through `teamy-profiler`.

## Quantized OrcaRouter prompts

The new `qwen3.8-27b-uncensored-q4-k-m` model uses Makepad's native CUDA GGUF executor, with
resident quantized weights and independent Hugging Face token-ID verification before prefill.
The existing Qwopus Burn model and configured default are retained. Text generation remains
supported; the newer local Liquid/vision implementation below passed small-fixture CUDA checks.
Tool calls are not implemented for the new model.
The Orca session defaults to an 8,192-token context shared by the formatted prompt and requested
output. `--context-tokens` accepts 128 to 32,768 for this provider. It does not change the legacy
Burn model's context. The service rejects a request when the formatted prompt token count plus
`--max-new-tokens` exceeds that capacity; the error reports both counts and the selected capacity.
It does not truncate the prompt. A capacity change replaces the resident GGUF runtime and loads
the model again. The supported range bounds allocation; available GPU memory still limits what fits.
Omitting explicit model selection warns with commands to inspect the default and available models.

```powershell
teamy-llm model list
teamy-llm prompt --model qwen3.8-27b-uncensored-q4-k-m --no-thinking --max-new-tokens 64 'Why is the sky blue?'
teamy-llm doctor benchmark --model qwen3.8-27b-uncensored-q4-k-m --no-thinking --repeat 3 --max-new-tokens 32 --log-level debug --log-file '<capture.ndjson>'
```

Use a solitary `-` prompt to read UTF-8 text from stdin, up to 2 MiB. The CLI preserves input
whitespace and rejects invalid UTF-8, excess bytes and empty input. Other prompt arguments do
not consume stdin. The byte limit is separate from the model's token capacity:

```powershell
Get-Content ./prompt.txt -Raw -Encoding utf8 | teamy-llm prompt `
  --model qwen3.8-27b-uncensored-q4-k-m --context-tokens 8192 --max-new-tokens 64 -
```

### Render prompts with local images

Opt into Liquid explicitly and place the image path directly in the template:

```powershell
teamy-llm prompt --model qwen3.8-27b-uncensored-q4-k-m `
  --template 'Describe this image: {% image "images/example.png" %}' --max-new-tokens 128
teamy-llm prompt --template 'Compare {% image "before.png" %} with {% image "after.png" %}' `
  --render-only --output-format json
teamy-llm prompt --model qwen3.8-27b-uncensored-q4-k-m `
  --template-file ./prompts/compare.liquid --var 'question=What changed?'
```

`--template-file -` reads a UTF-8 template from stdin. Choose one of positional text,
`--template`, or `--template-file`; ordinary prompts remain literal text. Repeat `--var`
for string-valued `name=value` inputs. Interpolated values are not parsed again.

The [typed renderer](crates/teamy_llm_prompt/README.md) completes the entire render before
image acquisition. `--render-only` returns versioned ordered text/image parts without opening
image paths or loading a model. Paths in skipped branches are not acquired. Relative paths
resolve from the invocation's current directory, including saved templates stored elsewhere.

PNG/JPEG requests allow 4 image occurrences, 8 MiB per compressed image, 16 MiB compressed
total, decoded dimensions from 2 through 4,096 pixels and 64 MiB combined RGB storage.
Vision requires the matching pinned `mmproj-Qwen3.8-27B-Uncensored-f16.gguf`; acquire it
separately with `teamy-llm model prepare qwen3.8-27b-uncensored-q4-k-m --with-mmproj`.
Prompting never downloads it implicitly. Projected vision vectors enter the language sequence
at each tag's position, with Qwen spatial M-RoPE and context accounting. The filename is not
sent as model text. Julia's decision command remains text-only.

The pinned projector's `f16` filename actually contains BF16 tensors. The local executor
expands them exactly into F32, retaining their exponent range and values, and uses F32 CUDA
matrix operations with F16 matrix execution disabled for that tower. This adds roughly
1.86 GB of host weight storage and CUDA storage; the artifact and Q4 language weights are
unchanged. Filename precision is not an execution-precision guarantee.

Image token-budget preflight uses compiled configuration bound to the pinned projector's
expected SHA-256 and length. It does not open the projector or parse unverified metadata.
The owner verifies the complete file before parsing/using its weights, then checks those
parsed fields against the compiled configuration. Text-only requests never open it.

`--timeout-ms` excludes queue wait and language-model loading, but includes the first lazy
projector load, image encoding and generation. `--stop-after-duration` requests cancellation
from CLI startup across all phases. Neither preempts an executing load or GPU kernel.

CUDA vision attention streams its calculation without retaining a quadratic score array.
Liveness-planned activation arenas and available-device-memory admission with a 1 GiB reserve
bound allocation demand. These checks do not guarantee that every permitted shape fits;
other device use and later allocations can change the available budget.

The local renderer passed 19 model-free tests, and the core passed 11 tests on 3 October 2026.
Release CLI preview checks passed inline/file/stdin inputs, variables, skipped branches,
invalid syntax, forbidden constructs, duplicate variables and input exclusivity, using
missing image/model locations to check that previews do not acquire those resources.
Selected Rust checks passed 516 distinct tests: 238 owned-package library tests, 270 vendored
Makepad tests and 8 core integration tests. Two existing host-dependent tests remained ignored;
Clippy passed for the changed owned packages.
Live CUDA checks recognised synthetic 224×224 red-square PNG and blue-circle JPEG fixtures,
preserved their order in a two-image prompt, and reversed the description when image order
was reversed. Traces counted 49 image positions per fixture. Resident cancellation at 150 ms
ended nonzero, followed by successful image and text recovery. Missing files, unsupported
PPM, Windows drive-relative paths, legacy-provider images and explicit context overflow were
rejected. The final locally installed build also recognised a 768×512 PNG's red square on the
left and blue circle on the right, using 384 image positions and 413 total prompt positions.
Independent preprocessing/embedding parity and shapes beyond that tested fixture remain
unqualified; these narrow checks do not establish general vision accuracy.

With a prewarmed local language service, the first 224×224 image request reached visible-token
readiness in 2.071 s; subsequent single-image requests took 0.623–0.717 s and ordered-pair
requests 0.956–1.028 s. These JSON runs emitted stdout only after completion. Fresh processes
that loaded their own language and vision models took 6.873–13.361 s to token readiness, with
uncontrolled disk-cache state. Debug/NDJSON diagnostics and GPU-memory sampling were enabled.
The 8,192-token context and 40-token generation cap produced short fixture-specific answers;
these are individual samples, not a throughput or general latency guarantee.

The highest sampled whole-device usage was 21,688 MiB, including an approximately 1,857 MiB
baseline. It does not establish larger-image memory fit. The captured release executable had
SHA-256 `fa8d0d543125ee8e15bbc6572f37d9399111db1554b8f6c0df57faf04854247c` and was built from the
uncommitted working patch over `6aaae2cfc36dd0f27f5a5f48aea578d49ea2c32a`. Its base commit alone
does not reproduce the changes. No remote publication occurred during qualification.

The final locally installed executable has SHA-256
`5fbbfc508104bdb5d133e0cd7dab158bc0a2cf53af7a1fb29c77040410fe7f22`. Its fresh-process non-square
fixture reached visible-token readiness in 8.831 s, completed 21 output tokens in 9.243 s,
and recorded 11.759 s harness wall time including startup and GPU-sampler shutdown.
Its highest sampled whole-device usage was 21,686 MiB. This separate capture retains its own
build identity; the preceding 10-sample timings belong to the earlier executable. See
[image prompts](https://teamdman.github.io/teamy-docs/image-prompts.html) for the complete
measurement boundaries and qualification record.

`--log-level` aliases `--log-filter`; `--log-file` appends NDJSON to an explicit file.
For local builds, `scripts/cargo-cuda.ps1 -CargoArguments @('build', '--release', '--locked', '-p', 'teamy_llm_cli')`
uses the existing CUDA toolkit and fails if native kernels cannot be built. See
[performance analysis](https://teamdman.github.io/teamy-docs/performance-analysis.html) for the
template and profiler practices behind these captures.

### Observe synthetic video with OneVision 2.5

The optional `video` command accepts a local H.264 MP4, timestamped PNG/JPEG frames
or a duplex stream. It uses the pinned 4B model inside offline rootless Podman on
the qualified Windows desktop. The model can return a stale answer after a screen
change. See [setup, CLI and Vox examples, benchmarks and limits](docs/onevision.md).
Leave `--onevision-cache` unset on `serve` to keep video disabled.

## CLI cancellation

The local CLI accepts the same cancellation options as `teamy-rust-cli`:

```text
teamy-llm prompt --stop-after-duration 2m --max-new-tokens 200 "Why is the sky blue?"
teamy-llm prompt --stop-after "LLM model weights loaded" --max-new-tokens 200 "Why is the sky blue?"
```

`--stop-after-duration` accepts `humantime` durations such as `500ms`, `2s`, and `1m`.
`--stop-after` matches a tracing span or event message. Cancellation is cooperative: it is checked
between model-loading and generation operations, so it cannot preempt an already-running Burn/CUDA
kernel.

## Thinking modes

The CLI defaults to direct answers using each model's qualified prompt template. Use `--thinking`
when deliberate reasoning is useful. Direct mode defaults to 256 new tokens; Thinking defaults to
1,024 for the legacy model and 512 for named or configured-default Orca selection. With an Orca `--model-dir`,
set `--max-new-tokens` explicitly to leave room for the prompt. That flag overrides all defaults.

```text
teamy-llm prompt --no-thinking --max-new-tokens 128 "Why is the sky blue?"
teamy-llm prompt --thinking --max-new-tokens 1024 "Compare two approaches and justify the choice."
```

A long-lived `TeamyLlmService` also retains the default hybrid CUDA runtime per model after its
first request. This reuses lazily populated GPU weight caches for later requests; preparing a model
invalidates its cached runtime so updated weights are never reused.
The service also caches tokenizers, reloading when file length or modification time changes.
Runtime reuse requires the same service process. Without `--daemon`, each CLI prompt process
loads its own runtime. With `--daemon`, fresh clients can reuse a prewarmed local service.
Switching between Burn and GGUF drops the competing runtime objects to limit GPU memory pressure.
Allocator-held GPU memory can outlive those drops; local interactive prompt/decision mode changes
use an owned-process replacement to release the previous backend's residency. Daemon mode retains
its model-free relay child and leaves provider ownership with the independent server.

## Resident local service

Start the service in one terminal. An explicit model performs a one-token prewarm before the
listener accepts clients. On Windows, the default address is the local named pipe shown here:

```powershell
teamy-llm serve --address 'local://\\.\pipe\teamy-llm-service' `
  --model qwen3.8-27b-uncensored-q4-k-m --context-tokens 8192
```

`serve` defaults to 64 tokens per prefill scheduling step. The service and GGUF
load configuration use the same default; explicit `--prefill-tokens` values take
precedence. Fresh `--daemon` clients keep their process-per-request behavior.
There is no automatic daemon startup: a future `teamy-llm serve` launch uses this
default unless its command line supplies an override.

Larger chunks can improve throughput by doing more input work per GPU step. They
can require more activation/workspace memory (reservation depends on chunk size
and resident slot count) and delay another request or cancellation until the
current GPU step finishes. Chunk size also changes floating-point reduction and
rounding: scores from different configurations are not numerically identical,
and selections can change, especially near ties. The measured local fixture kept
its selections; that does not guarantee identical selections on other inputs.

The local Qwen3.8-27B Q4_K_M/RTX 4090 100-client JSON qualification took 15.85 s
at 64 tokens versus 43.92–44.44 s at 16. These measurements are workload-specific.
To restore the previous qualified scoring configuration, gracefully stop the
daemon and restart it with an explicit override:

```powershell
teamy-llm stop
teamy-llm serve --prefill-tokens 16
```

Restart with `teamy-llm serve` to return to the 64-token default. Preserve any other
explicit endpoint, model or scheduling options when restarting. An already
running daemon retains its launch configuration.

Then run fresh prompt clients from another terminal:

```powershell
teamy-llm prompt --daemon `
  --model qwen3.8-27b-uncensored-q4-k-m --context-tokens 8192 `
  --max-new-tokens 64 'Why is the sky blue?'
Get-Content ./prompt.txt -Raw -Encoding utf8 | teamy-llm prompt `
  --daemon `
  --model qwen3.8-27b-uncensored-q4-k-m --context-tokens 8192 --max-new-tokens 64 -
```

Keep the same model and context capacity to reuse the prewarmed runtime. An explicit `--model`
selects the server's named inventory; omitting it uses the server's configured default. Prompt
`--model-dir` remains local-only. The transport accepts local IPC, with no TCP fallback,
automatic server start or local inference fallback on connection failure. Omitting the
service's model starts a listener that loads models on their first request.

The client option has three states: omitted or `--no-daemon` uses local inference; bare
`--daemon` connects to the default endpoint; `--daemon '<local-endpoint>'` selects another
endpoint. Do not combine the two flags. A bare optional-value option consumes the next
non-option token, so put positional prompt text first or use `--daemon -- 'Question'`.
`serve --address` remains the server's listening configuration.

Decision and interactive clients use the same selection:

```powershell
teamy-llm decide --prompt 'A note about writing a Rust program' `
  --choice 'Writing programs' --choice 'Playing games' --daemon
teamy-llm interactive --daemon --model qwen3.8-27b-uncensored-q4-k-m --max-new-tokens 64
teamy-llm prompt 'Why is the sky blue?' --daemon 'local://\\.\pipe\teamy-llm-review'
```

The daemon resolves an omitted native Julia model location from its own record. Explicit
decision model/library paths become client-resolved absolute paths and are then opened by
the server. Interactive daemon mode owns a transport relay child with no model runtimes;
the independently started server owns inference and remains running when that client quits.

Request-scoped tracing returns on a separate typed diagnostic channel. Client `--log-filter`
selects source events independently of the server's own console/file filters. Direct prompt
and decision clients retain source metadata, span stack and span-close busy/idle nanoseconds
as `daemon_*` fields in their `--log-file` NDJSON. Interactive mode first replays the typed
events inside its relay child, then the parent captures formatted stderr under `worker_log`;
the embedded source fields are text rather than first-class parent JSON fields. Recognized
tracing records preserve their level and source filter across that extra hop, while arbitrary
native stderr remains subject to the parent's ordinary worker filter.
The capture queue is bounded to 128 events with a 16 KiB aggregate text payload per event.
Nonblocking capture truncates or drops excess diagnostics and returns a count summary;
inference and cancellation never wait for diagnostic credit. Human replay uses the usual
stderr writer, with NDJSON independent of terminal ownership.

Ctrl+C or duration cancellation cancels the client's active call, not the server. Server
shutdown separately cancels and drains its active blocking jobs. Neither can preempt a
running GPU kernel. `--stop-after` observes client spans and forwarded event messages;
forwarded source span stacks are metadata and do not establish server-side span selection.
See [resident inference connections](https://teamdman.github.io/teamy-docs/resident-inference.html)
and [request diagnostics](https://teamdman.github.io/teamy-docs/logging.html#forward-one-requests-diagnostics)
for the locally added interface and its MFT prior art.

## Resident interactive inference

Start a terminal session with an already prepared model:

```powershell
teamy-llm interactive --model qwen3.8-27b-uncensored-q4-k-m --max-new-tokens 64
teamy-llm model default set qwen3.8-27b-uncensored-q4-k-m
teamy-llm model default show
teamy-llm model list --output-format text
```

The `>>>` line prompt uses normal terminal scrollback. Enter submits; Alt+Enter or
Shift+Enter inserts a newline where the terminal supports it. A trailing backslash
continues input on another line. For reliable multiline paste on every backend,
enter `"""` on a line by itself, paste/type the block, then enter `"""` on its own line
to submit. The draft shows `...` while this block is open. Bracketed multiline paste
also stays in one turn until Enter where the terminal backend supplies paste events;
the Windows console backend supplies ordinary key events instead. Ctrl+U abandons
the current draft and exits multiline mode.
Left/Right/Home/End, Backspace/Delete and Ctrl+U edit the draft. Ctrl+C or Esc cancels
active work and quits when idle; Ctrl+Q or Ctrl+D quits. `/help` lists controls, `/exit`
quits, and `/clear` (or `/reset`) clears the conversation while retaining the model.
`/decide` switches to finite-choice JSON input when configured; `/chat` returns to chat:

```powershell
teamy-llm interactive --model qwen3.8-27b-uncensored-q4-k-m --max-new-tokens 64 `
  --decision-provider onnx --decision-model-dir ./models/julia `
  --runtime-library ./runtime/onnxruntime.dll --device cuda --allow-cpu-fallback
```

Without `--daemon`, the interface owns stderr and keeps one inference child resident within each mode. Its
native diagnostics are captured, human logs print between output chunks with the draft
redrawn safely, and optional NDJSON continues independently with existing destination
filters. No alternate screen or scrollback clearing is used. Repeated prompts retain
validated weights and tokenizers. Successful turns extend a typed user/assistant history
sent through the worker and daemon to the provider. Failed, cancelled, and malformed
replies never add a turn; a cancelled partial answer may remain visible in scrollback.
Decisions do not enter chat history. Daemon chat checks conversation capability before
submitting inference; restart an older daemon with the updated CLI to enable retained chat.

Conversation input is bounded to 64 completed turns and 1 MiB. `--context-tokens`
sets a hard total formatted input/output budget (default 8192). Tokenized input plus
an explicit `--max-new-tokens` must fit before numerical runtime loading; overflow
reports an error and keeps existing history for `/clear` or a new larger-budget session.
Without an output token limit, generation is capped at the remaining context capacity.
There is no automatic eviction of earlier conversation turns.
Switching between different local providers replaces the child to release allocator-held
GPU memory; returning then reloads its model. Managed Qwen prompt/decision requests share
resident weights, and daemon clients retain their model-free relay across mode changes. Cancellation is cooperative.

`--script ./sessions/repeat.json` exercises the same engine without terminal drawing,
using bounded version1 actions and one typed JSON outcome per action. Request failures are
shaped outcomes; invalid scripts, broken transports and shutdown failures exit nonzero.
For two conversation turns in one resident prompt worker, save this versioned input:

```json
{"version":1,"actions":[{"prompt":{"text":"Why is the sky blue?"}},{"prompt":{"text":"What causes a rainbow?"}}]}
```

```powershell
teamy-llm interactive --model qwen3.8-27b-uncensored-q4-k-m --max-new-tokens 64 `
  --script ./sessions/repeat.json
```

Prompt success is tagged `result.prompt.result`, containing the typed generation result.
Decision success is tagged `result.decide.result`, containing `DecideOutput`; decision
actions use `{"decide":{"request-json":"<serialized version 1 choice document>"}}`
with an explicitly configured Julia provider. Optional `cancel-after-ms` requests
cooperative cancellation. A cancelled action returns `result: null`, an `error` and
`cancelled: true`; the worker can accept the next action.
See [resident interactive inference](https://teamdman.github.io/teamy-docs/interactive-inference.html)
and [terminal ownership](https://teamdman.github.io/teamy-docs/terminal-ownership.html).

Model preferences use a separate atomic, versioned record. Preparation does not overwrite
an explicit preference; explicit selectors bypass it. Interactive sessions snapshot their
implicit selection at startup. Home/cache overrides follow the template, and all commands
use generated Figue help, including inherited logging and cancellation options.
Changing a default from another process does not change an open session's model or label;
start another session to use the new preference.

Session-script `elapsed-ms` measures parent time from before submission through its terminal reply,
including a mode-change worker restart. `first-token-ms` uses that same parent start and records
the first token event, which may contain empty text. Successful `worker-elapsed-ms` measures the
child job separately, excluding parent restart and transport. The first action starts after the
initial worker handshake, so these fields do not measure full CLI startup.

The vendored Makepad loader now supports a read-only Windows mapping through `memmap2`. It
retains a file handle that excludes ordinary writes and deletion while the mapping is alive.
CUDA still uploads weights to device memory; mapping avoids the separate owned host weight
arena. If mapping fails, the loader reports the reason and uses its owned-arena path.

Our adapter verifies every model byte on each runtime load before session preparation.
The known Orca artifact uses a compiled table of 1,002 ordered SHA-256 chunk digests,
checked against an independently compiled canonical root. The table was authored in one
guarded pass that also matched the original frozen whole-file SHA-256. Bounded parallel
workers (up to 32 available logical CPUs) freshly verify all chunks; file timestamps and mutable receipts cannot skip this
check. Unknown identities retain serial whole-file hashing. Audit output distinguishes
`compiled-sha256-chunks-v1` from `full-sha256`; the former identifies the original full hash
through its trusted commitment rather than claiming a new serial whole-file digest.

This is our identity policy, rather than a Makepad requirement. Resident reuse avoids
repeating it for the same loaded runtime. The loader retains the exact verified mapping
for weight loading and reserve retries. Cold generation overlaps CPU-only model verification
with tokenizer parsing in a scoped worker. Both jobs must finish successfully, and the exact
prompt/output token budget must fit, before a new GPU session is constructed. Tokenizer
failures cancel and join the CPU reader; structural-only artifact inspection cannot enter
the validated cache. Compatible resident sessions avoid another model hash.

Windows uploads use two bounded 64 MiB pinned
staging slots; completion events prevent reuse while DMA is reading them, and cleanup
drains pending transfers before freeing host memory. Cold loading still includes fresh
verification, GPU upload and session preparation. The vendor changes start from Makepad revision
`9e5e3d2b03214f8c2c37adffa0e308c815662060` and retain its numerical execution and CUDA kernels.
Read-only sharing assumes immutable backing bytes and a stable model path; it does not protect
against privileged mutation or path retargeting. Measure cold-start latency separately from
fresh clients using a prewarmed service.

The vendored Makepad loader, LLM executor and CUDA store send routine runtime diagnostics
through the application's `tracing` subscriber. Upload and graph summaries and native
host-launch diagnostics use debug targets under `teamy_llm_makepad_gguf::cuda`;
`--debug` includes them, while `--log-filter warn` hides successful profiling messages.
Recoverable fallbacks and cleanup failures retain warning or error levels. Direct CLI
`--log-file` output records these events as NDJSON; generated text remains on stdout.
The native launcher bridge changes host logging only, preserving kernel mathematics and
selection. Device assertions and failures in an external driver are outside this bridge.

## Performance baseline

The `doctor benchmark` command defaults to the fixed prompt `Why is the sky blue?`, no output-token cap, and
both native prompt modes. Its versioned report contains one row per request. Reports default
to text on a terminal and JSON when redirected; `--output-format json` requests JSON explicitly:

```powershell
.\scripts\cargo-cuda.ps1 -CargoArguments @(
  'run', '--release', '--locked', '-p', 'teamy_llm_cli', '--',
  'doctor', 'benchmark', '--timeout-ms', '600000'
)
```

`time-to-first-token-ms` starts when the request is submitted, so it includes model loading and
prompt processing. `time-to-completion-ms` covers the entire request. `tokens-per-second` is the
token-event emission throughput (`(generated token count - 1) / (completion - first event)`). A first
event can contain empty text, and the GGUF adapter can delay events for UTF-8 completion; these are
end-to-end callback timings, not kernel-only decode or first-visible-text timings. Run each
mode in a new process (`--no-thinking` or `--thinking`) for a process-cold comparison; run both in
one invocation to observe the long-lived CUDA runtime cache's warm follow-up request. Use
`--repeat 3` with one explicit thinking mode to compare process-cold and resident requests.

## CPU profiling

The Burn backend has optional Tracy CPU zones around the decode path. This is an opt-in feature:
the normal build has no Tracy dependency. Its client disables default features and uses
`only-localhost`, matching `teamy-rust-cli`; it will not use broadcast discovery or request a
Windows firewall exception. With the Tracy capture UI listening, enable it only for the profiling
build:

```powershell
.\scripts\cargo-cuda.ps1 -CargoArguments @(
  'run', '--release', '--locked', '-p', 'teamy_llm_cli', '--features', 'tracy', '--',
  'doctor', 'benchmark', '--no-thinking', '--max-new-tokens', '64', '--timeout-ms', '600000'
)
```

Save the resulting `.tracy` capture, then use the local `teamy-profiler` repository to rank the
exclusive CPU time of its spans:

```text
teamy-profiler tracy csv export <capture.tracy> --top 25 --table
```

This exposes host-side work and synchronization in the current hybrid decode path. It does not
replace a GPU-timing tool when kernel-level CUDA timings are required.

## CUDA runtime

Prompt generation requires CUDA and does not fall back to CPU inference. Julia decisions accept
an explicit CPU device as well as CUDA. The workspace pins Cudarc to the
CUDA 13.3 ABI and checks the following before inference:

- NVIDIA driver series 580 or newer, with `nvidia-smi` reporting CUDA Version 13.3 or newer.
- `CUDA_PATH` set to the CUDA 13.3 Toolkit installation.
- `%CUDA_PATH%\bin\x64\nvrtc64_130_0.dll` and `nvrtc-builtins64_133.dll` present.

Install the CUDA 13.3 Toolkit with its `nvrtc_13.3` component, open a fresh terminal, then rebuild.
The program adds `%CUDA_PATH%\bin\x64` to its own DLL search path before it loads Cudarc, matching
the CUDA 13.3.1 Windows layout.
Because Burn compiles CUDA code to PTX with NVRTC, a driver which merely meets CUDA 13.x minor-version
compatibility but reports an older CUDA version cannot run it. Update the NVIDIA driver before running
this program if it reports less than 13.3.

The unit tests check the CUDA contract. The ignored hardware test validates the configured Toolkit and
driver on a compatible machine:

```text
cargo test --workspace cuda_13
cargo test -p teamy_llm_burn_qwen35 installed_cuda_runtime_matches_contract_when_cuda_path_is_configured -- --ignored
```


## Runtime inspection and diagnostics

The public surface is `status`, `serve`, `stop`, `prompt`, `decide`, `interactive`,
`doctor [benchmark]`, and the existing `model` management commands. `decide model list`
reports decision compatibility separately from generation preparation. The former public
`health`, `memory`, `benchmark`, `top-tokens`, `top-completions`, and `rank` commands are
retired without compatibility aliases. Backend token/continuation scoring and its numerical
tests remain internal; they do not establish GGUF support for those diagnostics.

```powershell
teamy-llm status --output-format json
teamy-llm serve
teamy-llm stop
teamy-llm doctor --output-format json
teamy-llm doctor benchmark --model qwen3.8-27b-uncensored-q4-k-m --no-thinking --repeat 3 --max-new-tokens 32
```

`status` queries an existing local daemon, never starts one, and never loads weights.
`--address` selects an isolated local endpoint for status/stop/serve. A completed status
observation exits successfully even when `reachable` is false; inspect its reason field.
It reports the answering daemon's PID/build, default selection, resident models, outstanding
inference calls and GGUF lane/cache allocations. NVIDIA device memory is device-wide and
rounded to MiB; it is not per-process ownership. Julia/Burn allocation bytes and WDDM
per-process bytes are explicitly unavailable, rather than represented as zero. A busy
exclusive numerical owner can make the allocation detail temporarily unavailable.

`stop` requests cancellation of active/queued inference and waits for owners to drain before
closing the selected listener. Active model preparation is drained to completion. Running GPU
kernels cannot be forcibly preempted. The reply
records drained work and requested shutdown; it does not kill a PID or stop unrelated work.
A disconnected stop client still initiates shutdown. A 30-second client drain timeout is an
error, not a claim that the daemon exited. Status is observational; stop is a mutating control.

Plain `doctor` checks CUDA prerequisites, artifact metadata/presence and declared selected-model
capabilities. It does not load weights, perform inference, or guarantee image/cache admission.
`doctor benchmark` executes text generation in one process; its rows record the model, backend,
execution scope and `initially-resident` state. A fresh process's first load and later cache reuse
must not be conflated with uncontrolled operating-system disk-cache warmth. Prompt/decide routing
is unchanged: omission of `--daemon` executes locally; explicit `--daemon` reuses that service.

## Decision reports and TSV

`decide` defaults to human text for both text flags and JSON request input, including redirected
stdout. The report repeats acquired prompt text, shows the selection criterion, preserves input
choice IDs/order, marks the best ID, and shows normalized choice scores. These are scores among
the supplied choices, not calibrated certainty or a generated explanation. Images appear only as
`[image]`; acquired bytes and source paths are never interpolated into the report. `NO_COLOR`
disables styling; redirected text has no ANSI.

Use `--output-format json` for the unchanged complete typed result. For a minimal PowerShell
pipeline, TSV has one header plus one physical row per choice in input order:
`option_id`, `choice`, `probability`, `logit`, `is_best`. Numeric probabilities/logits retain
round-trip f64 precision, not rounded percentages. Booleans are `true`/`false`.

```powershell
teamy-llm decide --prompt 'Choose a language' --choice Rust --choice Python --output-format tsv |
    ConvertFrom-Csv -Delimiter "`t" |
    ForEach-Object { [double]::Parse($_.probability, [Globalization.CultureInfo]::InvariantCulture) }
```

TSV escapes backslash as `\\`, tab as `\t`, carriage return as `\r`, newline as `\n`, and
other control characters as `\u{hex}`. Thus choice labels cannot add columns/rows or inject
ANSI. Escapes are literal text in `ConvertFrom-Csv` fields; decode only if original label controls
are needed. Other typed reports also accept TSV, with Rust field names as stable headers and
nested fields represented as compact JSON with the same cell escaping. Prompt remains a text/JSON
stream and rejects CSV/TSV. Decision CSV remains unsupported; existing general CSV behavior is
unchanged. Machine stdout contains no headings, percentages, styling or progress; diagnostics use
stderr. Check exit status before consuming any output.

Routine load/tokenization/queue/session/vision and request timing spans, cache-resume details,
first-token notices and intentional default-model selection are DEBUG. Actionable memory
pressure, admission refusal and degraded behavior retain warnings/errors; deliberate model
preparation and listener lifecycle retain INFO. Command dispatch and completion use direct DEBUG
events with the command name, success, cancellation state and elapsed milliseconds. There is no
command-as-work progress envelope or 0-of-1 counter. Actual work may report safe, operation-specific
counts and rates through tracing.

Stderr defaults to INFO; `--log-filter`/`--log-level` overrides `--debug`, then `RUST_LOG`.
`--log-format text|ndjson` controls diagnostics separately from result `--output-format`.
`--log-file '<capture.ndjson>'` independently defaults to DEBUG and NDJSON; use `--log-file-filter`
and `--log-file-format` to override those defaults. Automatic span-close timing receipts go to
the file, including daemon and owned interactive-worker receipts, rather than human stderr.
Useful INFO updates and WARN/ERROR events remain visible. Tracy retains its separate profiling
filter. See [logging and progress guidance](https://teamdman.github.io/teamy-docs/logging.html#local-independent-sink-rollout).
