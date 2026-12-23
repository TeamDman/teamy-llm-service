# Native CUDA GGUF adapter

This crate keeps Q4_K_M weights in their GGUF encoding on the GPU. It uses
[Makepad's native LLM executor](https://github.com/makepad/makepad/tree/9e5e3d2b03214f8c2c37adffa0e308c815662060/libs/ai/llm)
at one immutable revision. It does not convert the model into a Burn FP16 bundle.

A dedicated thread owns the CUDA session. The public `GgufRuntime` facade is
`Send + Sync`; the session and its pointers stay on the owner thread. Jobs and
token events use bounded channels. The caller's event callback runs on the
caller thread. Split UTF-8 bytes are decoded with Makepad's incremental decoder.

The adapter accepts dense `qwen35`, GGUF file type 15 (`Q4_K_M`), text or typed
text/image prompts, and one generation at a time. It disables MTP. Mixed
auxiliary F32/F16 tensors remain in their declared formats. Tool execution is
outside this adapter.

## Build

Use an existing Windows CUDA toolkit and MSVC installation. These assignments
affect the current PowerShell process; they do not install or change a toolkit:

```powershell
$env:MAKEPAD_CUDA_ROOT = $env:CUDA_PATH
$env:MAKEPAD_GGML_CUDA_ARCH = '89'
$env:MAKEPAD_GGML_REQUIRE_CUDA = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
cargo check -p teamy_llm_makepad_gguf --locked -j2
```

`89` targets an RTX 4090. Makepad's CUDA build must succeed; the required-CUDA
setting rejects a build that would otherwise produce an unavailable-backend
stub. Device ordinal defaults to zero and can be set at process startup with
`MAKEPAD_LLAMA_CUDA_DEVICE`. `GgufLoadOptions.device_id` must match that setting.
The application initializes the cuBLAS setting before starting worker threads.

## Use

`GgufLoadOptions::orca_qwen_q4(path)` supplies the frozen OrcaRouter model hash.
The published filename is `Qwen3.8-27B-Uncensored-Q4_K_M.gguf`, revision
`fc437a3374c9977bdc339a8ec106dcd9a0357001`, 16,810,714,496 bytes, SHA-256
`3445102e9cde5d562508642c100a2f5ac3368a5a3f748442811d7a95daee3bec`.
Acquisition and licence acceptance happen outside this crate.

Pass a fully rendered prompt to `generate_with_events`; the adapter does not
guess a chat template. `GgufGenerationOptions::validate(prompt)` checks basic
bounds before loading artifacts. The caller must also tokenize independently
and check that prompt plus completion fits the chosen context.
Its report includes generated IDs/text and prefill/decode
wall times, plus the prompt token IDs. Supplying `expected_prompt_token_ids`
rejects a mismatch with an independent tokenizer before GPU prefill.
Its audit includes model hash, dimensions, actual device name and
the source revision. Event backpressure contributes to those wall times.
Callbacks must return promptly. One token event is buffered to preserve the
final decoder tail; callback latency is not a GPU first-token compute metric.

## Images

`GgufLoadOptions.projector` supplies a local matching projector, its frozen
SHA-256 and byte size. The CUDA owner verifies and loads it lazily on the first
image request; text generation does not open the projector or allocate vision
weights. The guard remains alive while the tower is resident. Actual artifact
acquisition and confirmation of the published identity belong to the model
catalogue and prepare command.

`generate_parts_with_events` accepts ordered `GgufPromptPart::Text` and
`GgufPromptPart::Image` values. Images contain decoded RGB8 and dimensions;
paths, template rendering and decoding belong to the caller. The preceding
text must end in `<|vision_start|>` and following text must start in
`<|vision_end|>`. Ordinary templates containing no images take the unchanged
text route, including independent prompt-token validation.

For mixed prompts, independently encode each framed text segment and supply
their concatenated IDs through `expected_prompt_token_ids`. The adapter checks
those IDs before GPU prefill. Its returned `prompt_token_ids` inserts the
vocabulary's `<|image_pad|>` ID once per image embedding position; the new
`image_token_count` distinguishes image positions. These pad IDs describe
sequence occupancy: prefill injects projected vectors directly rather than
looking up the pad token's text embedding. Text, image positions and completion
all count against the configured context.

The tower uses CUDA explicitly on the language session's startup-selected
ordinal, with no CPU or Metal fallback. It preprocesses, encodes and injects
each image in order. Although the pinned projector filename ends in `f16`, its
weights use BF16. Preparation expands those values losslessly into F32 in a
single final arena, with a 1 MiB conversion buffer; CUDA vision GEMM uses F32
and does not convert these weights to F16. This increases the resident vision
weight storage to roughly 1.86 GB without changing the source artifact or the
language model's Q4 weights. The pinned Qwen tower uses 16-pixel patches merged in 2 by
2 groups: a processed 512 by 512 image occupies 256 language positions with
5,120-value embeddings for the OrcaRouter 27B model. Makepad's image prefill
retains spatial M-RoPE and advances the later text positions appropriately.

Requests accept up to four images, dimensions in 2 through 4,096 pixels each,
with at most 64 MiB of combined decoded RGB. The pinned bilinear preprocessor requires two
source pixels per axis. Only one image-shape graph is resident: changing shape
evicts its old device weight mirror before allocating the new one, bounding
peak vision residency. Image-prefill graph keys use the same context buckets
as text prefill. Images with different shapes may therefore need recompilation.

`GgufProjectorOptions::image_token_count_for_dimensions` is pure preflight using
the compiled configuration for the pinned projector identity. It opens no
artifact or GPU session, allowing context overflow to be rejected before
preparing the language session. Its count uses the same resize/grid helper as
authoritative owner-thread prefill. Arbitrary projector identities are rejected.
The owner verifies every byte before parsing GGUF metadata or loading weights,
then requires that the parsed configuration matches the compiled values.

`GgufPreflight::with_projector` attaches its identity to an already verified
language preflight. `GgufRuntime::configure_projector` attaches it to an existing
resident language owner, enabling images after earlier text-only requests
without repeating language verification or upload. Configuration does not
read artifact bytes. Once a tower is loaded, a different SHA or size is rejected;
the same identity reuses the original guarded artifact. The service serializes
configuration with generation through its GPU gate.

Tracing separates `gguf_vision_load`, `gguf_image_preprocess`,
`gguf_image_encode` and `gguf_image_prefill`, recording dimensions and image
positions without image paths or contents. Cancellation and timeout checks
surround preprocessing and encoding, and every image-prefill GPU batch. A
running vision kernel or projector weight load is observed after it returns;
the next request resets any partial language state.

Cancellation is checked between hash blocks and before and after loading.
Generation cancellation and timeout are checked between prefill batches and
between decode tokens. A running GPU
kernel cannot be preempted. Dropping the last facade waits for its owner to
finish and release the CUDA session. Typed cancellation and timeout errors are
preserved across the owner-thread response channel.

Load diagnostics separate `gguf_verify_identity`, `gguf_load_model` and
`gguf_prepare_session`. These info spans contain byte/dimension counts and
exclude prompt text and paths.

## Validation boundary

Unit tests check argument bounds, cooperative cancellation/timeout, the facade's
thread traits and typed response transport. A successful build does not prove
that a particular model fits VRAM or produces correct output. Real model load,
tokenizer comparison, generation and phase timing are separate qualification
gates. Vision additionally requires a matching projector, measured GPU memory,
real mixed-prompt generation and reference parity; unit tests do not establish
those properties.

## Continuous text-decision prefill

The CLI, service scheduling configuration and `GgufLoadOptions` default to 64
prefill tokens. An explicit size takes precedence; `serve --prefill-tokens 16`
restores the previous qualified scoring configuration after a daemon restart.
The adapter passes its configured size explicitly to the upstream session;
standalone upstream examples retain their own defaults.

Larger chunks can improve throughput but can require more activation/workspace
memory and make individual GPU steps longer. Chunk size and resident slot count
bound the packed activation reservation. Other work and cancellation wait for
GPU-step boundaries. Floating-point scores differ across configurations, and
near-tie selections can change. Local 64-token qualification preserved measured
selections and exact serial/concurrent scores within that configuration; it does
not promise identical selections generally or numerical identity with 16 tokens.

The owner packs compatible active text-only finite-choice requests into one
prefill step. Each sequence contributes one full configured prefill chunk;
variable prompt lengths and partial tails keep their solo chunk boundaries.
Choices, labels and questions may differ. Chunks of eight tokens or fewer stay
on the existing solo path to avoid the CUDA Q8_1/BF16 routing boundary.
The packed activation reservation is bounded by configured chunk size times
resident slot count. Images and replay retain their existing paths. Generation
decode still gets its alternating scheduler turn; no batching wait is added.

KV bounds, recurrent state and RoPE positions remain separate. CUDA retains
indexed writes even when a batch covers every recurrent row; scheduler lane
order is not an identity mapping. Weight slabs are dequantized once per batch,
then applied at each request's solo GEMM width. Attention uses each request's
solo KV window. Packed recurrent scans still run over separate sequence rows.
Stable lane order keeps window pointers reusable; a changed window signature
invalidates its CUDA capture before replay.

When several text decisions are waiting and no cache is live, the owner may shrink
the empty context arena to their rounded capacity. Later longer requests use the
existing cache growth/replay path. Model weights stay resident and configured
request limits remain unchanged. A failed optional compaction uses normal recovery.

Memory reports expose `batched_prefill_steps`, `last_prefill_batch_width` and
`max_prefill_batch_width` separately from decode counters. The shared debug span
`gguf_batched_prefill` records width and tokens per request. Shared GPU elapsed
time contributes to each participating request's prefill timing; do not sum these
values to estimate device time. Request cancellation and completion checks remain
independent. Backend execution errors fail the affected batch.

Local CUDA qualification on the existing Qwen3.8-27B Q4_K_M model and RTX 4090
passed at 16-token prefill with exact serial/concurrent logits and probabilities,
separate labels and histories, actual width-two prefill counters, cancellation,
disconnection, mixed generation and unchanged PowerShell CLI processes. Receipts:
`C:\Users\Teamy\AppData\Local\Temp\teamy-decision-batching-2378167409864b8da88d0eb42f859fa2\followup`.
This is a scoped local qualification, not parity evidence for every model or
backend. Concurrent RPC completion alone does not establish GPU batching.

Intermediate text-decision chunks use a separate state-only CUDA graph. Its roots
retain every KV/recurrent update and any MTP hidden carry, while omitting unused
output computation and logit readback. A batch with a final chunk keeps outputs
for every member. Final scoring, generation, image spans and replay retain their
existing output paths. State-only graphs reject attempts to read uncomputed
outputs. The resident queue remains bounded, at 128 requests, to admit a burst
of 100 independent CLI processes without requiring client connection pooling.

For opt-in GPU diagnostics, set `TEAMY_GGUF_HOST_SPLIT` in the daemon environment.
The GPU owner emits `GGUF_HOST_SPLIT` timing snapshots to stderr. CUDA event
measurements cover captured graph replay and D2H; first execution/capture steps
have no event duration. The snapshot field `tokens` counts executions, not input
tokens. Profiling is disabled by default.

The October 9 local 100-process even/odd workload reproduced all label logits
and probabilities exactly at 16-token chunks. Larger 64-token chunks were rejected
because they changed logits beyond the qualification tolerance. Width and chunk
size remain explicit daemon settings; these scoped measurements do not establish
a tenfold speedup or justify silently changing numerical tolerances.
