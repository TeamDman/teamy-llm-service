# Makepad LLM source

Source: <https://github.com/makepad/makepad/tree/9e5e3d2b03214f8c2c37adffa0e308c815662060/libs/ai/llm>

Revision: `9e5e3d2b03214f8c2c37adffa0e308c815662060`.

The source, build script and original tests were copied from this pinned
revision. The upstream root MIT license is retained in `LICENSE`, including
its copyright and permission notice.
Text uses LF line endings, matching the upstream Git blobs rather than the
Windows checkout's CRLF conversion.

Local changes:

- `makepad-ai-loader` resolves from the sibling vendored loader. All other
  Makepad dependencies remain on the same exact upstream Git revision,
  retaining their existing features and platform conditions.
- `LlamaSession::from_model_with_progress` exposes the existing session
  construction progress callback for an already parsed `LlamaModel`.
  It delegates directly to the original construction method; phase labels
  and fractional progress retain their existing upstream meaning.
- `LlamaSession::from_model_with_mapped_weights_and_progress` accepts an
  already verified, immutable `Arc<MappedRegion>`. The weight context retains
  the same live view during session construction, graph-reserve retries and
  later runtime-state rebuilding instead of reopening and remapping the file.
  `GgufWeightLayout::load_from_mapped_region` checks its length against the
  parsed GGUF and preserves the existing tensor bounds validation. An explicit
  mapping mismatch returns an error rather than reopening a different view.
  The caller must bind the mapping to the parsed metadata and keep its backing
  bytes immutable; reuse does not add namespace or privileged-writer protection.
- The Windows initial CUDA arena upload uses two local, bounded 64 MiB
  CUDA-pinned staging slots. CPU byte copies can overlap queued H2D transfers
  on the existing stream; a slot's completion event is waited before reuse.
  Completed progress, exact logical destination offsets and tensor bytes
  are preserved. The Unix upload path is unchanged. The owner drains pending
  DMA on success and errors before freeing staging; if both stream and device
  drains fail, it retains the bounded allocation until CUDA teardown.
  Allocation, CPU staging, enqueue, completion wait and completed H2D event
  timings are emitted as native diagnostics. These intervals overlap and
  are not independent additive costs or a cold-start performance claim.
  CPU staging timing and byte counts distinguish the read-only weights from
  the dirty prefix. The process-scoped experiment
  `MAKEPAD_LLAMA_CUDA_UPLOAD_WRITE_COMBINED=1` adds CUDA's write-combined flag
  (4) to these CPU-write/GPU-read staging allocations; absence or `0` keeps
  the original default flag (0). Other values fail rather than select a mode
  implicitly. Real transport never reads back staging contents on the CPU.
  This option makes no performance claim and does not change the default.
  The separate process-scoped `MAKEPAD_LLAMA_CUDA_UPLOAD_COPY_THREADS`
  experiment accepts exactly `1`, `2` or `4`; absence keeps one CPU copy
  worker. Chunks smaller than 1 MiB always copy sequentially. Larger chunks
  use disjoint borrowed source and destination slices, with every started
  worker joined before DMA enqueue or an error return. Invalid values and
  non-UTF-8 values fail. This experiment makes no performance claim and does
  not change the one-worker default.

Vision-specific local changes:

- Explicit CUDA-only vision construction checks the same device ordinal as the
  language owner, and limits graph residency to one image grid. Text and Metal
  construction retain their existing loaders.
- The pinned projector contains BF16 tensors despite its `f16.gguf` filename.
  CUDA vision preparation expands BF16 weights exactly to FP32 in a final arena
  using a bounded 1 MiB input buffer. Source bytes and tensor dimensions/offsets
  are preserved. BF16-origin vision disables FP16 GEMM and uses CUDA FP32 GEMM;
  this is not CPU inference or a language-weight conversion.
- Image embedding prefill accepts cancellation checks around each existing GPU
  batch. Spatial RoPE retains the upstream section-major layout and whole-grid
  chunk offsets. Hand-derived pixel/patch and spatial-position fixtures cover
  this behaviour. Full independent numerical embedding parity is not claimed.

Language model interpretation and numerical operations are unchanged. CUDA kernels remain in the pinned upstream CUDA crate; Metal and
Unix upload execution retain their original paths. The Windows change affects
initial byte transport and its bounded staging ownership; the explicit mapped
session API also preserves the caller's existing mapping lifetime. These local
changes make no startup-time or numerical-parity claim before qualification.

Cargo dependency activation and validation are managed by the service
workspace. No upstream checkout is modified by this source copy.

Continuous-prefill local addition:

- `LlamaSession::prefill_slots` packs equal full chunks of real sequence-major
  tokens, with separate KV regions, recurrent rows and RoPE positions. Partial
  tails keep the prior solo path, and one final logit row is returned per slot.
- Activation reservation is bounded by configured chunk size times resident
  slot count. Empty-cache compaction retains the configured growth limits.
- CUDA multi-row recurrent writes preserve dynamic row indices rather than
  replacing them with an identity memcpy. This fixes lane-order state aliasing.
- Packed CUDA prefill reuses dequantized weight slabs while retaining each
  request's solo GEMM width and attention KV window. Changed attention-window
  pointers invalidate captured graphs. Existing single-sequence execution and
  CUDA kernel source remain unchanged.
- Model-free layout and row-copy regression tests pass. Existing Qwen3.8-27B
  Q4_K_M/RTX 4090 qualification at 16-token prefill passes exact GPU numeric
  comparison, label/state isolation, cancellation/disconnection, mixed generation
  and independent PowerShell CLI calls. Detailed local qualification receipts
  live under the temporary `teamy-decision-batching-2378167409864b8da88d0eb42f859fa2/followup`
  directory; broader model/backend numerical parity is not claimed.

Intermediate decision-prefill addition:

- Separate session graph keys and explicit output policies permit intermediate
  text scoring chunks to omit CUDA output computation/readback. Retained graph
  roots include recurrent state updates, attention KV writes via their cache
  views, and any MTP hidden carry. Original input leaves remain available to
  layout upload/validation; per-sequence math widths are preserved.
- Final chunks keep the existing full output path. Reading outputs from a
  state-only CUDA graph fails closed. Metal keeps its existing computation.
- Optional `TEAMY_GGUF_HOST_SPLIT` diagnostics enable CUDA events before runtime
  construction. No CUDA kernel sources or model weights are changed.
- Local 100-process even/odd scores match the saved 16-token baseline exactly;
  experimental larger chunks failed the numerical gate and were rejected.
  Receipts are in `teamy-parity-optimization-20261009` under the local Temp folder.

Stage attribution addition:

- Optional `TEAMY_GGUF_KERNEL_PROFILE` records per-node CUDA event spans and
  dequantization/activation-cast/cuBLAS substeps. It is disabled by default.
  Captured timing records use external event nodes, so elapsed-time queries
  operate on executed records rather than capture dependency markers. Events
  are allocated before capture and retained until the graph is destroyed.
- Instrumented spans include event overhead and must not be used as production
  throughput measurements. Inclusive node spans and their substeps overlap.
- CUDA arithmetic and request matrix widths are unchanged by this diagnostic.
  Stage attribution and rejected optimization receipts are under
  `teamy-perf-attribution-20261009` in the local Temp directory.
