# Clef research and local compatibility

**Status:** Static research complete; integration and measurement proposed  
**Updated:** 2026-10-10  
**Related:** [VegaML design](vegaml-research-and-decision-heads.md) · [Decision benchmark plan](decision-model-benchmark.md)

Prioritize **Clef-flash** as an optional future comparison for text/image decisions. It is a 9B released decision model, whereas adopting its head on our current model is a separate training experiment. Clef's joint-head architecture is useful prior art; its advertised hosted speed improvements are not a drop-in optimization for our current Qwen runtime.

## Official artifacts and reviewed pins

Cloudflare's [9 October announcement](https://blog.cloudflare.com/clef-faster-cheaper-multimodal/) links the official [Clef collection](https://huggingface.co/collections/Cloudflare/clef) and Omni release. It reports serving-layer improvements rather than new Clef weights, a reduction of hosted Flash context to 24k, retained 64k hosted Clef context, and new Omni audio/video support. Flash's reported input-token price fell from $0.09 to $0.038 per million; these are announcement-time service terms, not local inference cost. Hosted latency and context limits must be distinguished from released model/configuration limits.

| Release | Exact reviewed Hugging Face commit | Released backbone / head input width | License |
| --- | --- | --- | --- |
| Clef | [`0b331204bb13fbd2ca93a64df1956f5b55478ce5`](https://huggingface.co/Cloudflare/clef/commit/0b331204bb13fbd2ca93a64df1956f5b55478ce5) | Qwen3.8-27B; 5,120 | Apache-2.0 |
| Clef-flash | [`8b2e5fd17c09fd49bc2880b805d5323ec7ff4ff3`](https://huggingface.co/Cloudflare/clef-flash/commit/8b2e5fd17c09fd49bc2880b805d5323ec7ff4ff3) | Qwen3.5-9B; 4,096 | Apache-2.0 |
| Clef-omni | [`0db1cd2607d76a7bdb2a382f659e7b313079f84b`](https://huggingface.co/Cloudflare/clef-omni/commit/0db1cd2607d76a7bdb2a382f659e7b313079f84b) | Qwen3-Omni-30B-A3B-Instruct thinker; 2,048 | Apache-2.0 |

These are **model repositories**, containing inference Python, processor/tokenizer/configuration, backbone safetensors and joint-head safetensors. They are not a standalone Rust library or a complete reproducible training repository. The supplied `LICENSE` in each is Apache 2.0. This source review did not acquire or hash actual weight contents. Future artifacts must retain their exact repository revision and verify every required file before loading. Dataset redistribution rights are separate.

No match was found by `zoxide query clef`, a bounded inspection of `G:\Programming\Repos`, or the target repository's docs/manifests. Sparse source clones were therefore created at `G:\Programming\Repos\clef`, `clef-flash` and `clef-omni`. Each is shallow, detached at its pin, clean and has ten selected source/metadata files. There are no safetensors or tokenizer payloads in their worktrees. Hooks/credentials, global/system Git config, LFS filters, submodule recursion and file/ext transports were disabled for acquisition. Full trees and `.gitattributes` were inspected; no gitlinks, symlinks, hooks or submodule definitions appeared. Ordinary metadata sizes were bounded before acquisition; Omni's 2.7 MB tensor index was inspected by metadata and excluded from checkout. Git packs/indexes total under 100 KB across all three clones.

An initial missing `.git/info` directory caused Clef/Flash checkout to include 13/5 small LFS pointer files. Each was verified as an LFS pointer, not weight data; sparse rules were corrected and those tracked pointer files were excluded. No LFS/Xet transfer or model execution occurred. G: remained about 208 GiB free. No automatic pruning, installations, compilation, inference, hosted requests, training, daemon actions, commits/pushes or infrastructure changes were performed.

## What the inference code actually does

Primary implementation: [Clef reference source at the pin](https://huggingface.co/Cloudflare/clef/blob/0b331204bb13fbd2ca93a64df1956f5b55478ce5/joint_schema_model.py). Clef and Flash inference Python have identical SHA-256 `0e304cf7c6500e8bb59bef7e2afd2c6373f82596dfb3b57d1aa93c175e2dc3a3`; different configurations/weights still make them different models.

- A record contains `state`, a mapping of typed `questions`, and optional state media. State JSON is rendered with sorted keys. Choice criteria sort by string option ID; ordinal criteria retain list order; `noul` encodes true then false. Question-map order is retained. The encoder builds one complete chat-framed state/schema sequence with spans identifying instructions and options.
- The backbone produces **final hidden states for every retained token**, without autoregressive decode or KV reuse (`ClefModel.forward:468–491`, `use_cache=false`). It also supplies output-embedding rows for option-token lexical features; hidden-state pooling alone is not the entire input contract.
- `JointSchemaHead` projects normalized token memory, means over question/option spans, option lexical means and the final global vector. Candidate queries cross-attend to token memory through two routing layers. Four Transformer decoder layers let field representations interact and attend to memory. Per-option logits combine a lexical cosine prior with a learned joint cosine/residual score. All three release configs use width 1,024, 16 heads and feedforward width 4,096.
- Each field's logits receive their own softmax. In the reference response, `choice` returns argmax, `score` is the expected ordinal index, and `noul` is `P(true)`. It does not sample or parse generated answers. Joint fields can affect each other's results; one record with twelve questions is not twelve statistically independent evaluations.
- `encode_record` defaults to 16,384 tokens, first caps state if requested and then slices it to the remaining budget. Oversized fixed schema/media framing is rejected. More fields/options can remove more state. Token capacity, pretrained positional capacity and qualified task accuracy are distinct. Expanded images count toward the retained input budget.

The release is post-trained from a Qwen backbone and distributes a merged backbone plus trained head. It is not equivalent to VegaML's frozen-reader/dynamics design or its per-task PCA/logistic fit. The release files establish self-hostable inference artifacts, but not full training data, loss/optimizer schedule, contamination controls or a complete from-scratch reproduction. Head architecture code is insufficient to recover those learned parameters. A first-principles joint head on our frozen features needs our own training and evaluation.

## Scores, calibration and serving boundaries

Reference `systemone_answer:523–542` reports top softmax probability as choice/score `confidence` and rounds response values to four decimals. These are normalized model scores; the reference source does not provide fitted temperature, conformal sets or a validated abstention policy. Preserve full-precision logits before response rounding for future calibration.

The [pinned SGLang integration](https://github.com/sgl-project/sglang/commit/bd2d73daa5afda6bcad8d479a834f2e70bbe9569) is Apache-2.0. Its [SystemOne adapter](https://github.com/sgl-project/sglang/blob/bd2d73daa5afda6bcad8d479a834f2e70bbe9569/python/sglang/srt/entrypoints/systemone/serving.py) uses different formulas:

| Reported quantity | Meaning |
| --- | --- |
| Reference choice/score confidence | `max(p)` |
| SGLang choice confidence | `clip((K*max(p)-1)/(K-1),0,1)` for `K>1` |
| SGLang ordinal confidence | `max(0,1-spread/uniform_spread)`, where spread is expected distance from the argmax level |
| Boolean/noul | `P(true)`; it is not top-class confidence when false is favored |

Consequently the same probability vector can have different confidence fields. Calibrate raw per-field logits for each exact deployment path; do not share thresholds merely because APIs are compatible. Adoption must compare probabilities, not only top choices.

The [SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Cloudflare/clef) documents Clef/Flash serving with the complete-token head, 16,384-token reference limit, tensor/pipeline parallelism one, and disabled radix cache, chunked prefill and CUDA graphs. Its suggested wheel is nightly `0.5.22.dev20261009+g37ae292e6f`; this review does not call stable 0.5.22 released. Omni's **pinned authored model card** says SGLang is coming soon; generic Hub auto-generated launch widgets do not prove the custom head works there. Reference Omni supports images/audio/video and uses the thinker/encoders; included speech-output weights are unused. Its card reports about 64 GB BF16 backbone memory. Active MoE parameter count is not total storage/residency.

Cloudflare Workers AI/AI Gateway and its RL fine-tuning platform are hosted services; a downloadable model does not reproduce their infrastructure, latency, pricing or training service. No hosted endpoint was called here. The reference model-card usage imports Python from a downloaded snapshot; that code was only read, never imported. A future Rust provider should load verified data through a schema/tensor loader instead of executing remote checkpoint code.

## Fit with current teamy-llm

Current [finite-choice contract](../../crates/teamy_llm_core/src/finite_choice.rs) already preserves ordered IDs/raw logits and validates unit-temperature softmax; [Qwen decisions](../../crates/teamy_llm_service/src/decision/qwen.rs) use one question with 2–20 single-token labels and ordered image content. Neither exposes a Clef-compatible full-token hidden-state/output-embedding contract. Current model-name similarity does not establish Clef weight or head compatibility, especially after quantization.

Clef's source receives state-level media separately, rather than our arbitrary ordered media in input and individual options. Map those capabilities explicitly. Julia remains text-only. Our current typed content/projector path has no audio/video decision contract; Omni would require new acquisition/decoding, bounds, position accounting and protocol work. It is outside the initial benchmark.

Suggested integration stages: existing raw-score benchmark first; optional Flash reference comparison after artifact/compute qualification; opt-in final-state/span/lexical feature capability; simple bilinear/MLP heads; then an independently trained joint-attention head. Full-token memory projection changes activation storage and streaming requirements, and output embedding rows need an exact, qualified quantized lookup path. Do not assume existing continuous text microbatching or prefix caches support this head unchanged. Every head/router/quantization/prompt change needs separate calibration and uncertainty evaluation as detailed in the [VegaML plan](vegaml-research-and-decision-heads.md).

## Benchmark claims and reproducibility

Model cards report internal Decision Index **0.2.1** results; no local result is claimed. The public [suite at `9eb2dbe2a358004c8782c66e40a83ac07b953fec`](https://github.com/apolinario/decision-index/blob/9eb2dbe2a358004c8782c66e40a83ac07b953fec/docs/suite.md) documents later 0.3 replacing GSM8K options that leaked answer structure and retiring ForecastBench; 0.2.1 had already removed home-appliance duplicate/dev overlaps. Do not mix editions or claim that a public text-only kit reproduces private leaderboard/workflow components. Preserve dataset-specific license/redistribution limits.

Treat published H200 reference/SGLang, hosted Cloudflare, and local quantized measurements as separate experiments. Hardware, precision, input length, question count, batching, retained content and cold/warm boundaries differ. There is no universal speed/quality winner established for code flagging, Discord/SFM support or screenshots. The next artifact is our own [staged benchmark design](decision-model-benchmark.md), not a larger download or a new all-purpose harness.

The benchmark now includes [deterministic primality and grammar-conditioned SFM syntax diagnostics](decision-model-benchmark.md#deterministic-oracle-diagnostic-suites), with offline exact gold, independent split groups and [shared-grammar prefix timing controls](decision-model-benchmark.md#shared-prefix-timing-controls). These diagnostic tasks supplement the real workflow holdouts; no oracle or model execution has occurred.