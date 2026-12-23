# VegaML research and first-principles decision heads

**Plan status:** Research complete; implementation proposed, not started  
**Primary implementation root:** `G:\Programming\Repos\teamy-llm-service`  
**Last updated:** 2026-10-10  
**Scope:** Static source review, an isolated source clone, and this document. No compilation, package installation, model acquisition, inference, training, daemon operation, commit, push, Azure or Kubernetes change. SFM owns concurrent heavy compute.

## Recommendation

Adopt the separation between expensive frozen perception, inexpensive decision readouts, and independently evaluated uncertainty. First build an offline evaluation/calibration layer around teamy-llm's existing ordered logits. Introduce pooled hidden features only as an explicit new backend capability, then compare logistic, bilinear and small-MLP readouts. Treat the learned dynamics head as an experiment that must earn its extra complexity.

VegaML contains a real trainable latent dynamics model, not merely a prompt wrapper. Its source does not establish that the physics formulation outperforms simpler heads, that all reported probabilities are calibrated for arbitrary tasks, or that its headline benchmark results are reproducible from this repository. Preserve teamy-llm's current **uncalibrated normalized score** terminology until task-specific validation supports stronger wording.

## Sources, identity and safe acquisition

- Upstream: [NandhaKishorM/vegaml](https://github.com/NandhaKishorM/vegaml).
- Reviewed commit: [`01d2850408084034e27174621c19e01f0f0b9e92`](https://github.com/NandhaKishorM/vegaml/tree/01d2850408084034e27174621c19e01f0f0b9e92), package version **0.6.1**, commit subject `0.6.1: cite the prior work this resembles`.
- License: [Apache License 2.0](https://github.com/NandhaKishorM/vegaml/blob/01d2850408084034e27174621c19e01f0f0b9e92/LICENSE), copyright 2026 Nandakishor M. This identifies the source license; it does not establish the licenses of separately hosted backbone weights, checkpoints or datasets. Verify those separately before acquisition or redistribution.
- Requested social source: [X post](https://x.com/Nandakishorm1/status/2108836195639984284?s=20). Direct web retrieval failed in this execution environment. This review does not invent, transcribe or independently verify its contents; the technical evidence below comes from the pinned repository.
- Local source clone: `G:\Programming\Repos\vegaml`, detached at the reviewed commit. GitHub metadata reported default branch `main`, repository size 1,978 KiB, public Apache-2.0 metadata and not archived.
- Local target repository HEAD at review: `6aaae2cfc36dd0f27f5a5f48aea578d49ea2c32a`. The working tree has extensive concurrent modifications and untracked decision/CLI/runtime work. Local API observations refer to those working files, not exclusively that HEAD.

G: had approximately 208 GiB free before cloning. The clone used HTTPS, depth one, one branch, no tags, no checkout initially, an empty template, disabled hooks, disabled credential helpers, disabled submodule recursion, and disabled file/ext transports. System/global Git config was bypassed for acquisition. Global configuration contained LFS filters and Git Credential Manager; neither was used for checkout. No URL rewrites, custom hooks path or custom template setting appeared in the initial configuration-risk query. No relevant `GIT_CONFIG*`, template, SSH, proxy or LFS environment variable names appeared.

The complete tracked tree was inspected before checkout: 28 entries, no `.gitmodules`, `.gitattributes`, gitlinks, symlinks, model weights or unsafe traversal paths. There is an executable `.githooks/pre-push`; it was treated as data and never enabled. The pack is 572,692 bytes. Normal source checkout then used disabled LFS filters and hooks; the clone remains clean. Its local hooks path points to an empty temporary directory and submodule recursion remains disabled. No unfamiliar source, setup script, notebook or hook was run. No pruning was performed.

No applicable `AGENTS.md` or `.agents/skills` was found in teamy-llm-service or its checked G: ancestors/documentation directories. Existing `docs/plans` documents provide the status/evidence convention used here. Private Codex session files were not read. Only this new plan document is added to teamy-llm-service; existing production sources and plans are preserved.

## Architecture verified from source

References in this section are to the pinned [shared implementation](https://github.com/NandhaKishorM/vegaml/blob/01d2850408084034e27174621c19e01f0f0b9e92/vegaml/_common.py), [engine API](https://github.com/NandhaKishorM/vegaml/blob/01d2850408084034e27174621c19e01f0f0b9e92/vegaml/_api.py), and [public wrapper](https://github.com/NandhaKishorM/vegaml/blob/01d2850408084034e27174621c19e01f0f0b9e92/vegaml/__init__.py).

1. **Frozen perception.** `Perception` loads a causal Transformers model, freezes parameters and sets evaluation mode. Hooks capture selected decoder-layer outputs and raise `StopForward` at the deepest requested layer. This skips subsequent layer execution and the LM head, but the full backbone is loaded first; it does not imply those later weights cease occupying memory. Layer indices and dimensions come from external checkpoint configuration.
2. **One formatted sequence per question.** `build_prompt` constructs observation, measurement, candidate outcomes and a final marker. With ordinary causal state-first reading, the state span is question-independent; question/option/final-token features already include preceding context. A configurable short-state query-first prefix changes that property. State, question and final-token slots are pooled per feature layer; option means are captured per option layer. This is not five universal independent vectors: the number depends on layers and candidates, and option order can affect contextual features.
3. **Learned projection and normalization.** Stored means/standard deviations normalize features. Learned scalar layer mixtures produce the three slots and candidate vectors. MLPs map state to a world latent, question to a probe, and the final token to an impulse. `WorldDynamics` is a gated residual MLP producing a next-latent feature; that name alone does not demonstrate real-world forecasting.
4. **Candidate-conditioned landscape.** MLPs create candidate centers `c_k`, bounded log-depths and positive widths `sigma_k`. An ordinal rail constrains score centers. Latent/world dimensions and step counts are configuration parameters; the README advertises a 64-dimensional decision space and approximately 14.3M/30.9M engine parameters for its two sizes. No checkpoint was downloaded to verify those concrete configurations or counts.
5. **Explicit recurrence.** A harmonic confinement term and Gaussian wells define `U(z) = kappa*||z||²/2 - sum_k a_k*exp(-||z-c_k||²/(2*sigma_k²))`. Its analytic gradient drives damped symplectic-Euler-like updates, supplemented by soft force limiting, a learned diagonal state-space memory force, input-dependent step size and friction. This is a discriminative learned recurrence in an abstract latent space, not a physical simulation of the input world or a proof of probabilistic validity. Arithmetic cost is bounded by configured steps and scales with batch, candidates and latent width; it is not constant across all requests.
6. **Readout and diagnostics.** Candidate logits are negative well energies: `-E_k`, where `E_k = ||z-c_k||²/(2*sigma_k²) - log(a_k)`. The intended final readout uses the settled position. Residual kinetic energy, nearest-well distance, steps used and option count feed temperature calibration. A far-from-well flag is a heuristic unless separately validated as an out-of-distribution detector.
7. **Optional attention and adapters.** `MemoryReader` uses multi-head softmax attention over ordered chunk summaries. Thus the README's broad claim of no attention anywhere in the engine does not describe configurations with this reader. Low-rank adapters target seven engine linear projections, not backbone layers; learned gates can contribute multiple adapters continuously. Calibration selects the largest gate above a threshold, rather than representing every possible mixture explicitly.

The advertised engine path and **TTT** path are different. [`ttt.py`](https://github.com/NandhaKishorM/vegaml/blob/01d2850408084034e27174621c19e01f0f0b9e92/vegaml/ttt.py) fits normalization, PCA and a multinomial logistic classifier from labeled examples for a fixed question/label space. It does not update the frozen language model or train from an unlabeled test request. Six examples are the wrapper's minimum, not evidence of reliable accuracy; default five-fold validation returns unknown below ten examples. Cross-validation refits the preprocessing within each fold, but accuracy alone does not establish calibrated probabilities or beat an imbalanced majority baseline.

`features()` returns flattened state/question/final-token features; it discards option-feature output and does not request memory chunks. `mode="both"` first runs the engine and then invokes feature extraction again for each TTT question. It does not reuse one shared extraction for both readouts. Published engine comparisons therefore do not validate the separate fitted TTT head.

The README acknowledges resemblance to [CWMI](https://arxiv.org/abs/2507.19855). The useful architectural idea is frozen perception plus a trained downstream module. Vega's candidate-defined wells and abstract latent variables are not evidence that CWMI's physical-reasoning results transfer to generic decisions.

## Prefix reuse, feature caching and input length

`Perception.pooled` groups long requests by the exact prefix bytes through the end of their state span and its length (`_common.py:359–400`). The default prefix threshold is 4,096, but the comparison uses the prefix end position, including framing. Each group computes prefix activations and a Transformers `DynamicCache` once; each suffix runs sequentially from a deep copy of that cache (`460–485`). Short requests run as a padded batch. Reuse is local to one pooled call: this is not a persistent cross-request feature cache. It still pays for every question suffix, cache copying and retained KV/recurrent state. Different truncation budgets or query-first prefixes can prevent questions about the same original state from sharing a prefix.

Chunk summaries are contiguous equal-sized partitions of the **retained** state span, pooled at the deepest feature layer. Their count is bounded by configured `memory_chunks`, with approximately one chunk per configured token interval before reaching that cap. The reader cannot recover evidence removed before model execution. It is a lossy compression, not retention of every detail in a long document.

**Verified README/code mismatch:** the [README](https://github.com/NandhaKishorM/vegaml/blob/01d2850408084034e27174621c19e01f0f0b9e92/README.md) promises refusal of inputs that do not fit. `build_prompt:152–167` instead caps the question/instruction segment (default 256 tokens), each formatted option (default 32; API uses checkpoint configuration), shrinks fixed sections again under pressure, and slices the state to the remaining room. State truncation is from the right by default or from the left when explicitly requested. The public text path contains no corresponding preflight rejection or truncation receipt. Its `n_tokens` counts retained prompts across questions/views, not original input length or unique cached work. A configured 73,728-token limit does not establish training coverage or accuracy at that length.

For our feature path, count original and retained tokens for state, question, options and expanded image positions separately. Require explicit policy for truncation/rollover and include that policy in artifact identity. A calibrated path should reject inputs outside its qualified profile or mark uncertainty unavailable, rather than silently applying a calibration artifact to changed content. This is additive to current non-strict generation behavior; it does not authorize changing that behavior here.

## Calibration, conformal sets and abstention

The upstream statistical machinery is implemented, but its existence is not a deployment guarantee:

- `fit_thermal` minimizes held-out NLL using a per-question-type intercept and four diagnostic coefficients. Temperature is clipped to `[0.2,20]`; types with fewer than 30 fitting rows retain unit temperature. `use_phys=false` already supplies the simpler scalar-temperature baseline. Diagnostic coefficients are not constrained to make hotter motion imply hotter temperature.
- `conformal_thresholds` uses label-conditional nonconformity `1-p(y)` and type-grouped quantiles; groups below 30 rows have no threshold. Public inference adds the argmax to its threshold set, which can enlarge the set. Missing thresholds return no set. `alpha` selects a stored table key; it does not fit arbitrary new risk levels on demand.
- Confidence-floor abstention and far-from-well detection are separate decisions. Adapter metadata produced by the fine-tuning script stores temperature and conformal values but no abstain/unbound thresholds. The loader defaults these to an empty floor table and infinity, so those adapter routes do not acquire useful abstention/OOD behavior from that metadata alone.

Start with `p_T = softmax(logits/T)`, fit positive scalar `T` on held-out labels, and compare NLL/Brier/reliability before claiming calibrated probabilities. Temperature scaling is a practical baseline, not a guarantee for a new task. See [Guo et al.](https://proceedings.mlr.press/v70/guo17a.html).

For split-conformal LAC, freeze the complete scoring/calibration path first. On independent calibration rows, compute `s_i=1-p(y_i)` and rank `r=ceil((n+1)*(1-alpha))`; use the `r`th ordered score, or infinity when `r>n`. Return `{k:1-p(k)<=qhat}`. The coverage statement is marginal under exchangeability of calibration and future examples, not per-answer correctness or error among accepted predictions. It requires the true answer to be representable in the supplied label space. Task or modality shift, changed options/prompts/quantization/routing, and correlated repeated examples need separate qualification. See [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511).

Use distinct data roles: **head training → model/hyperparameter selection → temperature fitting → conformal calibration → locked final evaluation**. Group by source document/entity and time as appropriate to prevent related records crossing splits. Fit preprocessing only inside training folds. If data is scarce, report that limitation; ordinary accuracy cross-validation is not a replacement for a justified conformal procedure.

Abstention needs its own accepted-error versus acceptance-rate evaluation. A singleton prediction set does not guarantee that accepted answers have error below `alpha`. If formal selective-risk control is required, choose a procedure and an independent policy-validation protocol that actually supports that claim. Otherwise label the threshold as an empirically evaluated policy and report uncertainty intervals. Temperature and conformal calibration do not automatically transfer between tasks, image/text routes or new candidate inventories.

## Important static correctness and reproducibility limits

These findings are verified control-flow observations. Their incidence with real weights was **not** reproduced; no unfamiliar code or model was executed.

| Finding | Evidence at the pinned commit | Consequence for our design |
| --- | --- | --- |
| Early stopping can leave initial logits with final diagnostics | `_common.py:775–808` initializes trajectory logits at `z0`, appends only when `return_traj` or the last scheduled step, then can break early. `_api.py:171` passes `return_traj=false` and default `halt=true`. If all particles settle before the last step, the returned logits remain initial. | Always compute the final readout after the loop; test forced early settlement, full budget, mixed settled batches, and batch composition independence. |
| Adapter gate supervision bypasses learned gates | `vega_finetune.py:238` forces mode `on`; `_set_gates:818–823` returns constant ones in that mode. Gate BCE at training lines 285–293 consumes these constants, while metadata line 343 says `gate_trained=true`. | Static graph has no gate-network contribution through that supervision path. Test nonzero gate gradients and out-of-task rejection before considering auto routing. |
| Temperature and conformal fitting reuse validation labels | `vega_finetune.py:324–331` fits temperature and computes conformal quantiles on the same rows. | Standard independent split-conformal justification is not established by that procedure. Use separate splits. |
| Evaluation differs from deployment | Training/calibration use `engine_logits(...halt=false)`; evaluation lines 377/398 use `halt=false`, adapter `on`; public API defaults to `halt=true`, adapter `auto`. | Evaluate the exact production route, stopping mode and adapter mixture. |
| Multiview uncertainty is reused | `_api.py:201–224` averages per-view probabilities but selects calibration/set/abstention metadata and physics from the first view. | Refit and evaluate the complete averaging function; first-view metadata cannot certify the ensemble. |
| Image implementation has packaging and contract gaps | `_vision.py:121` imports `vega_common`, absent from the tracked tree/package list. Image output omits conformal sets, abstain/unbound/step fields; labels are handled as choice or boolean, with no proper score branch. Image-token expansion occurs after prompt length construction without a post-expansion capacity check. | Public image functionality is unverified in this review; do not treat text confidence or output-contract claims as image guarantees. Implement our own typed multimodal contracts and capacity checks. |

The fine-tuning notebook/script implements **adapter** extraction, training and evaluation over an existing engine. The repository does not contain the full base-engine trainer, loss recipe, split manifests, benchmark harness or per-item result files for the headline comparisons. Comments describe counterfactual and world-next-state objectives, but architecture/commentary cannot verify how the distributed base weights were trained. The README's reported 96-row laptop smoke run and 48-item evaluation are not a full training result. Source-level tests and CI gates are useful checks, not evidence that these benchmark numbers were reproduced.

## Checkpoints, dependencies and trust boundaries

[`hub.py`](https://github.com/NandhaKishorM/vegaml/blob/01d2850408084034e27174621c19e01f0f0b9e92/vegaml/hub.py) defaults to `nandakishorm/vega-08b-public-intents`, with 4B under `4b/`. Engine download patterns allow config JSON, engine safetensors and adapter JSON/safetensors, plus a root download-counter config. This constrains engine acquisition to data files; no checkpoint code is imported by that path. The loader compares an adapter's optional base-engine SHA-256 and skips incompatible adapters. An absent hash is not rejected; this is not a full provenance manifest.

Backbone acquisition is separate: Transformers tokenizer/model/processor loading can fetch additional artifacts. Calls do not explicitly pin the backbone revision or require `use_safetensors=true`; engine `revision` is not propagated as a backbone revision. No `trust_remote_code=true` appears in the reviewed load calls, but the narrow engine allow-list does not certify all backbone loading behavior. Runtime configuration can select an existing local backbone path. Our design should verify an explicit artifact identity rather than inherit that implicit resolution order.

The Python package requires Torch >=2.4, Transformers >=5.17, safetensors, Hugging Face Hub and NumPy; Pillow is optional for vision. These broad dependency constraints and external checkpoints are not a reproducible environment lock. A native Rust implementation should reuse existing Burn 0.21, safetensors 0.7, SHA-256, Facet, tokenizers and image infrastructure where suitable. Do not embed Python/Torch merely to reproduce the concept. A small CPU implementation can be an offline numerical oracle; production GPU execution must follow the existing runtime policy and the later agreed compute window. No dependency was added here.

Changing backbone, layer capture, quantization, pooling, prompt framing or normalization changes the head's feature distribution. A head trained for Qwen3.5-0.8B features cannot be attached to the current resident 27B quantized Qwen route by name similarity. A new small backbone is also a new resident-weight/memory cost, not a free 57 MB engine. Base-engine adoption requires compatible checkpoint tensors and configuration; first-principles training requires task labels, feature extraction and a defined objective even if upstream inference weights are available.

## Benchmark interpretation

All numbers here are **upstream reports**, not local measurements. The pinned README reports 0.763/0.803 task-adapted typed-decision accuracy for 0.8B/4B on 2,050 decisions, and 22/28 ms per decision. A separate 5,096-item paired Jev 1.13.0 comparison reports median 267 ms on T4 fp16 (280 ms on Apple M fp32) versus a hosted 591 ms. These are different experiments; 22 ms is not a validated substitute for end-to-end 267 ms.

The selected text wins do not establish broad superiority: the README says Jev leads on most other areas, including reranking/reasoning, and its overall calibration-error row is slightly worse for Vega. Neither paired item outputs nor contingency tables are present to reproduce the reported significance test. Hosted versus local latency combines different hardware, network and service behavior. Engine-only parameter size excludes backbone weights, activations, KV/recurrent caches and vision components.

Image comparisons are also qualified: RVL-CDIP-N gives Vega 12 supplied categories, while the referenced trained DiT classifier has 16, and the hosted baseline uses OCR rather than image input. MMMU-Pro compares a 300-item stratified sample with other reported numbers; it is not evidence of a full identical evaluation. Text-trained calibration applied to image features requires new validation. Low ECE alone can coexist with low accuracy or be sensitive to sample size/bins.

Our harness must pin dataset revision, sample IDs, deduplication/grouping, label space, prompts, source/artifact hashes, hardware, precision, quantization, lengths, choice counts, image resolution, batch width, prefill chunking, cache policy and route/stopping settings. Compare item-paired outputs on the same machine where possible. Report process-cold acquisition/load separately from warm resident prefill, feature extraction, head inference, uncertainty postprocessing, queue time and complete wall time. Measure p50/p95, throughput, and peak host/device memory including the backbone. Publish failures and all task groups, not only wins.

## Current teamy-llm seams

| Existing seam | Verified current behavior | Proposed use or required extension |
| --- | --- | --- |
| [Finite-choice core](../../crates/teamy_llm_core/src/finite_choice.rs) | `FiniteChoiceProvider` returns ordered option IDs/logits. `FiniteChoiceResult::from_logits` and validation require unit-temperature softmax consistency. | Reuse the raw result. Add a separate versioned uncertainty companion; do not overwrite `probability` with calibrated values while retaining original logits. |
| [Decision facade](../../crates/teamy_llm_service/src/decision/mod.rs) | `DecideRequest`/`DecideOutput`, typed config, Julia native/ONNX and Qwen routes; config includes context and strict policy. | A later readout selector and artifact reference can extend this boundary after compatibility design. Prefer offline evaluation first. |
| [Qwen decision encoding](../../crates/teamy_llm_service/src/decision/qwen.rs) | One formatted prompt with ordered text/image content in input/options; 2–20 choices mapped to distinct single-token labels A–T. Restricted label logits produce unit-temperature probabilities. | Already sufficient for scalar calibration and label-set experiments. These are next-token label scores, not pooled features or generative certainty. |
| [GGUF score owner](../../crates/teamy_llm_makepad_gguf/src/lib.rs) | `score_parts` submits scoring through resident weights/slots and returns label logits/token audit/timing. | Reuse residency and request lifecycle. A pooled-feature command/result would be new; hidden states are not exposed by this API. |
| [Decision microbatching](../../crates/teamy_llm_makepad_gguf/src/decision_batch.rs) | Batches eligible text-only decision prefill with equal full-size chunks; partial tails/images/replay take existing paths. Preserves request identity/cancellation. | Batch completed small-head tensors independently. Feature collection must preserve chunk boundaries and numerical behavior; shared weights or batched requests do not imply shared-prefix computation. |
| [Vendored session](../../vendor/makepad-ai-llm/src/session.rs) and Burn text backend | Session prefill exposes final logits or state-only execution; internal hidden tensors exist in implementation, not a stable pooled-feature contract. | Add opt-in selected-layer captures and incremental span reduction. Snapshot/fork must preserve attention KV, recurrent state, positions and model identity. Do not assume an existing copy-on-write prefix facility. |

The README contains historical descriptions alongside newer code. This assessment follows the current working decision/Qwen modules and batching source. Existing multimodal decision support is useful infrastructure, not proof that a trained multimodal head or multimodal calibration exists.

## First-principles Rust design

These are proposed interfaces, **not available APIs**:

```text
Validated decision input
  -> current ordered logits OR FeatureProvider.extract(FeatureRequest)
  -> Readout.predict(FeatureBundle, ordered options)
  -> raw FiniteChoiceResult
  -> optional UncertaintyEvaluator.apply(raw logits, compatible artifact)
  -> versioned companion: calibrated values, set, policy decision, provenance
```

`FeatureRequest` should specify capture layers, hidden-state location (before/after normalization), tokenizer/prompt schema, state/question/option spans, final position, chunk summary policy, modality and explicit capacity policy. `FeatureBundle` should retain typed shape/masks and ordered option IDs. Pool on the device with FP32 accumulators and sum/count reductions across prefill chunks; return only required vectors, not `[layers,tokens,width]` activations. Never include padding or discarded tokens. Keep text, image-expanded positions and M-RoPE mapping explicit.

Candidate-specific features depend on earlier candidates in a causal sequence. Test option permutations, duplicate descriptions, label-token bias and long candidate tails. A fixed-label logistic head binds to a specific task schema; arbitrary new option sets need a candidate-conditioned head, such as `score_k = h_context^T W h_option_k + b`, or a shared small MLP over context/option interactions. Separate per-option encoding is another baseline with a different inference cost. Train with hard-negative options and variable counts only when those match the intended deployment.

A reusable prefix requires identical token/position/modality prefixes and model state. A question-first feature cannot be reused across different questions. Distinguish a prefix-state cache from a completed feature cache: the former resumes the backbone; the latter bypasses it only for identical qualified feature requests. Cache keys include model/weights, tokenizer, prompt, layers, pooling, precision, image/projector/preprocessing identity, truncation and option order. Set byte/count limits, eviction, cancellation and memory-pressure behavior. Do not persist user content/features by default; digest keys are not confidentiality protection.

Boolean output can map false/true options; an ordinal score can expose argmax and expected level over a declared ordered rubric. Neither becomes calibrated merely through typing. Unknown-answer policy must be explicit: supply an `other` option when the task requires one, and evaluate its semantics; a confident choice among incomplete options cannot detect missing truth reliably.

For multimodal features, reuse typed acquired image bytes and verified projector flow. Add captures after positioned projected image tokens enter the decoder, not just an unrelated vision embedding. Qualify images in input and candidate choices, image ordering, expansion counts and preprocessing variants. Fit/train/evaluate/calibrate that exact modality path separately. Keep image feature batching exploratory until the owner supports it with parity and memory evidence.

Use data-only, versioned artifacts: a schema-checked JSON manifest plus safetensors readout tensors. The manifest must bind model and tokenizer hashes/revisions, captured layers/shapes, normalization/PCA, prompt/rubric/label-order digest, head architecture and training code revision, split/sample digests, seed, precision/quantization/kernel/prefill profile, modality/projector/resolution, routing/stopping/views, calibration sample count/method/temperature, conformal alpha/group/rank/threshold and abstention policy/evaluation. Calibration identity must include the head digest. Reject incompatible or incomplete artifacts; absent evidence means uncertainty unavailable, not a fabricated default confidence. Record numeric tolerances for batch/cache parity and retrain/recalibrate if changes exceed them.

## Prioritized implementation and evaluation plan

Use `[ ]` not started, `[~]` active, `[x]` supported by evidence and `[!]` blocked. This plan authorizes no implementation or compute beyond the completed research/documentation scope.

### Immediate, isolated work for the next implementation task

- [x] Pin source, license, clone safety and current local seams. Evidence above; all review is static.
- [x] Document truncation/calibration/benchmark limitations without changing production score terminology.
- [ ] **P0: Offline score evidence.** Define a versioned row format around existing `DecideOutput`: item/group IDs, truth, ordered raw logits, complete prompt/artifact identity, original/retained length and route. Keep this outside the daemon. Select one real fixed-label task and pre-register split/policy/metrics. Collection involving models waits for a separate compute window.
- [ ] **P1: Calibration and policy.** Implement bounded f64 max-shifted softmax, scalar-temperature fitting, exact conformal rank handling and an uncertainty companion in an isolated Rust module/tool. Separate fitting/calibration/test data; maintain raw-result validation. Report accuracy, NLL, Brier, binning-specified reliability/ECE, coverage with intervals, set sizes, acceptance and accepted error. Synthetic arithmetic tests need no model/GPU.
- [ ] **P1 acceptance.** No probability claim without independent evidence on the exact task/profile. No conformal claim when exchangeability or complete labels are unjustified. Incompatibility must fail explicitly; adding calibrated output must not alter existing provider results or CLI percentages by default.

### Exploratory feature/readout work, after coordination

- [ ] **P2: Feature capability.** Implement one selected-layer/span-pooling path behind opt-in capability reporting, reusing resident weights. Verify shapes, preprocessing, solo/batch/chunk/cache parity and cancellation with synthetic fixtures before any model-backed validation. Qualify any truncation and image behavior explicitly. No daemon/runtime editing during the concurrent ownership window.
- [ ] **P3: Simpler heads.** Compare majority/class-prior and current restricted-label scoring with (a) fixed-label logistic regression, (b) standardized/PCA logistic regression, (c) candidate-conditioned bilinear scores, and (d) a shared small MLP. Keep backbone layers, data, tuning budget and splits matched. Compare a parameter-matched MLP/residual recurrence as well as the smallest useful head. Preprocessing and hyperparameter selection stay inside training/selection splits.
- [ ] **P4: Dynamics experiment.** Build the potential, analytic force, damped recurrence and optional memory reader from equations in isolated Rust code, then train our own compatible parameters. Check finite-difference gradients, masking, score rails, bounded steps, final-energy readout and early-stop/batch independence. Ablate dynamics versus `z0` readout, thermostat force, foresight, chunk reader, adapters and scalar versus diagnostic temperature. Do not inherit an unverified upstream calibration block.
- [ ] **P5: Acceptance gate.** Pre-register a task-specific minimum useful improvement and latency/memory budget. Accept dynamics only if item-paired held-out results beat both the strongest simple head and a parameter-matched comparator by that margin, with uncertainty intervals, while preserving uncertainty quality and acceptable coverage/set-size/accepted-error tradeoffs. Require improvements across seeds and representative task/length/modality groups, not a single selected dataset. If benefits disappear under ablation or extra parameters explain them, keep the simpler head.
- [ ] **P6: Production integration.** Only after those gates, design an additive provider/readout/artifact selection contract and test local/service/batched/multimodal parity with existing owners. Retain raw scores, explicit calibration profile and unsupported-capability errors. Coordinate compute and runtime ownership before scheduling any heavy evaluation or daemon change.

### Required future evidence

Numerical checks: finite/extreme logits, invalid temperature, exact small-n quantiles, ties, all-masked/variable choices, option-ID order, normalization compatibility, missing classes and empty/multiple sets. Physics checks: derivative parity, zero/full/early step budgets, finite outputs, deterministic repeated inference, and mixed settled batches. Systems checks: capture positions across chunk boundaries, interleaved requests, image expansion/M-RoPE, prefix invalidation, memory admission, cancellation and replay isolation. Statistical checks: full locked-test metrics and failed groups, shift stress tests, accepted-risk intervals, and exact deployment path. Run only appropriate bounded checks when each implementation exists; do not compile or load models for this document.

## Snapshot and remaining blockers

The research and document are complete. Implementation remains proposed. Missing evidence includes the X post's directly retrievable text, a complete upstream base-engine training/evaluation package, pinned independently reviewed external weight/config identities, and local task labels plus held-out data. GPU/model experiments also require coordination with the SFM compute owner. None prevents documenting the design; none is concealed by a benchmark claim.

Working-file SHA-256 observations below identify the local source read during this review. Concurrent edits can change them; they are not a claim that the entire working tree was frozen or compiled.

| Path | SHA-256 |
| --- | --- |
| `crates/teamy_llm_core/src/finite_choice.rs` | `c2300f59da20bfa8d98ee0b7891e6fe672f7eb4c431aed854eecd2c2e14a0abe` |
| `crates/teamy_llm_service/src/decision/mod.rs` | `d183b6c813d5c12684ec35cbb0a169b57d18441cce1140a8e2aeacc08cde2bd6` |
| `crates/teamy_llm_service/src/decision/qwen.rs` | `2b35010bf21661cf1197565c588b7fded0658059dee45815f80d6e2787b59116` |
| `crates/teamy_llm_makepad_gguf/src/decision_batch.rs` | `148b999f906f7b6e79278f47b8da2b6a2280535415467a59d5bf7744393dbfe2` |
| `crates/teamy_llm_makepad_gguf/src/lib.rs` | `adc7c6860e597d8ad399929767b4e29f812a880ac19b98ea5932c9b6468e21ad` |
| `Cargo.toml` | `e6c222efeddb4f7db712f0b4f1d6a86e2a790a72504849b809cae097233645d9` |

## Related decision-model work

The [Clef review](clef-research.md) examines Cloudflare's released joint decision head, multimodal artifacts and serving boundaries at pinned revisions. The [workflow benchmark plan](decision-model-benchmark.md) specifies code flagging, Discord/SFM support routing and screenshot/SFML comparisons, score provenance, separate calibration roles, timing/memory boundaries and staged adoption gates. Both are documentation only; they do not authorize model execution or change the current runtime ownership.
The benchmark now includes [deterministic primality and grammar-conditioned SFM syntax diagnostics](decision-model-benchmark.md#deterministic-oracle-diagnostic-suites), with offline exact gold, independent split groups and [shared-grammar prefix timing controls](decision-model-benchmark.md#shared-prefix-timing-controls). These diagnostic tasks supplement the real workflow holdouts; no oracle or model execution has occurred.