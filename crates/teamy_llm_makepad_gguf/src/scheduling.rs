//! Continuous admission and multi-sequence decode on one resident weight allocation.
//! Requests own replay histories, RNG, decoder, cancellation and tracing. Cache pressure
//! reduces concurrency before sliding context; resizing retains the immutable CUDA weights.
use crate::multimodal::{PreparedPart, VisionOwner};
use crate::{
    Command, GenerateJob, GenerationPrompt, GgufGenerationReport, GgufMemoryReport,
    GgufScoreReport, Reply, check, format_memory_bytes, makepad_error,
};
use eyre::{Result, ensure, eyre};
use makepad_ai_llm::{
    LlamaSamplerState, LlamaSamplingParams, LlamaSession, LlamaTextDecoder, SlotTable,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::mpsc;
use std::time::{Duration, Instant};
#[path = "decision_batch.rs"]
mod decision_batch;

// Bound a 100-process decision burst while retaining admission backpressure.
const QUEUE_LIMIT: usize = 128;
const OUTPUT_BUFFER: usize = 16;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Queued,
    Prefill,
    Decode,
    Suspended,
    Finished,
}
struct Request {
    job: GenerateJob,
    started: Instant,
    parts: Vec<PreparedPart>,
    prompt_ids: Vec<usize>,
    image_tokens: usize,
    label_ids: Option<Vec<usize>>,
    phase: Phase,
    lane: Option<usize>,
    part: usize,
    offset: usize,
    replay_offset: usize,
    retained_generated_start: usize,
    replay_until: usize,
    next_token: Option<i32>,
    sampler: LlamaSamplerState,
    decoder: LlamaTextDecoder,
    pending_text: Option<(usize, String)>,
    generated_ids: Vec<usize>,
    generated_text: String,
    outbox: VecDeque<Reply>,
    prefill_ms: f64,
    decode_ms: f64,
    replay_count: usize,
    warned_trained: bool,
}
impl Request {
    fn emit_pending(&mut self, tail: &str) {
        if let Some((id, mut text)) = self.pending_text.take() {
            text.push_str(tail);
            self.outbox.push_back(Reply::Token { id, text });
        }
    }

    fn needs_chunk_logits(&self, end_of_part: bool) -> bool {
        // complete_prefill only reads the terminal logits. Keep mixed media
        // and replay on their existing graph paths.
        end_of_part
            || self.image_tokens != 0
            || self.replay_offset < self.replay_until
            || self
                .parts
                .iter()
                .any(|part| !matches!(part, PreparedPart::Tokens(_)))
    }

    fn next_is_last(&self) -> bool {
        self.job
            .options
            .max_new_tokens
            .is_some_and(|limit| self.generated_ids.len().saturating_add(1) >= limit)
    }

    fn history_len(&self) -> usize {
        self.parts
            .iter()
            .map(part_len)
            .sum::<usize>()
            .saturating_add(
                self.generated_ids
                    .len()
                    .saturating_sub(self.retained_generated_start),
            )
    }
    fn restart_prefill(&mut self) {
        self.part = 0;
        self.offset = 0;
        self.replay_offset = self.retained_generated_start;
        self.replay_until = self.generated_ids.len();
        self.phase = Phase::Prefill;
        self.replay_count += 1;
    }
    fn sample(&mut self, logits: &[f32]) -> Result<i32> {
        let selected = self
            .sampler
            .sample_logits(
                logits,
                LlamaSamplingParams {
                    temperature: self.job.options.temperature,
                    top_p: self.job.options.top_p,
                    seed: self.job.options.seed,
                    ..Default::default()
                },
            )
            .map_err(makepad_error)?;
        if self.generated_ids.len() < 32 {
            self.traced(|| {
                if tracing::enabled!(target: "teamy_llm_makepad_gguf::logits", tracing::Level::TRACE) {
                    let mut first = (usize::MAX, f32::NEG_INFINITY);
                    let mut second = first;
                    for (id, &logit) in logits.iter().enumerate() {
                        if !logit.is_finite() {
                            continue;
                        }
                        if logit > first.1 {
                            second = first;
                            first = (id, logit);
                        } else if logit > second.1 {
                            second = (id, logit);
                        }
                    }
                    tracing::trace!(
                        target: "teamy_llm_makepad_gguf::logits",
                        candidate_position = self.generated_ids.len(),
                        selected_token = selected,
                        top1_token = first.0,
                        top1_logit = first.1,
                        top2_token = second.0,
                        top2_logit = second.1,
                        margin = first.1 - second.1,
                        "Early generation logits for numerical comparison"
                    );
                }
            });
        }
        Ok(selected)
    }
    fn traced<T>(&self, f: impl FnOnce() -> T) -> T {
        tracing::dispatcher::with_default(&self.job.dispatch, || self.job.span.in_scope(f))
    }
}
/// Every admission/resize decision uses the same strict completion reservation.
fn required_positions(request: &Request) -> usize {
    let continuation = if request.label_ids.is_some() {
        0
    } else if request.job.options.strict {
        request
            .job
            .options
            .max_new_tokens
            .map(|limit| limit.saturating_sub(request.generated_ids.len()))
            .unwrap_or(1)
    } else {
        1
    };
    request.history_len().saturating_add(continuation)
}
fn part_len(part: &PreparedPart) -> usize {
    match part {
        PreparedPart::Tokens(tokens) => tokens.len(),
        PreparedPart::Image {
            tokens_w, tokens_h, ..
        } => tokens_w * tokens_h,
    }
}
fn fitting_capacity(
    available: u64,
    activation: usize,
    recurrent: usize,
    kv: usize,
    slots: usize,
) -> usize {
    let fixed = activation as u64 + recurrent as u64 * slots as u64;
    let cost = kv as u64 * slots as u64;
    if cost == 0 {
        return 0;
    }
    let tokens = available.saturating_sub(fixed) / cost;
    usize::try_from(tokens)
        .unwrap_or(usize::MAX)
        .min(i32::MAX as usize / slots.max(1))
        / 256
        * 256
}
fn target_geometry(
    available: u64,
    activation: usize,
    recurrent: usize,
    kv: usize,
    desired: usize,
    needed: usize,
) -> Option<(usize, usize)> {
    // Bound the search by physical memory even if a client asks for billions of lanes.
    let per_lane_min = (recurrent as u64).saturating_add((kv as u64).saturating_mul(256));
    let physical_max = available
        .saturating_sub(activation as u64)
        .checked_div(per_lane_min)
        .map(|lanes| usize::try_from(lanes).unwrap_or(usize::MAX))
        .unwrap_or(desired);
    for slots in (1..=desired.min(physical_max)).rev() {
        let fit = fitting_capacity(available, activation, recurrent, kv, slots);
        if fit >= needed {
            return Some((slots, needed.next_multiple_of(256).min(fit)));
        }
    }
    None
}
/// Size the first cache from a fresh driver snapshot before any model-sized allocation.
pub(crate) fn initial_geometry(
    model: &makepad_ai_llm::LlamaModel,
    model_bytes: u64,
    requested: u32,
    slots: u32,
    strict: bool,
    vram_reserve_bytes: u64,
) -> Result<(u32, u32)> {
    use makepad_ai_llm::{CudaExecRuntime, HybridCacheLayout, HybridCacheShape, HybridCacheTypes};
    let trained = model.context_length().map_err(makepad_error)?;
    if requested > trained {
        ensure!(
            !strict,
            "Strict requested context {requested} exceeds trained window {trained}"
        );
        tracing::warn!(
            requested_context = requested,
            trained_context_tokens = trained,
            "Requested cache exceeds trained window; attempting best effort"
        );
    }
    let runtime = CudaExecRuntime::new().map_err(makepad_error)?;
    let device = runtime.live_features().map_err(makepad_error)?;
    let plan = model.execution_plan().map_err(makepad_error)?;
    let template = plan
        .hybrid_cache
        .as_ref()
        .ok_or_else(|| eyre!("Missing hybrid cache sizing metadata"))?;
    let config = makepad_ai_llm::LlamaSessionConfig::default();
    let layout = HybridCacheLayout::new(template.materialize(
        HybridCacheShape {
            n_ctx_seq: 256,
            n_seq_max: 1,
        },
        HybridCacheTypes {
            attention_k_type: config.attention_k_type,
            attention_v_type: config.attention_v_type,
            recurrent_r_type: config.recurrent_r_type,
            recurrent_s_type: config.recurrent_s_type,
        },
    ))
    .map_err(makepad_error)?;
    let kv = (layout.total_attention_k_bytes + layout.total_attention_v_bytes) / 256;
    let recurrent = layout.total_recurrent_r_bytes + layout.total_recurrent_s_bytes;
    let available = device
        .free_vram_bytes
        .saturating_sub(model_bytes)
        .saturating_sub(vram_reserve_bytes.max(1 << 30));
    let wanted = (requested as usize).next_multiple_of(256);
    if let Some((count, capacity)) = target_geometry(
        available,
        config.extra_activation_bytes,
        recurrent,
        kv,
        slots as usize,
        wanted,
    ) {
        if count != slots as usize {
            tracing::warn!(
                requested_slots = slots,
                admitted_slots = count,
                capacity,
                "Requested context reduces initial concurrency to fit VRAM"
            );
        }
        return Ok((capacity as u32, count as u32));
    }
    ensure!(
        !strict,
        "Strict context {requested} cannot fit available VRAM; free bytes {}, weights bytes {model_bytes}",
        device.free_vram_bytes
    );
    let physical_max = usize::try_from(
        available.saturating_sub(config.extra_activation_bytes as u64)
            / (recurrent as u64 + kv as u64 * 256).max(1),
    )
    .unwrap_or(usize::MAX);
    for count in (1..=(slots as usize).min(physical_max)).rev() {
        let fit = fitting_capacity(
            available,
            config.extra_activation_bytes,
            recurrent,
            kv,
            count,
        );
        if fit >= 256 {
            tracing::warn!(
                requested_context = requested,
                initial_context = fit,
                admitted_slots = count,
                cuda_free_bytes = device.free_vram_bytes,
                "Requested cache exceeds available VRAM; starting with fitting cache and using best effort growth or context rolling"
            );
            return Ok((fit.min(wanted) as u32, count as u32));
        }
    }
    Err(eyre!(
        "Available VRAM cannot fit resident weights and one request cache: {} free bytes",
        device.free_vram_bytes
    ))
}
fn prepare(session: &LlamaSession, vision: &mut VisionOwner, job: GenerateJob) -> Result<Request> {
    let started = job.started;
    check(&job.options, &job.stop, started)?;
    let (parts, prompt_ids, image_tokens, label_ids) =
        tracing::dispatcher::with_default(&job.dispatch, || {
            job.span.in_scope(|| {
                let label_ids = if let Some(labels) = &job.labels {
                    let mut seen = BTreeSet::new();
                    Some(
                        labels
                            .iter()
                            .map(|label| {
                                let ids = session
                                    .vocab()
                                    .tokenize(label, false, true)
                                    .map_err(makepad_error)?;
                                ensure!(
                                    ids.len() == 1,
                                    "Decision label {label:?} must encode to exactly one GGUF token"
                                );
                                let id = usize::try_from(ids[0])
                                    .map_err(|_| eyre!("Negative decision label ID"))?;
                                ensure!(
                                    seen.insert(id),
                                    "Decision labels must have distinct GGUF token IDs"
                                );
                                Ok(id)
                            })
                            .collect::<Result<Vec<_>>>()?,
                    )
                } else {
                    None
                };
                let prompt_parts = match &job.prompt {
                    GenerationPrompt::Text(text) => vec![crate::GgufPromptPart::Text(text.clone())],
                    GenerationPrompt::Parts(parts) => parts.clone(),
                };
                let (parts, ids, image_tokens) =
                    vision.prepare_parts(session, &prompt_parts, &job, started)?;
                Ok::<_, eyre::Report>((parts, ids, image_tokens, label_ids))
            })
        })?;
    let trained = session.model().context_length().map_err(makepad_error)? as usize;
    let continuation = if label_ids.is_some() {
        0
    } else {
        job.options.max_new_tokens.unwrap_or(0)
    };
    let total = prompt_ids
        .len()
        .checked_add(continuation)
        .ok_or_else(|| eyre!("Requested token length overflows"))?;
    let hint = job.options.context_tokens.map(|n| n as usize);
    if job.options.strict {
        ensure!(
            total <= trained,
            "Strict request needs {total} positions but model advertises {trained}"
        );
        if let Some(context) = hint {
            ensure!(
                total <= context,
                "Strict request needs {total} positions but --context-tokens is {context}"
            );
        }
    }
    let warned_trained = total > trained || hint.is_some_and(|hint| hint > trained);
    if warned_trained {
        tracing::dispatcher::with_default(&job.dispatch, || {
            job.span.in_scope(|| {
                tracing::warn!(
                    requested_total = total,
                    trained_context_tokens = trained,
                    "Requested context exceeds trained window; attempting extrapolated positions"
                );
            })
        });
    }
    let sampler = LlamaSamplerState::new(job.options.seed);
    Ok(Request {
        job,
        started,
        parts,
        prompt_ids,
        image_tokens,
        label_ids,
        phase: Phase::Queued,
        lane: None,
        part: 0,
        offset: 0,
        replay_offset: 0,
        retained_generated_start: 0,
        replay_until: 0,
        next_token: None,
        sampler,
        decoder: session.vocab().text_decoder(),
        pending_text: None,
        generated_ids: Vec::new(),
        generated_text: String::new(),
        outbox: VecDeque::new(),
        prefill_ms: 0.0,
        decode_ms: 0.0,
        replay_count: 0,
        warned_trained,
    })
}
struct Worker {
    session: LlamaSession,
    vision: VisionOwner,
    table: SlotTable,
    requests: BTreeMap<u64, Request>,
    waiting: VecDeque<u64>,
    pending_preparation: VecDeque<(GenerateJob, Instant)>,
    active: Vec<Option<u64>>,
    sequence: u64,
    desired_slots: usize,
    prefill_turn: bool,
    prefill_cursor: usize,
    batched_prefill_steps: u64,
    last_prefill_width: usize,
    max_prefill_width: usize,
    batched_steps: u64,
    last_width: usize,
    max_width: usize,
    cache_reconfigurations: usize,
    vram_reserve_bytes: u64,
    allocation_backoff_bytes: u64,
}
impl Worker {
    fn new(
        session: LlamaSession,
        vision: VisionOwner,
        desired_slots: usize,
        vram_reserve_bytes: u64,
    ) -> Result<Self> {
        let table = session.new_slot_table().map_err(makepad_error)?;
        let active = vec![None; session.slot_count()];
        Ok(Self {
            session,
            vision,
            table,
            requests: BTreeMap::new(),
            waiting: VecDeque::new(),
            pending_preparation: VecDeque::new(),
            active,
            sequence: 0,
            desired_slots,
            prefill_turn: true,
            prefill_cursor: 0,
            batched_prefill_steps: 0,
            last_prefill_width: 0,
            max_prefill_width: 0,
            batched_steps: 0,
            last_width: 0,
            max_width: 0,
            cache_reconfigurations: 0,
            vram_reserve_bytes,
            allocation_backoff_bytes: 0,
        })
    }
    fn memory(&self) -> Result<GgufMemoryReport> {
        let (weights_bytes, mutable_arena_bytes, cuda_scratch_bytes, features) =
            self.session.memory_snapshot().map_err(makepad_error)?;
        let features = features.ok_or_else(|| eyre!("CUDA memory snapshot unavailable"))?;
        let attention_cache_bytes = self
            .session
            .attention_cache_bytes()
            .map_err(makepad_error)?;
        let recurrent_state_bytes = self.session.recurrent_cache_bytes();
        let vision_allocated_bytes = self.vision.cuda_device_bytes();
        let resident_allocated_bytes =
            weights_bytes + mutable_arena_bytes + cuda_scratch_bytes + vision_allocated_bytes;
        let activation_reserve_bytes = mutable_arena_bytes
            .saturating_sub(attention_cache_bytes)
            .saturating_sub(recurrent_state_bytes);
        let effective_vram_reserve_bytes = self.vram_reserve_bytes.max(1 << 30);
        let cuda_used_bytes = features
            .total_vram_bytes
            .saturating_sub(features.free_vram_bytes);
        Ok(GgufMemoryReport {
            trained_context_tokens: self
                .session
                .model()
                .context_length()
                .map_err(makepad_error)?,
            context_capacity_tokens: self.session.max_context(),
            max_sequences: self.session.slot_count(),
            prefill_batch_size: self.session.config().prefill_batch_size,
            weights_bytes,
            weights_human: format_memory_bytes(weights_bytes),
            attention_cache_bytes,
            attention_cache_human: format_memory_bytes(attention_cache_bytes),
            recurrent_state_bytes,
            recurrent_state_human: format_memory_bytes(recurrent_state_bytes),
            mutable_arena_bytes,
            mutable_arena_human: format_memory_bytes(mutable_arena_bytes),
            cuda_scratch_bytes,
            cuda_scratch_human: format_memory_bytes(cuda_scratch_bytes),
            resident_allocated_bytes,
            resident_allocated_human: format_memory_bytes(resident_allocated_bytes),
            vision_allocated_bytes,
            vision_allocated_human: format_memory_bytes(vision_allocated_bytes),
            cache_reconfigurations: self.cache_reconfigurations,
            active: self
                .requests
                .iter()
                .filter(|(_, request)| request.phase != Phase::Finished)
                .map(|(id, request)| {
                    let occupied = request
                        .lane
                        .and_then(|lane| self.table.slot(lane))
                        .map_or(0, |slot| slot.fill());
                    crate::GgufRequestMemoryReport {
                        request_id: *id,
                        phase: format!("{:?}", request.phase),
                        input_positions: request.prompt_ids.len(),
                        generated_tokens: request.generated_ids.len(),
                        retained_positions: request.history_len(),
                        occupied_cache_positions: occupied,
                        continuation_capacity: self.session.max_context().saturating_sub(occupied),
                        max_new_tokens: request.job.options.max_new_tokens,
                        replay_count: request.replay_count.saturating_sub(1),
                    }
                })
                .collect(),
            activation_reserve_bytes,
            activation_reserve_human: format_memory_bytes(activation_reserve_bytes),
            configured_vram_reserve_bytes: self.vram_reserve_bytes,
            configured_vram_reserve_human: format_memory_bytes(self.vram_reserve_bytes),
            effective_vram_reserve_bytes,
            effective_vram_reserve_human: format_memory_bytes(effective_vram_reserve_bytes),
            cuda_free_bytes: features.free_vram_bytes,
            cuda_free_human: format_memory_bytes(features.free_vram_bytes),
            cuda_total_bytes: features.total_vram_bytes,
            cuda_total_human: format_memory_bytes(features.total_vram_bytes),
            cuda_used_bytes,
            cuda_used_human: format_memory_bytes(cuda_used_bytes),
            active_requests: self.active.iter().flatten().count(),
            queued_requests: self
                .requests
                .values()
                .filter(|r| r.phase == Phase::Queued)
                .count()
                + self.pending_preparation.len(),
            suspended_requests: self
                .requests
                .values()
                .filter(|r| r.phase == Phase::Suspended)
                .count(),
            batched_prefill_steps: self.batched_prefill_steps,
            last_prefill_batch_width: self.last_prefill_width,
            max_prefill_batch_width: self.max_prefill_width,
            batched_decode_steps: self.batched_steps,
            last_decode_batch_width: self.last_width,
            max_decode_batch_width: self.max_width,
        })
    }
    fn command(&mut self, command: Command) -> bool {
        match command {
            Command::Shutdown => return false,
            Command::ConfigureProjector { projector, reply } => {
                let _ = reply.send(self.vision.configure(projector));
            }
            Command::MemoryReport { reply } => {
                let _ = reply.send(self.memory());
            }
            Command::Generate(job) => {
                if self.requests.len() + self.pending_preparation.len() >= QUEUE_LIMIT {
                    let reply = if job.labels.is_some() {
                        Reply::Scored(Err(eyre!("Resident queue reached {QUEUE_LIMIT} requests")))
                    } else {
                        Reply::Done(Err(eyre!("Resident queue reached {QUEUE_LIMIT} requests")))
                    };
                    let _ = job.replies.try_send(reply);
                    return true;
                }
                match self.make_vision_room(&job) {
                    Ok(true) => {}
                    Ok(false) => {
                        tracing::dispatcher::with_default(&job.dispatch, || {
                            job.span.in_scope(|| tracing::warn!("Image request queued until current histories can release enough VRAM for the vision tower"))
                        });
                        let queued_at = job.started;
                        self.pending_preparation.push_back((job, queued_at));
                        return true;
                    }
                    Err(error) => {
                        let reply = if job.labels.is_some() {
                            Reply::Scored(Err(error))
                        } else {
                            Reply::Done(Err(error))
                        };
                        let _ = job.replies.try_send(reply);
                        return true;
                    }
                }
                let replies = job.replies.clone();
                let scoring = job.labels.is_some();
                match prepare(&self.session, &mut self.vision, job) {
                    Ok(request) => {
                        if let Err(error) = self.validate_budget(&request) {
                            let reply = if scoring {
                                Reply::Scored(Err(error))
                            } else {
                                Reply::Done(Err(error))
                            };
                            let _ = replies.try_send(reply);
                        } else {
                            self.sequence += 1;
                            self.waiting.push_back(self.sequence);
                            self.requests.insert(self.sequence, request);
                        }
                    }
                    Err(error) => {
                        let reply = if scoring {
                            Reply::Scored(Err(error))
                        } else {
                            Reply::Done(Err(error))
                        };
                        let _ = replies.try_send(reply);
                    }
                }
            }
        }
        true
    }
    fn make_vision_room(&mut self, job: &GenerateJob) -> Result<bool> {
        let has_image = matches!(&job.prompt, GenerationPrompt::Parts(parts) if parts.iter().any(|part| matches!(part, crate::GgufPromptPart::Image(_))));
        if !has_image {
            return Ok(true);
        }
        let Some(forecast) = self.vision.vision_allocation_forecast() else {
            return Ok(true);
        };
        let memory = self.memory()?;
        let growth = forecast.saturating_sub(memory.vision_allocated_bytes as u64);
        if memory.cuda_free_bytes >= growth.saturating_add(self.vram_reserve_bytes.max(1 << 30)) {
            return Ok(true);
        }
        let (available, activation, recurrent, kv) = self.available()?;
        let available = available.saturating_sub(growth);
        // Cache reconfiguration temporarily queues survivors; protect their promises too.
        let mut live = self
            .requests
            .iter()
            .filter(|(_, request)| request.phase != Phase::Finished && request.replay_count > 0)
            .map(|(id, _)| *id)
            .collect::<Vec<_>>();
        live.sort_unstable();
        let preserved = |id: &u64| required_positions(&self.requests[id]);
        // A previously validated strict job must still fit when it resumes, even if a shorter
        // older job currently owns the lane. Image admission waits rather than stealing that room.
        let strict_needed = self
            .requests
            .values()
            .filter(|request| request.phase != Phase::Finished && request.job.options.strict)
            .map(required_positions)
            .max()
            .unwrap_or(0);
        let single_fit = fitting_capacity(available, activation, recurrent, kv, 1);
        if strict_needed > single_fit {
            return Ok(false);
        }
        let all_needed = live
            .iter()
            .map(preserved)
            .max()
            .unwrap_or(256)
            .max(strict_needed);
        let fit = fitting_capacity(available, activation, recurrent, kv, self.active.len());
        let geometry = if fit >= all_needed {
            Some((
                self.active.len(),
                self.session
                    .max_context()
                    .min(fit)
                    .max(all_needed.next_multiple_of(256)),
            ))
        } else {
            let fit = fitting_capacity(available, activation, recurrent, kv, 1);
            let oldest_needed = live.first().map(preserved).unwrap_or(256);
            if fit >= oldest_needed {
                Some((
                    1,
                    self.session
                        .max_context()
                        .min(fit)
                        .max(oldest_needed.next_multiple_of(256)),
                ))
            } else {
                None
            }
        };
        let Some((slots, capacity)) = geometry else {
            ensure!(
                !live.is_empty(),
                "VRAM cannot fit language cache plus the pinned vision tower: cuda_free_bytes={}, weights_bytes={}, existing_vision_bytes={}, forecast_vision_bytes={forecast}, vision_growth_bytes={growth}, effective_reserve_bytes={}, available_after_vision_bytes={available}, minimum_positions={}, activation_bytes={activation}, recurrent_bytes={recurrent}, kv_bytes_per_token={kv}",
                memory.cuda_free_bytes,
                memory.weights_bytes,
                memory.vision_allocated_bytes,
                self.vram_reserve_bytes.max(1 << 30),
                live.first()
                    .map(preserved)
                    .unwrap_or(256)
                    .max(strict_needed)
            );
            return Ok(false);
        };
        tracing::dispatcher::with_default(&job.dispatch, || {
            job.span.in_scope(|| {
                tracing::warn!(
                    forecast_vision_bytes = forecast,
                    slots,
                    capacity,
                    "Reducing text cache reservation before admitting image work"
                )
            })
        });
        self.reconfigure(slots, capacity)?;
        Ok(true)
    }
    fn prepare_waiting_images(&mut self) {
        let count = self.pending_preparation.len();
        for _ in 0..count {
            let Some((job, queued_at)) = self.pending_preparation.pop_front() else {
                break;
            };
            if let Err(error) = check(&job.options, &job.stop, queued_at) {
                let reply = if job.labels.is_some() {
                    Reply::Scored(Err(error))
                } else {
                    Reply::Done(Err(error))
                };
                let _ = job.replies.try_send(reply);
                continue;
            }
            match self.make_vision_room(&job) {
                Ok(true) => {
                    self.command(Command::Generate(job));
                }
                Ok(false) => {
                    self.pending_preparation.push_back((job, queued_at));
                }
                Err(error) => {
                    let reply = if job.labels.is_some() {
                        Reply::Scored(Err(error))
                    } else {
                        Reply::Done(Err(error))
                    };
                    let _ = job.replies.try_send(reply);
                }
            }
        }
    }
    fn validate_budget(&self, request: &Request) -> Result<()> {
        let Some(completion) = request
            .job
            .options
            .max_new_tokens
            .filter(|_| request.label_ids.is_none())
        else {
            return Ok(());
        };
        let total = request
            .prompt_ids
            .len()
            .checked_add(completion)
            .ok_or_else(|| eyre!("Requested token length overflows"))?;
        let (available, activation, recurrent, kv) = self.available()?;
        let fit = fitting_capacity(available, activation, recurrent, kv, 1);
        if total > fit {
            ensure!(
                !request.job.options.strict,
                "Strict request needs {total} retained positions; current VRAM can fit at most {fit} in a single lane"
            );
            request.traced(|| tracing::warn!(requested_positions = total, fitting_positions = fit,
                "Requested completion exceeds fitting VRAM context; continuing best effort may suspend peers and discard oldest context"));
        }
        Ok(())
    }
    fn finish(&mut self, id: u64, failure: Option<eyre::Report>, reason: &str) {
        let Some(request) = self.requests.get_mut(&id) else {
            return;
        };
        if request.phase == Phase::Finished {
            return;
        }
        if let Some(lane) = request.lane.take() {
            self.active[lane] = None;
            let _ = self.table.retire(lane);
        }
        self.waiting.retain(|queued| *queued != id);
        request.phase = Phase::Finished;
        if let Some(error) = failure {
            request.outbox.push_back(if request.label_ids.is_some() {
                Reply::Scored(Err(error))
            } else {
                Reply::Done(Err(error))
            });
            return;
        }
        let decoder = std::mem::replace(&mut request.decoder, self.session.vocab().text_decoder());
        let tail = decoder.finish();
        request.generated_text.push_str(&tail);
        request.emit_pending(&tail);
        request
            .outbox
            .push_back(Reply::Done(Ok(GgufGenerationReport {
                generated_token_ids: std::mem::take(&mut request.generated_ids),
                generated_text: std::mem::take(&mut request.generated_text),
                prompt_token_count: request.prompt_ids.len(),
                prompt_token_ids: std::mem::take(&mut request.prompt_ids),
                image_token_count: request.image_tokens,
                stop_reason: reason.into(),
                prefill_ms: request.prefill_ms,
                decode_ms: request.decode_ms,
            })));
        request.parts.clear();
    }
    fn flush_and_cancel(&mut self) {
        let mut failures = Vec::new();
        let mut remove = Vec::new();
        for (&id, request) in &mut self.requests {
            if request.phase != Phase::Finished
                && let Err(error) = check(&request.job.options, &request.job.stop, request.started)
            {
                failures.push((id, error));
            }
            while let Some(reply) = request.outbox.pop_front() {
                match request.job.replies.try_send(reply) {
                    Ok(()) => {}
                    Err(mpsc::TrySendError::Full(reply)) => {
                        request.outbox.push_front(reply);
                        break;
                    }
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        request
                            .job
                            .stop
                            .request_cancel("Inference recipient disconnected");
                        request.outbox.clear();
                        if request.phase == Phase::Finished {
                            remove.push(id);
                        }
                        break;
                    }
                }
            }
            if request.phase == Phase::Finished && request.outbox.is_empty() {
                remove.push(id);
            }
        }
        for (id, error) in failures {
            self.finish(id, Some(error), "cancelled");
        }
        for id in remove {
            self.requests.remove(&id);
        }
    }
    fn available(&self) -> Result<(u64, usize, usize, usize)> {
        let report = self.memory()?;
        Ok((
            report
                .cuda_free_bytes
                .saturating_add(report.mutable_arena_bytes as u64)
                .saturating_sub(self.vram_reserve_bytes.max(1 << 30))
                .saturating_sub(self.allocation_backoff_bytes),
            report.activation_reserve_bytes,
            report.recurrent_state_bytes / report.max_sequences.max(1),
            self.session
                .attention_cache_bytes_per_token()
                .map_err(makepad_error)?,
        ))
    }
    fn reconfigure(&mut self, slots: usize, capacity: usize) -> Result<()> {
        let mut running = self.active.iter().flatten().copied().collect::<Vec<_>>();
        running.sort_unstable();
        if running.is_empty()
            && slots == self.session.slot_count()
            && capacity < self.session.max_context()
        {
            tracing::debug!(
                slots,
                capacity,
                "Right-sizing idle decision cache for packed prefill"
            );
        } else {
            tracing::warn!(
                slots,
                capacity,
                "Low VRAM or growing context requires cache reconfiguration; resident weights remain loaded"
            );
        }
        let resized = self
            .session
            .resize_slot_cache(
                u32::try_from(capacity).map_err(|_| eyre!("Context capacity overflow"))?,
                u32::try_from(slots).map_err(|_| eyre!("Slot count overflow"))?,
            )
            .map_err(makepad_error);
        // A failed malloc may have restored an empty old arena. Replay all survivors even on error.
        let slots = self.session.slot_count();
        if resized.is_ok() {
            self.cache_reconfigurations += 1;
        }
        self.table = self.session.new_slot_table().map_err(makepad_error)?;
        self.active = vec![None; slots];
        for (index, id) in running.into_iter().enumerate() {
            let request = self.requests.get_mut(&id).expect("active request exists");
            request.lane = None;
            if index < slots {
                request.phase = Phase::Queued;
                self.waiting.push_front(id);
            } else {
                request.phase = Phase::Suspended;
                request.traced(|| tracing::warn!(
                    request_id = id,
                    generated_tokens = request.generated_ids.len(),
                    retained_positions = request.history_len(),
                    "Request suspended to release VRAM; it will resume after a running request concludes"
                ));
                self.waiting.push_back(id);
            }
        }
        resized
    }
    fn roll(&mut self, id: u64, capacity: usize) -> Result<()> {
        let request = self
            .requests
            .get_mut(&id)
            .ok_or_else(|| eyre!("Missing rolling request"))?;
        ensure!(
            !request.job.options.strict,
            "Strict request exhausted available context memory at {} retained positions",
            request.history_len()
        );
        let keep = (capacity * 3 / 4).max(1);
        let mut drop = request.history_len().saturating_sub(keep);
        let mut dropped = 0;
        while drop > 0 && !request.parts.is_empty() {
            let len = part_len(&request.parts[0]);
            match &mut request.parts[0] {
                PreparedPart::Tokens(tokens) if len > drop => {
                    tokens.drain(..drop);
                    dropped += drop;
                    drop = 0;
                }
                _ => {
                    request.parts.remove(0);
                    dropped += len;
                    drop = drop.saturating_sub(len);
                }
            }
        }
        let generated_drop = drop.min(
            request
                .generated_ids
                .len()
                .saturating_sub(request.retained_generated_start),
        );
        request.retained_generated_start += generated_drop;
        dropped += generated_drop;
        request.traced(|| tracing::warn!(request_id = id, dropped_positions = dropped, retained_positions = request.history_len(), "VRAM context window is full; discarding oldest context and replaying retained window to continue best effort"));
        request.restart_prefill();
        if let Some(lane) = request.lane {
            self.session.clear_slot_state(lane).map_err(makepad_error)?;
            self.table.retire(lane).map_err(makepad_error)?;
            self.table.admit_at(lane).map_err(makepad_error)?;
        }
        Ok(())
    }
    fn check_context_limit(&self, id: u64, required: usize) -> Result<()> {
        let strict = self.requests[&id].job.options.strict;
        let trained = self
            .session
            .model()
            .context_length()
            .map_err(makepad_error)? as usize;
        if strict {
            let limit = self.requests[&id]
                .job
                .options
                .context_tokens
                .map(|n| n as usize)
                .unwrap_or(trained)
                .min(trained);
            ensure!(
                required <= limit,
                "Strict request exhausted its {limit}-position context budget"
            );
        }
        Ok(())
    }

    fn ensure_room(&mut self, id: u64, required: usize) -> Result<bool> {
        self.check_context_limit(id, required)?;
        let strict = self.requests[&id].job.options.strict;
        if required <= self.session.max_context() {
            return Ok(false);
        }
        let mut last_error = None;
        for _ in 0..4 {
            let (available, activation, recurrent, kv) = self.available()?;
            let want = required.max(self.session.max_context().saturating_mul(2));
            let current_slots = self.active.len();
            let fit_current = fitting_capacity(available, activation, recurrent, kv, current_slots);
            let geometry = if fit_current >= required {
                Some((current_slots, want.min(fit_current)))
            } else {
                target_geometry(
                    available,
                    activation,
                    recurrent,
                    kv,
                    current_slots,
                    required,
                )
            }
            .or_else(|| {
                if current_slots <= 1 {
                    return None;
                }
                let fit = fitting_capacity(available, activation, recurrent, kv, 1);
                (fit > 0).then_some((1, fit))
            });
            let Some((slots, capacity)) = geometry else {
                break;
            };
            match self.reconfigure(slots, capacity) {
                Ok(()) => return Ok(true),
                Err(error) => {
                    let message = error.to_string().to_ascii_lowercase();
                    if strict
                        || !(message.contains("alloc")
                            || message.contains("memory")
                            || message.contains("reserve")
                            || message.contains("buffer"))
                    {
                        return Err(error);
                    }
                    self.allocation_backoff_bytes =
                        self.allocation_backoff_bytes.saturating_add(64 << 20);
                    self.requests[&id].traced(|| tracing::warn!(%error, additional_headroom_bytes = self.allocation_backoff_bytes,
                        "Cache growth did not fit actual workspace; retrying with more headroom or fewer simultaneous requests"));
                    last_error = Some(error);
                }
            }
        }
        if strict {
            return Err(last_error
                .unwrap_or_else(|| eyre!("Strict request exhausted available context memory")));
        }
        self.roll(id, self.session.max_context())?;
        if self.requests[&id].lane.is_none() {
            self.requests.get_mut(&id).expect("rolling request").phase = Phase::Queued;
            if !self.waiting.contains(&id) {
                self.waiting.push_front(id);
            }
        }
        Ok(true)
    }
    fn admit(&mut self) -> Result<()> {
        self.compact_idle_decisions()?;
        // A rare failed replacement and restoration can leave only weights; recover mutable storage.
        let (_, mutable, _, _) = self.session.memory_snapshot().map_err(makepad_error)?;
        if mutable == 0 {
            self.reconfigure(self.session.slot_count(), self.session.max_context())?;
        }
        if self.active.iter().all(Option::is_none)
            && self.waiting.len() > 1
            && self.active.len() < self.desired_slots
        {
            let needed = self
                .waiting
                .iter()
                .take(self.desired_slots)
                .filter_map(|id| self.requests.get(id))
                .map(required_positions)
                .max()
                .unwrap_or(1);
            let (available, activation, recurrent, kv) = self.available()?;
            if let Some((slots, capacity)) = target_geometry(
                available,
                activation,
                recurrent,
                kv,
                self.desired_slots,
                needed,
            ) && slots > self.active.len()
            {
                self.reconfigure(slots, capacity.max(256))?;
            }
        }
        while let Some(lane) = self.active.iter().position(Option::is_none) {
            let Some(id) = self.waiting.pop_front() else {
                break;
            };
            let Some(request) = self.requests.get_mut(&id) else {
                continue;
            };
            if !matches!(request.phase, Phase::Queued | Phase::Suspended) {
                continue;
            }
            if request.phase == Phase::Suspended {
                request.traced(|| {
                    tracing::debug!(
                        request_id = id,
                        generated_tokens = request.generated_ids.len(),
                        retained_positions = request.history_len(),
                        "Suspended request resuming; replaying retained history"
                    )
                });
            }
            request.restart_prefill();
            request.lane = Some(lane);
            self.table.admit_at(lane).map_err(makepad_error)?;
            self.session.clear_slot_state(lane).map_err(makepad_error)?;
            self.active[lane] = Some(id);
        }
        Ok(())
    }
    fn prefill(&mut self, id: u64) -> Result<()> {
        let required = required_positions(&self.requests[&id]);
        if self.ensure_room(id, required)? {
            return Ok(());
        }
        let request = self.requests.get_mut(&id).expect("prefill request exists");
        let lane = request.lane.expect("prefill lane");
        let slot = self.table.slot(lane).expect("prefill slot");
        let (kv_base, state_row, start, rope) = (
            slot.kv_base(),
            slot.live_state_row(),
            slot.fill(),
            slot.rope_pos_next(),
        );
        let batch = self.session.config().prefill_batch_size;
        while request.part < request.parts.len()
            && request.offset >= part_len(&request.parts[request.part])
        {
            request.part += 1;
            request.offset = 0;
        }
        let started = Instant::now();
        let dispatch = request.job.dispatch.clone();
        let span = request.job.span.clone();
        let logits = tracing::dispatcher::with_default(&dispatch, || {
            span.in_scope(|| -> Result<Vec<f32>> {
                check(&request.job.options, &request.job.stop, request.started)?;
                let logits = if let Some(part) = request.parts.get(request.part) {
                    match part {
                        PreparedPart::Tokens(tokens) => {
                            let count = (tokens.len() - request.offset).min(batch);
                            let output_logits =
                                request.needs_chunk_logits(request.offset + count >= tokens.len());
                            let logits = self
                                .session
                                .prefill_slot_chunk_at_rope_with_outputs(
                                    lane,
                                    kv_base,
                                    state_row,
                                    start,
                                    rope,
                                    &tokens[request.offset..request.offset + count],
                                    output_logits,
                                )
                                .map_err(makepad_error)?;
                            self.table.advance(lane, count).map_err(makepad_error)?;
                            request.offset += count;
                            logits
                        }
                        PreparedPart::Image {
                            embeddings,
                            tokens_w,
                            tokens_h,
                        } => {
                            let count = (tokens_w * tokens_h - request.offset).min(batch);
                            let logits = self
                                .session
                                .prefill_slot_image_embeddings_chunk(
                                    lane,
                                    kv_base,
                                    state_row,
                                    start - request.offset,
                                    rope,
                                    embeddings,
                                    *tokens_w,
                                    *tokens_h,
                                    request.offset,
                                    count,
                                )
                                .map_err(makepad_error)?;
                            request.offset += count;
                            let last = request.offset == tokens_w * tokens_h;
                            self.table
                                .advance_image_span(
                                    lane,
                                    count,
                                    if last { (*tokens_w).max(*tokens_h) } else { 0 },
                                )
                                .map_err(makepad_error)?;
                            logits
                        }
                    }
                } else if request.replay_offset < request.replay_until {
                    let end = (request.replay_offset + batch).min(request.replay_until);
                    let tokens = request.generated_ids[request.replay_offset..end]
                        .iter()
                        .map(|id| i32::try_from(*id).map_err(|_| eyre!("Replay token overflow")))
                        .collect::<Result<Vec<_>>>()?;
                    let logits = self
                        .session
                        .prefill_slot_chunk_at_rope(lane, kv_base, state_row, start, rope, &tokens)
                        .map_err(makepad_error)?;
                    self.table
                        .advance(lane, tokens.len())
                        .map_err(makepad_error)?;
                    request.replay_offset = end;
                    logits
                } else {
                    return Err(eyre!("Request retained an empty prompt"));
                };
                check(&request.job.options, &request.job.stop, request.started)?;
                Ok(logits)
            })
        })?;
        request.prefill_ms += started.elapsed().as_secs_f64() * 1000.0;
        self.complete_prefill(id, logits)
    }
    fn complete_prefill(&mut self, id: u64, logits: Vec<f32>) -> Result<()> {
        let request = self.requests.get_mut(&id).expect("prefill request exists");
        let lane = request.lane.expect("prefill lane");
        check(&request.job.options, &request.job.stop, request.started)?;
        while request.part < request.parts.len()
            && request.offset >= part_len(&request.parts[request.part])
        {
            request.part += 1;
            request.offset = 0;
        }
        if request.part < request.parts.len() || request.replay_offset < request.replay_until {
            return Ok(());
        }
        if request.label_ids.is_some() {
            let report =
                decision_batch::score_report(request, &logits, self.session.max_context())?;
            request.outbox.push_back(Reply::Scored(Ok(report)));
            request.phase = Phase::Finished;
            request.parts.clear();
            request.lane = None;
            self.active[lane] = None;
            self.table.retire(lane).map_err(makepad_error)?;
        } else {
            if request.next_token.is_none() {
                request.next_token = Some(request.sample(&logits)?);
            }
            request.phase = Phase::Decode;
            self.table.begin_decoding(lane).map_err(makepad_error)?;
            if self
                .session
                .stop_tokens()
                .contains(&request.next_token.expect("sampled token"))
            {
                self.finish(id, None, "end-of-sequence");
            }
        }
        Ok(())
    }
    fn decode(&mut self) -> Result<bool> {
        let ids = self
            .active
            .iter()
            .flatten()
            .copied()
            .filter(|id| self.requests[id].phase == Phase::Decode)
            .collect::<Vec<_>>();
        if ids.is_empty() {
            return Ok(false);
        }
        // Each lane already holds the token selected by prefill or the
        // previous decode. Its last step would only predict a discarded
        // successor. Keep the original kernel shape whenever a peer needs it.
        let all_final = ids
            .iter()
            .all(|id| self.requests.get(id).is_some_and(Request::next_is_last));
        for &id in &ids {
            // A preceding resize (including allocation recovery) can park the whole captured batch.
            let Some(lane) = self
                .requests
                .get(&id)
                .filter(|request| request.phase == Phase::Decode)
                .and_then(|request| request.lane)
            else {
                return Ok(true);
            };
            let required = self
                .table
                .slot(lane)
                .ok_or_else(|| eyre!("Missing decode slot {lane}"))?
                .fill()
                .saturating_add(1);
            // A capped token still counts against strict logical context, but
            // needs no new KV row or resize when the entire batch finishes.
            let room = if all_final {
                self.check_context_limit(id, required)
            } else {
                self.ensure_room(id, required).map(|_| ())
            };
            if let Err(error) = room {
                self.finish(id, Some(error), "context-memory");
            } else if self.requests[&id].phase != Phase::Decode {
                return Ok(true);
            }
        }
        let Some(mut plan) = self.table.plan_step() else {
            return Ok(false);
        };
        plan.slots.retain(|step| {
            self.active[step.slot].is_some_and(|id| {
                self.requests[&id].phase == Phase::Decode
                    && self.requests[&id].outbox.len() < OUTPUT_BUFFER
            })
        });
        if plan.slots.is_empty() {
            return Ok(false);
        }
        plan.width = plan.slots.len();
        plan.draft_depth = 0;
        let requests = plan
            .slots
            .iter()
            .map(|step| {
                self.active
                    .get(step.slot)
                    .copied()
                    .flatten()
                    .and_then(|id| self.requests.get(&id))
                    .ok_or_else(|| eyre!("Missing request for decode slot {}", step.slot))
            })
            .collect::<Result<Vec<_>>>()?;
        let tokens = requests
            .iter()
            .map(|request| {
                request
                    .next_token
                    .ok_or_else(|| eyre!("Decode request has no selected token"))
            })
            .collect::<Result<Vec<_>>>()?;
        let (mut rows, elapsed) = if all_final {
            (None, 0.0)
        } else {
            let started = Instant::now();
            for (step, request) in plan.slots.iter().zip(&requests) {
                request.traced(|| {
                    tracing::debug!(
                        batch_width = plan.width,
                        retained_positions = step.position,
                        "Request contributes to shared-weight batched decode"
                    )
                });
            }
            let first = requests.first().ok_or_else(|| eyre!("Empty decode plan"))?;
            let rows = tracing::dispatcher::with_default(&first.job.dispatch, || {
                let span = tracing::debug_span!("gguf_batched_decode", batch_width = plan.width);
                for request in &requests {
                    span.follows_from(request.job.span.id());
                }
                span.in_scope(|| {
                    self.session
                        .step_slots(&plan, &tokens)
                        .map_err(makepad_error)
                })
            })?;
            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
            self.last_width = plan.width;
            self.max_width = self.max_width.max(plan.width);
            if plan.width > 1 {
                self.batched_steps += 1;
            }
            ensure!(rows.len() == plan.width, "Decode result width mismatch");
            (Some(rows.into_iter()), elapsed)
        };
        let stops = self.session.stop_tokens();
        for (step, token) in plan.slots.iter().zip(tokens) {
            let id = self
                .active
                .get(step.slot)
                .copied()
                .flatten()
                .ok_or_else(|| eyre!("Missing decoded lane"))?;
            let request = self
                .requests
                .get_mut(&id)
                .ok_or_else(|| eyre!("Missing decoded request"))?;
            if rows.is_some() {
                self.table.advance(step.slot, 1).map_err(makepad_error)?;
            }
            request.decode_ms += elapsed;
            let unsigned = usize::try_from(token).map_err(|_| eyre!("Negative generated token"))?;
            let text = request
                .decoder
                .push_token(self.session.vocab(), token)
                .ok_or_else(|| eyre!("Model token outside vocabulary"))?;
            request.generated_ids.push(unsigned);
            request.generated_text.push_str(&text);
            request.pending_text = Some((unsigned, text));
            request.next_token = if let Some(rows) = &mut rows {
                let row = rows.next().ok_or_else(|| eyre!("Missing decode row"))?;
                Some(request.sample(&row)?)
            } else {
                None
            };
            let fill = step.position.saturating_add(1);
            let trained = self
                .session
                .model()
                .context_length()
                .map_err(makepad_error)? as usize;
            if fill > trained && !request.warned_trained {
                request.warned_trained = true;
                request.traced(|| {
                    tracing::warn!(
                        fill,
                        trained_context_tokens = trained,
                        "Generation crossed model trained context window"
                    )
                });
            }
            let finished = if request
                .job
                .options
                .max_new_tokens
                .is_some_and(|limit| request.generated_ids.len() >= limit)
            {
                Some("max-new-tokens")
            } else if request
                .next_token
                .is_some_and(|token| stops.contains(&token))
            {
                Some("end-of-sequence")
            } else {
                None
            };
            if let Some(reason) = finished {
                self.finish(id, None, reason);
            } else {
                // Only the last event needs the decoder's trailing bytes.
                // All other token events are ready before the next GPU step.
                request.emit_pending("");
            }
        }
        Ok(true)
    }
    fn tick(&mut self) -> Result<bool> {
        self.flush_and_cancel();
        self.prepare_waiting_images();
        self.admit()?;
        let prefill = (0..self.active.len())
            .map(|offset| (self.prefill_cursor + offset) % self.active.len())
            .find_map(|lane| {
                self.active[lane]
                    .filter(|id| self.requests[id].phase == Phase::Prefill)
                    .map(|id| (lane, id))
            });
        let decoding = self
            .active
            .iter()
            .flatten()
            .any(|id| self.requests[id].phase == Phase::Decode);
        if let Some((lane, id)) = prefill
            && (self.prefill_turn || !decoding)
        {
            self.prefill_cursor = (lane + 1) % self.active.len();
            self.prefill_turn = false;
            if self.prefill_decisions(id)? {
                return Ok(true);
            }
            if let Err(error) = self.prefill(id) {
                self.finish(id, Some(error), "prefill-error");
            }
            return Ok(true);
        }
        self.prefill_turn = true;
        self.decode()
    }
}
pub(crate) fn serve(
    session: LlamaSession,
    vision: VisionOwner,
    receiver: mpsc::Receiver<Command>,
    batch_wait: Duration,
    desired_slots: u32,
    vram_reserve_bytes: u64,
) {
    let mut worker = match Worker::new(session, vision, desired_slots as usize, vram_reserve_bytes)
    {
        Ok(worker) => worker,
        Err(error) => {
            tracing::error!(%error, "Creating continuous scheduler failed");
            return;
        }
    };
    // Opt-in diagnostic: CUDA events are enabled on the GPU owner thread only.
    let profile = std::env::var_os("TEAMY_GGUF_HOST_SPLIT").is_some();
    makepad_ai_llm::cuda_exec::host_split_set_enabled(profile);
    loop {
        let idle = worker.active.iter().all(Option::is_none)
            && worker.waiting.is_empty()
            && worker.pending_preparation.is_empty();
        if idle {
            match receiver.recv_timeout(Duration::from_millis(10)) {
                Ok(command) => {
                    if !worker.command(command) {
                        break;
                    }
                    if !batch_wait.is_zero() {
                        let deadline = Instant::now() + batch_wait;
                        while let Some(remaining) = deadline.checked_duration_since(Instant::now())
                        {
                            match receiver.recv_timeout(remaining) {
                                Ok(command) => {
                                    if !worker.command(command) {
                                        return;
                                    }
                                }
                                Err(mpsc::RecvTimeoutError::Timeout) => break,
                                Err(mpsc::RecvTimeoutError::Disconnected) => return,
                            }
                        }
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        for _ in 0..QUEUE_LIMIT {
            match receiver.try_recv() {
                Ok(command) => {
                    if !worker.command(command) {
                        return;
                    }
                }
                Err(_) => break,
            }
        }
        if profile {
            makepad_ai_llm::cuda_exec::host_split_reset();
        }
        let tick = worker.tick();
        if profile {
            let split = makepad_ai_llm::cuda_exec::host_split_snapshot();
            if split.tokens > 0 {
                eprintln!("GGUF_HOST_SPLIT {split:?}");
            }
        }
        match tick {
            Ok(true) => {}
            Ok(false) if !idle => match receiver.recv_timeout(Duration::from_millis(2)) {
                Ok(command) => {
                    if !worker.command(command) {
                        return;
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
                _ => {}
            },
            Ok(false) => {}
            Err(error) => {
                tracing::error!(%error, "Continuous CUDA scheduler step failed");
                let ids = worker.requests.keys().copied().collect::<Vec<_>>();
                for id in ids {
                    worker.finish(
                        id,
                        Some(eyre!("Continuous CUDA scheduling failed: {error}")),
                        "scheduler-error",
                    );
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pressure_serializes_before_discarding_history() {
        let kv = 65536;
        let recurrent = 149 * 1024 * 1024;
        let activation = 512 * 1024 * 1024;
        let budget = (activation + recurrent * 2 + kv * 16384) as u64;
        assert_eq!(
            target_geometry(budget, activation, recurrent, kv, 2, 8192),
            Some((2, 8192))
        );
        let (slots, capacity) =
            target_geometry(budget, activation, recurrent, kv, 2, 12000).unwrap();
        assert_eq!(slots, 1);
        assert!(capacity >= 12000);
        assert!(target_geometry(budget, activation, recurrent, kv, 2, 100000).is_none());
    }
    #[test]
    fn memory_accounts_for_all_recurrent_slots_and_activations() {
        assert_eq!(fitting_capacity(1024, 256, 128, 1, 2), 256);
        assert_eq!(fitting_capacity(255, 256, 128, 1, 1), 0);
        assert_eq!(fitting_capacity(1024, 0, 0, 0, 1), 0);
    }
    #[test]
    fn trained_window_is_not_an_allocation_cutoff() {
        assert_eq!(
            target_geometry(1 << 38, 0, 0, 65536, 1, 524288),
            Some((1, 524288))
        );
    }
    pub(super) fn replay_fixture(seed: u64) -> Request {
        let (replies, _) = mpsc::sync_channel(8);
        let job = GenerateJob {
            started: Instant::now(),
            dispatch: tracing::dispatcher::get_default(Clone::clone),
            span: tracing::Span::none(),
            prompt: GenerationPrompt::Text("fixture".into()),
            labels: None,
            options: crate::GgufGenerationOptions {
                seed,
                ..Default::default()
            },
            stop: teamy_cancellation::CancellationToken::new(),
            replies,
        };
        Request {
            job,
            started: Instant::now(),
            parts: vec![
                PreparedPart::Tokens(vec![1, 2, 3]),
                PreparedPart::Image {
                    embeddings: vec![1.0, 2.0],
                    tokens_w: 2,
                    tokens_h: 1,
                },
            ],
            prompt_ids: vec![1, 2, 3, 4, 4],
            image_tokens: 2,
            label_ids: None,
            phase: Phase::Suspended,
            lane: None,
            part: 2,
            offset: 10,
            replay_offset: 0,
            retained_generated_start: 1,
            replay_until: 0,
            next_token: Some(77),
            sampler: LlamaSamplerState::new(seed),
            decoder: LlamaTextDecoder::new(makepad_ai_llm::LlamaTokenizerKind::Gpt2),
            pending_text: Some((76, "pending".into())),
            generated_ids: vec![74, 75, 76],
            generated_text: "already delivered".into(),
            outbox: VecDeque::new(),
            prefill_ms: 0.0,
            decode_ms: 0.0,
            replay_count: 1,
            warned_trained: false,
        }
    }
    #[test]
    fn streaming_flushes_each_event_once_and_attaches_incomplete_utf8_to_the_last() {
        let mut request = replay_fixture(19);
        request.emit_pending("");
        assert!(
            matches!(request.outbox.pop_front(), Some(Reply::Token {id:76, text}) if text == "pending")
        );
        request.emit_pending("");
        assert!(request.outbox.is_empty());
        // GPT-2 encodes the leading byte of a three-byte UTF-8 character as U+00E2.
        let mut decoder = LlamaTextDecoder::new(makepad_ai_llm::LlamaTokenizerKind::Gpt2);
        request.pending_text = Some((77, decoder.push_piece("\u{e2}")));
        request.emit_pending(&decoder.finish());
        assert!(
            matches!(request.outbox.pop_front(), Some(Reply::Token {id:77, text}) if text == "\u{fffd}")
        );
        assert!(request.outbox.is_empty());
    }

    #[test]
    fn intermediate_text_chunks_skip_logits_but_keep_terminal_media_and_replay_outputs() {
        let mut request = replay_fixture(19);
        assert!(request.needs_chunk_logits(false));
        request.parts.truncate(1);
        request.image_tokens = 0;
        assert!(!request.needs_chunk_logits(false));
        assert!(request.needs_chunk_logits(true));
        request.label_ids = Some(vec![32, 33]);
        assert!(!request.needs_chunk_logits(false));
        assert!(request.needs_chunk_logits(true));
        request.restart_prefill();
        assert!(request.needs_chunk_logits(false));
    }

    #[test]
    fn final_prediction_is_discardable_only_at_the_completion_limit() {
        let mut request = replay_fixture(19);
        request.job.options.max_new_tokens = None;
        assert!(!request.next_is_last());
        request.job.options.max_new_tokens = Some(5);
        assert!(!request.next_is_last());
        request.job.options.max_new_tokens = Some(4);
        assert!(request.next_is_last());
        request.generated_ids.clear();
        request.job.options.max_new_tokens = Some(1);
        assert!(request.next_is_last());
    }

    #[test]
    fn suspension_replay_preserves_next_token_rng_and_encoded_images() {
        let mut request = replay_fixture(19);
        let params = LlamaSamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            seed: 19,
            ..Default::default()
        };
        let logits = [0.2, 0.4, 0.3, 0.1];
        let mut control = LlamaSamplerState::new(19);
        assert_eq!(
            request.sampler.sample_logits(&logits, params).unwrap(),
            control.sample_logits(&logits, params).unwrap()
        );
        let image_pointer = match &request.parts[1] {
            PreparedPart::Image { embeddings, .. } => embeddings.as_ptr(),
            _ => unreachable!(),
        };
        request.restart_prefill();
        assert_eq!(request.phase, Phase::Prefill);
        assert_eq!(request.next_token, Some(77));
        assert_eq!(request.replay_offset, 1);
        assert_eq!(request.replay_until, 3);
        assert_eq!(request.pending_text.as_ref().unwrap().1, "pending");
        assert_eq!(request.generated_text, "already delivered");
        assert_eq!(
            request.sampler.sample_logits(&logits, params).unwrap(),
            control.sample_logits(&logits, params).unwrap()
        );
        match &request.parts[1] {
            PreparedPart::Image { embeddings, .. } => {
                assert_eq!(embeddings.as_ptr(), image_pointer)
            }
            _ => unreachable!(),
        }
    }
    #[test]
    fn cancelling_suspended_request_is_independent_of_other_lanes() {
        let first = replay_fixture(7);
        let second = replay_fixture(7);
        first
            .job
            .stop
            .request_cancel("suspended fixture cancellation");
        assert!(check(&first.job.options, &first.job.stop, first.started).is_err());
        assert!(check(&second.job.options, &second.job.stop, second.started).is_ok());
    }
    #[test]
    fn impossible_concurrency_hints_are_bounded_by_physical_capacity() {
        assert_eq!(
            target_geometry(1024, 256, 128, 1, u32::MAX as usize, 256),
            Some((2, 256))
        );
    }
    #[test]
    fn admission_preserves_strict_completion_reservation_after_serialization() {
        let mut strict = replay_fixture(7);
        strict.job.options.strict = true;
        strict.job.options.max_new_tokens = Some(12000);
        let required = required_positions(&strict);
        assert_eq!(
            required,
            strict.history_len() + 12000 - strict.generated_ids.len()
        );
        let budget = (512 * 1024 * 1024 + 149 * 1024 * 1024 * 2 + 65536 * 16384) as u64;
        let (slots, _) = target_geometry(
            budget,
            512 * 1024 * 1024,
            149 * 1024 * 1024,
            65536,
            2,
            required,
        )
        .unwrap();
        assert_eq!(slots, 1);
        // Re-admission makes the same decision rather than widening on the small prompt alone.
        assert_eq!(
            target_geometry(
                budget,
                512 * 1024 * 1024,
                149 * 1024 * 1024,
                65536,
                2,
                required
            )
            .unwrap()
            .0,
            1
        );
        strict.label_ids = Some(vec![9, 10]);
        assert_eq!(required_positions(&strict), strict.history_len());
        strict.label_ids = None;
        strict.job.options.max_new_tokens = None;
        assert_eq!(required_positions(&strict), strict.history_len() + 1);
    }
}
