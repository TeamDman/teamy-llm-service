//! Resident, quantized GGUF generation using Makepad's native CUDA executor.
//!
//! A dedicated owner thread creates and retains the non-Send GPU session. Callers exchange data
//! and token events through bounded channels; no unsafe Send/Sync implementation is needed.
//! Cancellation observes hash/load/prefill/decode boundaries, never preempts a GPU kernel.

use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use eyre::{Result, WrapErr, ensure, eyre};
use facet::Facet;
use makepad_ai_llm::{
    LlamaArchitecture, LlamaModel, LlamaSession, LlamaSessionConfig, MappedRegion,
};
use sha2::{Digest, Sha256};
use teamy_cancellation::CancellationToken;

pub mod chunk_verification;
mod gpu_resource_error;
pub use gpu_resource_error::{GpuResourceExhausted, is_gpu_resource_exhausted};
mod multimodal;
mod scheduling;
pub use multimodal::{GgufImageInput, GgufProjectorOptions, GgufPromptPart};

#[cfg(test)]
mod mapped_weights_tests;

/// Default scheduling chunk; throughput and floating-point scores depend on this size.
pub const DEFAULT_PREFILL_TOKENS: usize = 64;

pub const MAKEPAD_REVISION: &str = "9e5e3d2b03214f8c2c37adffa0e308c815662060";
pub const ORCA_MODEL_NAME: &str = "qwen3.8-27b-uncensored-q4-k-m";
pub const ORCA_GGUF_REVISION: &str = "fc437a3374c9977bdc339a8ec106dcd9a0357001";
pub const ORCA_GGUF_BYTES: u64 = 16_810_714_496;
pub const ORCA_GGUF_SHA256: &str =
    "3445102e9cde5d562508642c100a2f5ac3368a5a3f748442811d7a95daee3bec";
// Generated from one guarded pass that also matched ORCA_GGUF_SHA256 and exact size.
// The canonical root binds version, chunk size, file size, whole SHA and ordered digests.
const ORCA_CHUNK_TABLE_SHA256: &str =
    "4c5382f01047942fa3258670a54cd842754fa832bcd15d8e434a9fa99d4ddfd8";
const ORCA_CHUNK_DIGESTS: &[u8] = include_bytes!("../assets/orca-q4-k-m.sha256-chunks.bin");
pub const DEFAULT_CONTEXT_TOKENS: u32 = 8192;
pub const MAX_CONTEXT_TOKENS: u32 = i32::MAX as u32 - 255;

/// Bound GPU allocation without silently truncating a caller's request.
pub fn validate_context_tokens(context: u32) -> Result<()> {
    ensure!(
        (1..=MAX_CONTEXT_TOKENS).contains(&context),
        "--context-tokens must be positive and fit addressable model positions"
    );
    Ok(())
}

#[derive(Clone, Debug)]
pub struct GgufLoadOptions {
    pub model_path: PathBuf,
    pub max_context: u32,
    pub prefill_batch_size: usize,
    pub device_id: i32,
    pub max_sequences: u32,
    pub batch_wait: Duration,
    pub strict: bool,
    pub vram_reserve_bytes: u64,
    pub expected_sha256: Option<String>,
    /// Verified, lazy vision artifact. Ordinary text generation never opens it.
    pub projector: Option<GgufProjectorOptions>,
}

impl GgufLoadOptions {
    #[must_use]
    pub fn new(model_path: PathBuf) -> Self {
        Self {
            model_path,
            max_context: DEFAULT_CONTEXT_TOKENS,
            prefill_batch_size: DEFAULT_PREFILL_TOKENS,
            device_id: 0,
            max_sequences: 1,
            batch_wait: Duration::ZERO,
            strict: false,
            vram_reserve_bytes: 1 << 30,
            expected_sha256: None,
            projector: None,
        }
    }

    #[must_use]
    pub fn orca_qwen_q4(model_path: PathBuf) -> Self {
        Self {
            expected_sha256: Some(ORCA_GGUF_SHA256.into()),
            ..Self::new(model_path)
        }
    }
}

/// CPU-only artifact preparation, movable to the CUDA owner after input validation.
///
/// Private fields bind the validated options and metadata to their live file guard and verified
/// view. Dropping a rejected preflight releases these resources without creating a GPU session.
#[derive(Debug)]
pub struct GgufPreflight {
    options: GgufLoadOptions,
    cancellation: CancellationToken,
    started: Instant,
    _model_file: File,
    model_bytes: u64,
    model_sha256: String,
    model_identity_verification: String,
    verified_mapping: Option<Arc<MappedRegion>>,
    model: LlamaModel,
    main_layers: u32,
    ignored_mtp_layers: u32,
    embedding_length: u32,
    feed_forward_length: u32,
}

impl GgufPreflight {
    #[must_use]
    pub fn max_context(&self) -> u32 {
        self.options.max_context
    }

    #[must_use]
    pub fn model_bytes(&self) -> u64 {
        self.model_bytes
    }

    /// Attach vision metadata without repeating the verified language artifact preparation.
    /// Projector bytes are still opened and verified lazily on its owner thread.
    pub fn with_projector(mut self, projector: GgufProjectorOptions) -> Result<Self> {
        projector.validate()?;
        self.options.projector = Some(projector);
        Ok(self)
    }

    fn check_loading_cancellation(&self, cancellation: &CancellationToken) -> Result<()> {
        bail_if_cancelled(&self.cancellation)?;
        bail_if_cancelled(cancellation)?;
        Ok(())
    }
}

#[derive(Clone, Debug, Facet)]
pub struct GgufAudit {
    pub provider: String,
    pub source_revision: String,
    pub model_sha256: String,
    /// The verification scheme used now; a chunk commitment is not a new serial whole SHA.
    pub model_identity_verification: String,
    pub model_bytes: u64,
    pub architecture: String,
    pub gguf_file_type: Option<u32>,
    pub main_layers: u32,
    pub ignored_mtp_layers: u32,
    pub embedding_length: u32,
    pub feed_forward_length: u32,
    pub requested_device_id: i32,
    pub actual_device_name: String,
    pub quantized_weight_residency: bool,
    pub cpu_fallback: bool,
    pub max_context: u32,
    pub prefill_batch_size: usize,
    pub load_ms: f64,
}

#[derive(Clone, Debug)]
pub struct GgufGenerationOptions {
    /// None continues until EOS, cancellation or timeout.
    pub max_new_tokens: Option<usize>,
    pub strict: bool,
    pub context_tokens: Option<u32>,
    pub timeout: Option<Duration>,
    pub cancellation: Option<CancellationToken>,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    /// Optional independently encoded prompt identity. Checked before any GPU prefill.
    pub expected_prompt_token_ids: Option<Vec<usize>>,
}

impl Default for GgufGenerationOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: None,
            strict: false,
            context_tokens: None,
            timeout: None,
            cancellation: None,
            temperature: 0.0,
            top_p: 1.0,
            seed: 7,
            expected_prompt_token_ids: None,
        }
    }
}

impl GgufGenerationOptions {
    /// Check text and generation bounds without reading artifacts or preparing a GPU session.
    /// Context fit requires independently tokenizing the prompt and checking the load context.
    pub fn validate(&self, rendered_prompt: &str) -> Result<()> {
        validate_generation(rendered_prompt, self)
    }
}

#[derive(Clone, Debug, Facet)]
pub struct GgufGenerationReport {
    pub generated_token_ids: Vec<usize>,
    pub generated_text: String,
    pub prompt_token_count: usize,
    pub prompt_token_ids: Vec<usize>,
    /// Image embedding positions, included in `prompt_token_count` and represented by pad IDs.
    pub image_token_count: usize,
    pub stop_reason: String,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

/// Label logits from the final assistant-prefix position, without autoregressive generation.
#[derive(Clone, Debug, Facet)]
pub struct GgufScoreReport {
    pub label_token_ids: Vec<usize>,
    pub label_logits: Vec<f32>,
    pub prompt_token_count: usize,
    pub prompt_token_ids: Vec<usize>,
    pub image_token_count: usize,
    pub prefill_ms: f64,
    pub context_capacity_tokens: usize,
}

/// Allocation accounting and live driver memory; driver readings include other applications.
/// Each exact `_bytes` value has a rounded `_human` sibling using binary (IEC) units.
#[derive(Clone, Debug, Facet)]
pub struct GgufMemoryReport {
    pub trained_context_tokens: u32,
    pub context_capacity_tokens: usize,
    pub max_sequences: usize,
    pub prefill_batch_size: usize,
    pub weights_bytes: usize,
    pub weights_human: String,
    pub attention_cache_bytes: usize,
    pub attention_cache_human: String,
    pub recurrent_state_bytes: usize,
    pub recurrent_state_human: String,
    pub mutable_arena_bytes: usize,
    pub mutable_arena_human: String,
    pub cuda_scratch_bytes: usize,
    pub cuda_scratch_human: String,
    pub resident_allocated_bytes: usize,
    pub resident_allocated_human: String,
    pub vision_allocated_bytes: usize,
    pub vision_allocated_human: String,
    pub cache_reconfigurations: usize,
    pub active: Vec<GgufRequestMemoryReport>,
    pub activation_reserve_bytes: usize,
    pub activation_reserve_human: String,
    pub configured_vram_reserve_bytes: u64,
    pub configured_vram_reserve_human: String,
    pub effective_vram_reserve_bytes: u64,
    pub effective_vram_reserve_human: String,
    pub cuda_free_bytes: u64,
    pub cuda_free_human: String,
    pub cuda_total_bytes: u64,
    pub cuda_total_human: String,
    pub cuda_used_bytes: u64,
    pub cuda_used_human: String,
    pub active_requests: usize,
    pub queued_requests: usize,
    pub suspended_requests: usize,
    pub batched_prefill_steps: u64,
    pub last_prefill_batch_width: usize,
    pub max_prefill_batch_width: usize,
    pub batched_decode_steps: u64,
    pub last_decode_batch_width: usize,
    pub max_decode_batch_width: usize,
}

fn format_memory_bytes(bytes: impl humansize::ToF64 + humansize::Unsigned) -> String {
    humansize::format_size(bytes, humansize::BINARY)
}

#[derive(Clone, Debug, Facet)]
pub struct GgufRequestMemoryReport {
    pub request_id: u64,
    pub phase: String,
    pub input_positions: usize,
    pub generated_tokens: usize,
    pub retained_positions: usize,
    pub occupied_cache_positions: usize,
    pub continuation_capacity: usize,
    pub max_new_tokens: Option<usize>,
    pub replay_count: usize,
}
enum Reply {
    Token { id: usize, text: String },
    Done(Result<GgufGenerationReport>),
    Scored(Result<GgufScoreReport>),
}

struct GenerateJob {
    started: Instant,
    dispatch: tracing::Dispatch,
    span: tracing::Span,
    prompt: GenerationPrompt,
    labels: Option<Vec<String>>,
    options: GgufGenerationOptions,
    stop: CancellationToken,
    replies: mpsc::SyncSender<Reply>,
}

enum GenerationPrompt {
    Text(String),
    Parts(Vec<GgufPromptPart>),
}

enum Command {
    Generate(GenerateJob),
    ConfigureProjector {
        projector: GgufProjectorOptions,
        reply: mpsc::SyncSender<Result<()>>,
    },
    MemoryReport {
        reply: mpsc::SyncSender<Result<GgufMemoryReport>>,
    },
    Shutdown,
}

struct Owner {
    commands: mpsc::SyncSender<Command>,
    thread: Mutex<Option<thread::JoinHandle<()>>>,
    audit: GgufAudit,
}

#[derive(Debug)]
struct GenerationCancelled {
    reason: String,
}
impl std::fmt::Display for GenerationCancelled {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "GGUF generation cancelled: {}", self.reason)
    }
}
impl std::error::Error for GenerationCancelled {}

#[derive(Debug)]
struct GenerationTimedOut;
impl std::fmt::Display for GenerationTimedOut {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("GGUF generation timed out at a cooperative boundary")
    }
}
impl std::error::Error for GenerationTimedOut {}

#[must_use]
pub fn is_generation_cancelled_error(error: &eyre::Report) -> bool {
    error.downcast_ref::<GenerationCancelled>().is_some()
}

#[must_use]
pub fn is_generation_timeout_error(error: &eyre::Report) -> bool {
    error.downcast_ref::<GenerationTimedOut>().is_some()
}

impl Drop for Owner {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Shutdown);
        if let Ok(thread) = self.thread.get_mut()
            && let Some(thread) = thread.take()
        {
            let _ = thread.join();
        }
    }
}

/// Cloneable Send+Sync facade. GPU data never crosses its owner-thread boundary.
#[derive(Clone)]
pub struct GgufRuntime {
    owner: Arc<Owner>,
}

pub(crate) fn bail_if_cancelled(
    token: &CancellationToken,
) -> std::result::Result<(), teamy_cancellation::CancellationError> {
    if token.is_cancelled() {
        Err(teamy_cancellation::CancellationError::new(
            token
                .cancellation_reason()
                .unwrap_or_else(|| String::from("Operation cancelled")),
        ))
    } else {
        Ok(())
    }
}

impl GgufRuntime {
    pub fn load(options: GgufLoadOptions, cancellation: CancellationToken) -> Result<Self> {
        validate_load(&options)?;
        bail_if_cancelled(&cancellation)?;
        validate_cuda_startup(&options)?;
        let preflight = Self::preflight(options, &cancellation)?;
        Self::load_preflight(preflight, cancellation)
    }

    /// Read/hash/parse artifacts and validate their supported layout without initializing CUDA.
    /// Callers may overlap this CPU work with independent tokenizer/input validation, then join
    /// both before calling `load_preflight`. The original cancellation remains bound to the result.
    pub fn preflight(
        options: GgufLoadOptions,
        cancellation: &CancellationToken,
    ) -> Result<GgufPreflight> {
        prepare_preflight(options, cancellation)
    }

    /// Prepare CUDA on its dedicated owner only after the caller accepts the input/preflight.
    /// Both the preflight's original cancellation and this caller's cancellation are honored.
    pub fn load_preflight(
        preflight: GgufPreflight,
        cancellation: CancellationToken,
    ) -> Result<Self> {
        preflight.check_loading_cancellation(&cancellation)?;
        validate_cuda_startup(&preflight.options)?;
        let (commands, receiver) = mpsc::sync_channel(64);
        let (ready_sender, ready_receiver) = mpsc::sync_channel(1);
        let load_dispatch = tracing::dispatcher::get_default(Clone::clone);
        let load_span = tracing::Span::current();
        let thread = thread::Builder::new()
            .name("teamy-gguf-cuda-owner".into())
            .spawn(move || {
                let projector = preflight.options.projector.clone();
                let device_id = preflight.options.device_id;
                let batch_wait = preflight.options.batch_wait;
                let max_sequences = preflight.options.max_sequences;
                let vram_reserve_bytes = preflight.options.vram_reserve_bytes;
                let prepared = tracing::dispatcher::with_default(&load_dispatch, || {
                    load_span.in_scope(|| prepare(preflight, cancellation))
                });
                // Do not attach future jobs to the request that first loaded this owner.
                drop(load_span);
                drop(load_dispatch);
                match prepared {
                    Ok((session, audit)) => {
                        let vision = multimodal::VisionOwner::new(
                            projector,
                            device_id,
                            audit.embedding_length,
                        );
                        if ready_sender.send(Ok(audit)).is_err() {
                            return;
                        }
                        scheduling::serve(
                            session,
                            vision,
                            receiver,
                            batch_wait,
                            max_sequences,
                            vram_reserve_bytes,
                        );
                    }
                    Err(error) => {
                        let _ = ready_sender.send(Err(error));
                    }
                }
            })
            .wrap_err("Starting native GGUF owner thread failed")?;
        let ready = ready_receiver
            .recv()
            .map_err(|_| eyre!("GGUF owner stopped during preparation"));
        match ready {
            Ok(Ok(audit)) => Ok(Self {
                owner: Arc::new(Owner {
                    commands,
                    thread: Mutex::new(Some(thread)),
                    audit,
                }),
            }),
            other => {
                let _ = thread.join();
                Err(match other {
                    Ok(Err(error)) => error,
                    Err(error) => error,
                    Ok(Ok(_)) => unreachable!(),
                })
            }
        }
    }

    #[must_use]
    pub fn audit(&self) -> &GgufAudit {
        &self.owner.audit
    }

    /// Enable lazy vision on an existing resident language session without reloading weights.
    /// A loaded tower's identity cannot change; acquire the service GPU gate before calling.
    pub fn configure_projector(&self, projector: GgufProjectorOptions) -> Result<()> {
        projector.validate()?;
        let (reply, receiver) = mpsc::sync_channel(1);
        self.owner
            .commands
            .try_send(Command::ConfigureProjector { projector, reply })
            .map_err(|error| eyre!("GGUF owner queue is unavailable or full: {error}"))?;
        receiver
            .recv()
            .map_err(|_| eyre!("GGUF owner stopped while configuring the projector"))?
    }

    /// `rendered_prompt` is a complete template-rendered prompt; no chat-template guess occurs here.
    /// Events are delivered on the caller's thread. They concatenate to the final decoded text;
    /// the final event is buffered until the next token or stop, preserving split UTF-8 sequences.
    pub fn generate_with_events(
        &self,
        rendered_prompt: &str,
        options: GgufGenerationOptions,
        sink: &mut dyn FnMut(usize, &str) -> Result<()>,
    ) -> Result<GgufGenerationReport> {
        options.validate(rendered_prompt)?;
        self.submit_generation(
            GenerationPrompt::Text(rendered_prompt.into()),
            options,
            sink,
        )
    }

    /// Text parts contain complete server-owned chat framing and vision start/end markers.
    /// Images are RGB8 pixels, never paths or reinterpreted prompt text. Text IDs are compared
    /// against `expected_prompt_token_ids`; the report expands image positions to pad IDs.
    pub fn generate_parts_with_events(
        &self,
        parts: &[GgufPromptPart],
        options: GgufGenerationOptions,
        sink: &mut dyn FnMut(usize, &str) -> Result<()>,
    ) -> Result<GgufGenerationReport> {
        multimodal::validate_parts(parts, &options)?;
        if !parts
            .iter()
            .any(|part| matches!(part, GgufPromptPart::Image(_)))
        {
            let text = parts
                .iter()
                .filter_map(|part| match part {
                    GgufPromptPart::Text(text) => Some(text.as_str()),
                    GgufPromptPart::Image(_) => None,
                })
                .collect::<String>();
            return self.generate_with_events(&text, options, sink);
        }
        self.submit_generation(GenerationPrompt::Parts(parts.to_vec()), options, sink)
    }

    /// Schedule scoring through the same resident weights and slots as generation.
    /// Labels are encoded by the verified GGUF vocabulary and must be distinct single tokens.
    pub fn score_parts(
        &self,
        parts: &[GgufPromptPart],
        labels: &[String],
        options: GgufGenerationOptions,
    ) -> Result<GgufScoreReport> {
        multimodal::validate_parts(parts, &options)?;
        ensure!(!labels.is_empty(), "Decision requires at least one label");
        check(&options, &CancellationToken::new(), Instant::now())?;
        let stop = CancellationToken::new();
        let (replies, receiver) = mpsc::sync_channel(8);
        let job = GenerateJob {
            started: Instant::now(),
            dispatch: tracing::dispatcher::get_default(Clone::clone),
            span: tracing::Span::current(),
            prompt: GenerationPrompt::Parts(parts.to_vec()),
            labels: Some(labels.to_vec()),
            options: options.clone(),
            stop: stop.clone(),
            replies,
        };
        self.owner
            .commands
            .try_send(Command::Generate(job))
            .map_err(|error| eyre!("GGUF owner queue is unavailable or full: {error}"))?;
        loop {
            if let Some(cancellation) = &options.cancellation
                && let Err(error) = check_cancellation(cancellation)
            {
                stop.request_cancel("Caller cancelled decision scoring");
                return Err(error);
            }
            match receiver.recv_timeout(Duration::from_millis(100)) {
                Ok(Reply::Scored(result)) => return result,
                Ok(_) => return Err(eyre!("Unexpected generation reply to decision scoring")),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(eyre!("GGUF owner stopped during decision scoring"));
                }
            }
        }
    }

    /// Query at an owner scheduling boundary, including while requests are running.
    pub fn memory_report(&self) -> Result<GgufMemoryReport> {
        let (reply, receiver) = mpsc::sync_channel(1);
        self.owner
            .commands
            .try_send(Command::MemoryReport { reply })
            .map_err(|error| eyre!("GGUF owner queue is unavailable or full: {error}"))?;
        receiver
            .recv()
            .map_err(|_| eyre!("GGUF owner stopped while reporting memory"))?
    }
    fn submit_generation(
        &self,
        prompt: GenerationPrompt,
        options: GgufGenerationOptions,
        sink: &mut dyn FnMut(usize, &str) -> Result<()>,
    ) -> Result<GgufGenerationReport> {
        check(&options, &CancellationToken::new(), Instant::now())?;
        let stop = CancellationToken::new();
        let (replies, receiver) = mpsc::sync_channel(8);
        let job = GenerateJob {
            started: Instant::now(),
            dispatch: tracing::dispatcher::get_default(Clone::clone),
            span: tracing::Span::current(),
            prompt,
            labels: None,
            options: options.clone(),
            stop: stop.clone(),
            replies,
        };
        self.owner
            .commands
            .try_send(Command::Generate(job))
            .map_err(|error| eyre!("GGUF owner queue is unavailable or full: {error}"))?;
        loop {
            if let Some(cancellation) = &options.cancellation
                && let Err(error) = check_cancellation(cancellation)
            {
                stop.request_cancel("Caller cancelled generation");
                return Err(error);
            }
            match receiver.recv_timeout(Duration::from_millis(100)) {
                Ok(Reply::Token { id, text }) => {
                    if let Err(error) = sink(id, &text) {
                        stop.request_cancel("Generated-token sink failed");
                        return Err(error);
                    }
                }
                Ok(Reply::Done(result)) => return result,
                Ok(Reply::Scored(_)) => return Err(eyre!("Unexpected scoring reply")),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(eyre!("GGUF owner stopped during generation"));
                }
            }
        }
    }
}

fn prepare_preflight(
    options: GgufLoadOptions,
    cancellation: &CancellationToken,
) -> Result<GgufPreflight> {
    let started = Instant::now();
    validate_load(&options)?;
    bail_if_cancelled(cancellation)?;
    // Hold the same ordinary-write exclusion from verification through mapping.
    // This does not protect against privileged writers or pre-existing mappings.
    let mut model_file = open_model_for_verification(&options.model_path)?;
    let model_bytes = model_file.metadata()?.len();
    let (model_sha256, model_identity_verification, verified_mapping) = {
        let _span = tracing::debug_span!("gguf_verify_identity", model_bytes).entered();
        if let Some(expected) = &options.expected_sha256 {
            ensure!(
                expected.len() == 64 && expected.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "Malformed expected GGUF SHA-256"
            );
        }
        if options
            .expected_sha256
            .as_deref()
            .is_some_and(|expected| expected.eq_ignore_ascii_case(ORCA_GGUF_SHA256))
        {
            ensure!(
                model_bytes == ORCA_GGUF_BYTES,
                "GGUF size differs from the frozen identity"
            );
            let mapping = Arc::new(
                MappedRegion::map_file(&options.model_path).map_err(|error| eyre!(error))?,
            );
            let commitment = orca_chunk_commitment();
            let receipt =
                chunk_verification::verify_chunks(mapping.as_slice(), &commitment, cancellation)?;
            tracing::debug!(
                verification = "compiled-sha256-chunks-v1",
                verified_bytes = receipt.verified_bytes,
                verified_chunks = receipt.verified_chunks,
                workers = receipt.worker_count,
                elapsed_ms = receipt.elapsed_ms,
                table_sha256 = %receipt.table_sha256,
                "GGUF every-byte identity verification"
            );
            (
                receipt.expected_whole_sha256,
                "compiled-sha256-chunks-v1".into(),
                Some(mapping),
            )
        } else {
            let sha256 = hash_reader(&mut model_file, cancellation)?;
            if let Some(expected) = &options.expected_sha256 {
                ensure!(
                    sha256.eq_ignore_ascii_case(expected),
                    "GGUF SHA-256 differs from the frozen identity"
                );
            }
            (sha256, "full-sha256".into(), None)
        }
    };
    bail_if_cancelled(cancellation)?;
    let model = {
        let _span = tracing::debug_span!("gguf_load_model", model_bytes).entered();
        LlamaModel::load(&options.model_path).map_err(makepad_error)?
    };
    bail_if_cancelled(cancellation)?;
    ensure!(
        model.architecture == LlamaArchitecture::Qwen35,
        "This slice supports dense qwen35 GGUF architecture only"
    );
    // llama.cpp's public GGUF file-type enumeration identifies Q4_K_M as 15. Mixed F32/F16
    // auxiliary tensors are retained as declared; this is not a claim that every tensor is 4-bit.
    ensure!(
        model.general.file_type == Some(15),
        "This slice requires GGUF Q4_K_M file type 15"
    );
    let config = model
        .qwen35
        .as_ref()
        .ok_or_else(|| eyre!("Missing dense Qwen configuration"))?;
    let main_layers = config.main_block_count().map_err(makepad_error)?;
    let (ignored_mtp_layers, embedding_length, feed_forward_length) = (
        config.nextn_predict_layers,
        config.embedding_length,
        config.feed_forward_length,
    );
    // MTP is intentionally disabled. Weight inventory and CUDA buffers retain GGUF quantization.
    ensure!(!model.load_mtp(), "Unexpected MTP execution policy");
    bail_if_cancelled(cancellation)?;
    Ok(GgufPreflight {
        options,
        cancellation: cancellation.clone(),
        started,
        _model_file: model_file,
        model_bytes,
        model_sha256,
        model_identity_verification,
        verified_mapping,
        model,
        main_layers,
        ignored_mtp_layers,
        embedding_length,
        feed_forward_length,
    })
}

fn prepare(
    preflight: GgufPreflight,
    cancellation: CancellationToken,
) -> Result<(LlamaSession, GgufAudit)> {
    preflight.check_loading_cancellation(&cancellation)?;
    let options = &preflight.options;
    let model = &preflight.model;
    let main_layers = preflight.main_layers;
    let (initial_context, initial_sequences) = scheduling::initial_geometry(
        model,
        preflight.model_bytes,
        options.max_context,
        options.max_sequences,
        options.strict,
        options.vram_reserve_bytes,
    )?;
    let session = {
        let _span = tracing::debug_span!(
            "gguf_prepare_session",
            main_layers,
            max_context = options.max_context,
            prefill_batch_size = options.prefill_batch_size
        )
        .entered();
        let mut stage = "metadata clone and validation".to_owned();
        let mut stage_started = Instant::now();
        let mut progress = |name: &str, fraction: f64| {
            let name = if name.starts_with("load llm upload") || name.starts_with("load llm gguf") {
                "load llm upload"
            } else if name.starts_with("load llm compile") {
                "load llm compile"
            } else {
                name
            };
            if stage != name {
                if !stage.is_empty() {
                    tracing::debug!(
                        stage,
                        elapsed_ms = stage_started.elapsed().as_secs_f64() * 1000.0,
                        "GGUF session preparation phase"
                    );
                }
                stage = name.to_owned();
                stage_started = Instant::now();
                tracing::trace!(stage, fraction, "GGUF session preparation progress");
            }
        };
        let config = LlamaSessionConfig {
            max_context: Some(initial_context),
            max_sequences: initial_sequences,
            prefill_batch_size: options.prefill_batch_size,
            spec_draft_max: 0,
            ..LlamaSessionConfig::default()
        };
        let session = if let Some(mapping) = &preflight.verified_mapping {
            LlamaSession::from_model_with_mapped_weights_and_progress(
                model,
                config,
                mapping.clone(),
                &mut progress,
            )
        } else {
            LlamaSession::from_model_with_progress(model, config, &mut progress)
        }
        .map_err(makepad_error)?;
        tracing::debug!(
            stage,
            elapsed_ms = stage_started.elapsed().as_secs_f64() * 1000.0,
            "GGUF session preparation phase"
        );
        session
    };
    preflight.check_loading_cancellation(&cancellation)?;
    let actual_device_name = session.device_name();
    ensure!(
        actual_device_name != "metal",
        "CUDA was requested but Metal was selected"
    );
    let audit = GgufAudit {
        provider: "makepad-native-cuda-gguf".into(),
        source_revision: MAKEPAD_REVISION.into(),
        model_sha256: preflight.model_sha256.clone(),
        model_identity_verification: preflight.model_identity_verification.clone(),
        model_bytes: preflight.model_bytes,
        architecture: model.architecture.name().into(),
        gguf_file_type: model.general.file_type,
        main_layers,
        ignored_mtp_layers: preflight.ignored_mtp_layers,
        embedding_length: preflight.embedding_length,
        feed_forward_length: preflight.feed_forward_length,
        requested_device_id: options.device_id,
        actual_device_name,
        quantized_weight_residency: true,
        cpu_fallback: false,
        max_context: initial_context,
        prefill_batch_size: options.prefill_batch_size,
        load_ms: preflight.started.elapsed().as_secs_f64() * 1000.0,
    };
    tracing::debug!(device = %audit.actual_device_name, architecture = %audit.architecture,
        "Resident GGUF CUDA session prepared");
    Ok((session, audit))
}

fn validate_prompt_identity(actual: &[usize], expected: Option<&[usize]>) -> Result<()> {
    if let Some(expected) = expected {
        ensure!(
            actual == expected,
            "GGUF prompt token IDs differ from the independently encoded prompt; GPU prefill rejected"
        );
    }
    Ok(())
}

fn check(
    options: &GgufGenerationOptions,
    stop: &CancellationToken,
    started: Instant,
) -> Result<()> {
    check_cancellation(stop)?;
    if let Some(token) = &options.cancellation {
        check_cancellation(token)?;
    }
    if let Some(timeout) = options.timeout
        && started.elapsed() >= timeout
    {
        return Err(eyre::Report::new(GenerationTimedOut));
    }
    Ok(())
}

fn check_cancellation(token: &CancellationToken) -> Result<()> {
    if token.is_cancelled() {
        return Err(eyre::Report::new(GenerationCancelled {
            reason: token
                .cancellation_reason()
                .unwrap_or_else(|| "Cancellation requested".into()),
        }));
    }
    Ok(())
}

fn validate_load(options: &GgufLoadOptions) -> Result<()> {
    validate_context_tokens(options.max_context)?;
    ensure!(
        (1..=256).contains(&options.prefill_batch_size)
            && options.device_id >= 0
            && options.max_sequences > 0,
        "Invalid GGUF context, prefill batch size or device ordinal"
    );
    if let Some(projector) = &options.projector {
        projector.validate()?;
    }
    Ok(())
}

fn validate_cuda_startup(options: &GgufLoadOptions) -> Result<()> {
    // Makepad reads device selection from process environment and would write a cuBLAS setting
    // when absent. Require startup configuration; this adapter never mutates that environment.
    ensure!(
        cfg!(any(target_os = "windows", target_os = "linux")),
        "This adapter requires native CUDA on Windows or Linux"
    );
    ensure!(
        configured_device()? == options.device_id,
        "Requested device differs from MAKEPAD_LLAMA_CUDA_DEVICE (default 0); configure it before process startup"
    );
    ensure!(
        matches!(
            std::env::var("CUBLAS_WORKSPACE_CONFIG").as_deref(),
            Ok(":4096:8" | ":16:8")
        ),
        "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8 before process startup"
    );
    Ok(())
}

fn validate_generation(prompt: &str, options: &GgufGenerationOptions) -> Result<()> {
    ensure!(
        !prompt.is_empty() && options.max_new_tokens.is_none_or(|tokens| tokens > 0),
        "Empty prompt or invalid generation token bound"
    );
    ensure!(
        options.timeout.is_none_or(|duration| !duration.is_zero())
            && options.temperature.is_finite()
            && options.temperature >= 0.0
            && options.top_p.is_finite()
            && options.top_p > 0.0
            && options.top_p <= 1.0,
        "Invalid generation timeout or sampling parameters"
    );
    Ok(())
}

fn configured_device() -> Result<i32> {
    match std::env::var("MAKEPAD_LLAMA_CUDA_DEVICE") {
        Ok(value) => {
            let device: i32 = value
                .parse()
                .wrap_err("Invalid MAKEPAD_LLAMA_CUDA_DEVICE")?;
            ensure!(device >= 0, "CUDA ordinal must be nonnegative");
            Ok(device)
        }
        Err(std::env::VarError::NotPresent) => Ok(0),
        Err(error) => Err(eyre!(error)),
    }
}

fn makepad_error(error: impl std::error::Error + Send + Sync + 'static) -> eyre::Report {
    gpu_resource_error::classify(eyre::Report::new(error))
}

fn open_model_for_verification(path: &Path) -> Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(1); // FILE_SHARE_READ
    }
    options.open(path).wrap_err("Opening local GGUF failed")
}

fn orca_chunk_commitment() -> chunk_verification::TrustedChunkCommitment<'static> {
    chunk_verification::TrustedChunkCommitment {
        version: chunk_verification::CHUNK_TABLE_VERSION,
        chunk_bytes: chunk_verification::DEFAULT_CHUNK_BYTES,
        total_bytes: ORCA_GGUF_BYTES,
        whole_sha256: ORCA_GGUF_SHA256,
        table_sha256: ORCA_CHUNK_TABLE_SHA256,
        digests: ORCA_CHUNK_DIGESTS,
    }
}

fn hash_reader(file: &mut File, cancellation: &CancellationToken) -> Result<String> {
    let mut digest = Sha256::new();
    let mut bytes = vec![0; 1024 * 1024];
    let mut read_duration = Duration::ZERO;
    let mut digest_duration = Duration::ZERO;
    let mut total_bytes = 0u64;
    loop {
        bail_if_cancelled(cancellation)?;
        let read_started = Instant::now();
        let read = file.read(&mut bytes)?;
        read_duration += read_started.elapsed();
        if read == 0 {
            break;
        }
        let digest_started = Instant::now();
        digest.update(&bytes[..read]);
        digest_duration += digest_started.elapsed();
        total_bytes += read as u64;
    }
    tracing::debug!(
        total_bytes,
        read_ms = read_duration.as_secs_f64() * 1000.0,
        digest_ms = digest_duration.as_secs_f64() * 1000.0,
        "GGUF identity verification phases"
    );
    Ok(format!("{:x}", digest.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_memory_byte_field_has_a_human_string_sibling() {
        use facet::{Type, UserType};
        let Type::User(UserType::Struct(structure)) = GgufMemoryReport::SHAPE.ty else {
            panic!("Expected a memory report struct")
        };
        let byte_fields: Vec<_> = structure
            .fields
            .iter()
            .filter(|field| field.effective_name().ends_with("_bytes"))
            .collect();
        assert_eq!(byte_fields.len(), 13);
        for field in byte_fields {
            let prefix = field.effective_name().strip_suffix("_bytes").unwrap();
            let name = format!("{prefix}_human");
            let human = structure
                .fields
                .iter()
                .find(|candidate| candidate.effective_name() == name)
                .unwrap_or_else(|| panic!("{} is missing {name}", field.effective_name()));
            assert_eq!(
                human.shape().id,
                String::SHAPE.id,
                "{name} must be a string"
            );
        }
    }

    #[test]
    fn human_memory_sizes_use_binary_units_and_handle_zero_and_large_values() {
        assert_eq!(format_memory_bytes(0usize), "0 B");
        assert_eq!(format_memory_bytes(1024usize), "1 KiB");
        assert_eq!(format_memory_bytes(24u64 << 30), "24 GiB");
        let exact = u64::MAX;
        assert_eq!(format_memory_bytes(exact), "16 EiB");
        assert_eq!(exact, 18_446_744_073_709_551_615);
    }

    #[test]
    fn frozen_orca_chunk_table_matches_the_compiled_canonical_commitment() {
        let table = orca_chunk_commitment();
        assert_eq!(ORCA_CHUNK_DIGESTS.len(), 1002 * 32);
        assert_eq!(
            chunk_verification::canonical_table_sha256(
                table.version,
                table.chunk_bytes,
                table.total_bytes,
                table.whole_sha256,
                table.digests,
            )
            .unwrap(),
            ORCA_CHUNK_TABLE_SHA256
        );
    }
    #[test]
    fn gguf_load_constructors_use_the_shared_prefill_default() {
        assert_eq!(DEFAULT_PREFILL_TOKENS, 64);
        for options in [
            GgufLoadOptions::new("example.gguf".into()),
            GgufLoadOptions::orca_qwen_q4("example.gguf".into()),
        ] {
            assert_eq!(options.prefill_batch_size, DEFAULT_PREFILL_TOKENS);
        }
    }
    #[test]
    fn configured_context_has_explicit_allocation_bounds() {
        assert_eq!(
            GgufLoadOptions::new("example.gguf".into()).max_context,
            8192
        );
        for context in [1, 127, 128, 1024, 8192, 32768, 262144, 524288] {
            validate_context_tokens(context).unwrap();
        }
        for context in [0, u32::MAX] {
            assert!(validate_context_tokens(context).is_err());
        }
    }
    #[test]
    fn facade_is_send_and_sync() {
        fn assert_traits<T: Send + Sync>() {}
        assert_traits::<GgufRuntime>();
        assert_traits::<GgufPreflight>();
    }

    #[test]
    fn artifact_preflight_rejects_invalid_bounds_before_file_access() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("no-such-model.gguf");
        let mut options = GgufLoadOptions::new(missing.clone());
        options.max_context = 0;
        let error = GgufRuntime::preflight(options, &CancellationToken::new()).unwrap_err();
        assert!(error.to_string().contains("--context-tokens"));
        let mut options = GgufLoadOptions::new(missing.clone());
        options.prefill_batch_size = 0;
        let error = GgufRuntime::preflight(options, &CancellationToken::new()).unwrap_err();
        assert!(error.to_string().contains("prefill batch size"));
        let mut options = GgufLoadOptions::new(missing);
        options.device_id = -1;
        let error = GgufRuntime::preflight(options, &CancellationToken::new()).unwrap_err();
        assert!(error.to_string().contains("device ordinal"));
    }

    #[test]
    fn artifact_preflight_honors_cancellation_before_file_access_or_cuda() {
        let directory = tempfile::tempdir().unwrap();
        let options = GgufLoadOptions::new(directory.path().join("no-such-model.gguf"));
        let cancellation = CancellationToken::new();
        cancellation.request_cancel("artifact preflight fixture cancelled");
        let error = GgufRuntime::preflight(options, &cancellation).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("artifact preflight fixture cancelled")
        );
    }
    #[test]
    fn prompt_identity_rejects_any_token_or_order_mismatch() {
        assert!(validate_prompt_identity(&[1, 2], Some(&[1, 2])).is_ok());
        assert!(validate_prompt_identity(&[1, 2], None).is_ok());
        assert!(validate_prompt_identity(&[1, 2], Some(&[2, 1])).is_err());
        assert!(validate_prompt_identity(&[1, 2], Some(&[1])).is_err());
    }
    #[test]
    fn validates_bounds_without_loading_artifacts() {
        let mut options = GgufLoadOptions::new(PathBuf::from("fixture.gguf"));
        assert!(validate_load(&options).is_ok());
        options.max_context = 0;
        assert!(validate_load(&options).is_err());
        let mut generation = GgufGenerationOptions::default();
        assert!(generation.validate("fixture").is_ok());
        generation.temperature = f32::NAN;
        assert!(generation.validate("fixture").is_err());
    }
    #[test]
    fn public_preflight_rejects_invalid_requests_without_a_runtime() {
        let mut options = GgufGenerationOptions::default();
        assert!(options.validate("").is_err());
        options.timeout = Some(Duration::ZERO);
        assert!(options.validate("fixture").is_err());
        options.timeout = Some(Duration::from_millis(1));
        assert!(options.validate("fixture").is_ok());
        options.max_new_tokens = Some(4097);
        assert!(options.validate("fixture").is_ok());
    }
    #[test]
    fn cancellation_stops_at_boundary() {
        let token = CancellationToken::new();
        token.request_cancel("fixture stop");
        let error = check(&GgufGenerationOptions::default(), &token, Instant::now()).unwrap_err();
        assert!(is_generation_cancelled_error(&error));
    }
    #[test]
    fn timeout_is_observed_without_sleeping() {
        let options = GgufGenerationOptions {
            timeout: Some(Duration::from_millis(1)),
            ..Default::default()
        };
        let error = check(
            &options,
            &CancellationToken::new(),
            Instant::now() - Duration::from_secs(1),
        )
        .unwrap_err();
        assert!(is_generation_timeout_error(&error));
    }

    #[test]
    fn typed_errors_survive_the_owner_message_boundary() {
        let (sender, receiver) = mpsc::sync_channel(1);
        thread::spawn(move || {
            sender
                .send(Reply::Done(Err(eyre::Report::new(GenerationCancelled {
                    reason: "fixture stop".into(),
                }))))
                .unwrap()
        })
        .join()
        .unwrap();
        let Reply::Done(result) = receiver.recv().unwrap() else {
            panic!("Expected completion")
        };
        assert!(is_generation_cancelled_error(&result.unwrap_err()));
    }
}
