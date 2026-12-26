pub use teamy_llm_makepad_gguf::{
    DEFAULT_CONTEXT_TOKENS, DEFAULT_PREFILL_TOKENS, validate_context_tokens,
};

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard};
use std::time::{Duration, Instant};

use teamy_cancellation::CancellationToken;
use teamy_llm_burn_qwen35::burn_backend::{BurnLlmSupportState, inspect_burn_runtime_support};
use teamy_llm_burn_qwen35::burn_text::{
    BurnTextGenerationOptions, CachedBurnTextCudaRuntime,
    GenerationEventSink as BackendGenerationEventSink,
    generate_with_cached_burn_text_runtime_to_sink,
    inspect_top_tokens_with_cached_burn_text_runtime, is_generation_cancelled_error,
    is_generation_timeout_error, load_cached_burn_text_cuda_runtime,
    score_continuation_with_cached_burn_text_runtime, validate_burn_generation_request,
    verify_required_cuda_runtime,
};
use teamy_llm_burn_qwen35::model::{
    DEFAULT_LLM_MODEL_NAME, LlmModelArtifacts, LlmModelPreparationState,
    inspect_model_dir_with_tokenizer_validation, inspect_model_files,
    list_known_llm_model_statuses, prepare_burn_text_runtime_bundle, prepare_known_llm_model,
    render_model_report, resolve_llm_model_dir,
};
use teamy_llm_burn_qwen35::paths::{AppHome, CacheHome};
use teamy_llm_burn_qwen35::runtime::render_qwen_single_turn_prompt;
use teamy_llm_core::{
    GenerateEvent, GenerateRequest, GenerateResult, ModelLocationStatus, ModelPreparationState,
    ModelReport, ModelSelector, ModelStatus, PrepareEvent, PrepareModelRequest, PrepareModelResult,
    ServiceError, ServiceErrorKind, ServiceHealth, ThinkingMode,
};
pub use teamy_llm_makepad_gguf::ORCA_MODEL_NAME;
use teamy_llm_makepad_gguf::{
    GgufGenerationOptions, GgufLoadOptions, GgufPreflight, GgufPromptPart, GgufRuntime,
};

mod backend_model_info;
mod conversation;
mod cpu_preflight;
pub mod decision;
mod model_defaults;
mod qwen_chat;
pub mod request_logs;
pub mod runtime_status;
mod token_count;
mod tokenizer_cache;
pub mod video;
mod vision_input;
mod vision_projector;

pub use backend_model_info::BackendModelInfo;
pub use model_defaults::ModelDefaultInfo;
pub use token_count::TokenCountResult;

/// Live resident allocations; inspecting memory never loads a model.
#[derive(Clone, Debug, facet::Facet)]
pub struct ResidentMemoryReport {
    pub version: u32,
    pub model: Option<String>,
    pub gguf: Option<teamy_llm_makepad_gguf::GgufMemoryReport>,
}

pub trait GenerateEventSink {
    fn send(&mut self, event: GenerateEvent) -> Result<(), ServiceError>;
}

/// Parameters for a local CUDA next-token candidate inspection.
#[derive(Clone, Debug)]
pub struct TopTokensRequest {
    pub selector: ModelSelector,
    pub system_prompt: Option<String>,
    pub user_prompt: String,
    pub thinking_mode: ThinkingMode,
    /// Uses `user_prompt` unchanged rather than rendering the normal Qwen chat envelope.
    pub raw_prompt: bool,
    /// Preserves an already-tokenized prompt for diagnostic continuation without re-tokenizing.
    pub prompt_token_ids: Option<Vec<u32>>,
    pub top_k: usize,
}

/// One decoded candidate from a local CUDA next-token inspection.
#[derive(Clone, Debug, PartialEq)]
pub struct TopToken {
    pub token_id: u32,
    pub text: String,
    pub logit: f32,
}

/// Next-token candidates and the exact prompt rendered for their inspection.
#[derive(Clone, Debug, PartialEq)]
pub struct TopTokensResult {
    pub rendered_prompt: String,
    pub input_token_ids: Vec<u32>,
    pub input_token_count: usize,
    pub top_tokens: Vec<TopToken>,
}

/// Parameters for ranking candidate continuations by the local model's conditional likelihood.
#[derive(Clone, Debug)]
pub struct RankContinuationsRequest {
    pub selector: ModelSelector,
    pub system_prompt: Option<String>,
    pub user_prompt: String,
    pub thinking_mode: ThinkingMode,
    pub raw_prompt: bool,
    pub candidates: Vec<String>,
}

/// One candidate ranked by length-normalized causal likelihood.
#[derive(Clone, Debug, PartialEq)]
pub struct RankedContinuation {
    pub candidate: String,
    pub token_count: usize,
    pub total_log_probability: f64,
    pub mean_log_probability: f64,
    pub mean_negative_log_likelihood: f64,
    pub perplexity: f64,
}

/// Candidate rankings and the prompt used to score them.
#[derive(Clone, Debug, PartialEq)]
pub struct RankContinuationsResult {
    pub rendered_prompt: String,
    pub prompt_token_count: usize,
    pub rankings: Vec<RankedContinuation>,
}

impl<F> GenerateEventSink for F
where
    F: FnMut(GenerateEvent) -> Result<(), ServiceError>,
{
    fn send(&mut self, event: GenerateEvent) -> Result<(), ServiceError> {
        self(event)
    }
}

#[derive(Clone)]
pub struct TeamyLlmService {
    app_home: AppHome,
    cache_home: CacheHome,
    inspected_models: Arc<Mutex<HashMap<PathBuf, LlmModelArtifacts>>>,
    cached_burn_runtimes: Arc<Mutex<HashMap<PathBuf, Arc<CachedBurnTextCudaRuntime>>>>,
    cached_gguf_runtimes: Arc<Mutex<HashMap<PathBuf, Arc<GgufRuntime>>>>,
    cached_tokenizers: tokenizer_cache::TokenizerCache,
    // Shared Qwen calls hold read leases. Backend replacement and legacy numerical
    // owners hold a write lease so weights cannot be replaced under active lanes.
    gpu_queue: Arc<RwLock<()>>,
    scheduling: Arc<Mutex<SchedulingConfig>>,
    generation_queues: Arc<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>>,
    decision_actor: decision::DecisionActor,
    onevision_cache: Option<PathBuf>,
}

#[derive(Clone, Copy)]
struct SchedulingConfig {
    max_concurrent: u32,
    batch_wait: Duration,
    vram_reserve_bytes: u64,
    prefill_tokens: usize,
}

impl Default for SchedulingConfig {
    fn default() -> Self {
        Self {
            max_concurrent: 1,
            batch_wait: Duration::ZERO,
            vram_reserve_bytes: 1 << 30,
            prefill_tokens: DEFAULT_PREFILL_TOKENS,
        }
    }
}

struct GgufLease<'a> {
    runtime: Arc<GgufRuntime>,
    loaded: bool,
    _access: RwLockReadGuard<'a, ()>,
}

impl TeamyLlmService {
    /// Bound each prefill scheduling quantum. Larger chunks change kernel shapes and rounding.
    pub fn configure_prefill(&self, tokens: usize) -> Result<(), ServiceError> {
        if !(1..=256).contains(&tokens) {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "prefill tokens must be between 1 and 256 for the current kernel layout",
            ));
        }
        let _exclusive = self.lock_gpu_queue(None)?;
        if !self
            .cached_gguf_runtimes
            .lock()
            .map_err(map_poison)?
            .is_empty()
        {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "configure prefill before loading a resident model",
            ));
        }
        self.scheduling.lock().map_err(map_poison)?.prefill_tokens = tokens;
        Ok(())
    }

    /// Keep explicit GPU headroom for other desktop applications and allocator uncertainty.
    pub fn configure_vram_reserve(&self, bytes: u64) -> Result<(), ServiceError> {
        let _exclusive = self.lock_gpu_queue(None)?;
        if !self
            .cached_gguf_runtimes
            .lock()
            .map_err(map_poison)?
            .is_empty()
        {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "configure the VRAM reserve before loading a resident model",
            ));
        }
        self.scheduling
            .lock()
            .map_err(map_poison)?
            .vram_reserve_bytes = bytes;
        Ok(())
    }
    pub async fn memory_report(&self) -> Result<ResidentMemoryReport, ServiceError> {
        let service = self.clone();
        tokio::task::spawn_blocking(move || {
            let _access = service.gpu_queue.try_read().map_err(|_| {
                ServiceError::new(
                    ServiceErrorKind::BackendUnavailable,
                    "Memory inspection unavailable while an exclusive numerical owner is busy",
                )
            })?;
            let runtime = service
                .cached_gguf_runtimes
                .lock()
                .map_err(map_poison)?
                .values()
                .next()
                .cloned();
            match runtime {
                Some(runtime) => Ok(ResidentMemoryReport {
                    version: 1,
                    model: Some(ORCA_MODEL_NAME.into()),
                    gguf: Some(runtime.memory_report().map_err(map_internal_error)?),
                }),
                None => Ok(ResidentMemoryReport {
                    version: 1,
                    model: None,
                    gguf: None,
                }),
            }
        })
        .await
        .map_err(|error| {
            ServiceError::new(
                ServiceErrorKind::Internal,
                format!("memory report worker failed: {error}"),
            )
        })?
    }

    pub fn new(app_home: AppHome, cache_home: CacheHome) -> Self {
        let gpu_queue = Arc::new(RwLock::new(()));
        let decision_actor = decision::DecisionActor::new(app_home.clone(), gpu_queue.clone());
        Self {
            app_home,
            cache_home,
            inspected_models: Arc::new(Mutex::new(HashMap::new())),
            cached_burn_runtimes: Arc::new(Mutex::new(HashMap::new())),
            cached_gguf_runtimes: Arc::new(Mutex::new(HashMap::new())),
            cached_tokenizers: tokenizer_cache::TokenizerCache::default(),
            gpu_queue,
            scheduling: Arc::new(Mutex::new(SchedulingConfig::default())),
            decision_actor,
            onevision_cache: None,
            generation_queues: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn from_default_dirs() -> Result<Self, ServiceError> {
        let app_home = AppHome::resolve().map_err(map_internal_error)?;
        let cache_home = CacheHome::resolve().map_err(map_internal_error)?;
        Ok(Self::new(app_home, cache_home))
    }

    /// Configure the numerical owner before prewarming or accepting clients.
    pub fn configure_scheduling(
        &self,
        max_concurrent: usize,
        batch_wait_ms: u64,
    ) -> Result<(), ServiceError> {
        let max_concurrent = u32::try_from(max_concurrent).map_err(|_| {
            ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "concurrency exceeds the backend's u32 slot representation",
            )
        })?;
        if max_concurrent == 0 {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "concurrency must be positive",
            ));
        }
        let _access = self.lock_gpu_queue(None)?;
        if !self
            .cached_gguf_runtimes
            .lock()
            .map_err(map_poison)?
            .is_empty()
        {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "configure scheduling before loading resident models",
            ));
        }
        let mut scheduling = self.scheduling.lock().map_err(map_poison)?;
        scheduling.max_concurrent = max_concurrent;
        scheduling.batch_wait = Duration::from_millis(batch_wait_ms);
        Ok(())
    }

    /// Dispatch finite choices without constructing a second copy of Qwen weights.
    pub async fn decide_json(
        &self,
        config: decision::DecisionConfig,
        request: String,
        cancellation: CancellationToken,
    ) -> Result<decision::DecideOutput, ServiceError> {
        if !decision::is_qwen_request(&config, request.as_bytes())
            .map_err(map_invalid_request_error)?
        {
            return self
                .decision_actor
                .evaluate_json(config, request, cancellation)
                .await;
        }
        let service = self.clone();
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let span = tracing::Span::current();
        tokio::task::spawn_blocking(move || {
            tracing::dispatcher::with_default(&dispatch, || {
                span.in_scope(|| service.decide_qwen(config, request, cancellation))
            })
        })
        .await
        .map_err(|error| {
            ServiceError::new(
                ServiceErrorKind::Internal,
                format!("Qwen decision worker failed: {error}"),
            )
        })?
    }

    #[tracing::instrument(level = "debug", name = "llm_qwen_decide", skip_all)]
    fn decide_qwen(
        &self,
        config: decision::DecisionConfig,
        request: String,
        cancellation: CancellationToken,
    ) -> Result<decision::DecideOutput, ServiceError> {
        check_cancelled(Some(&cancellation))?;
        let prepared = decision::prepare_qwen_request(&config, request.as_bytes())
            .map_err(map_invalid_request_error)?;
        let model_dir = self.resolve_model_dir(&ModelSelector::managed(&prepared.model))?;
        let artifacts = self.inspect_gguf_files(&model_dir)?;
        let input = vision_input::decode_content(&prepared.content, Some(&cancellation))?;
        let parts = qwen_chat::render_orca_qwen_parts(None, input, ThinkingMode::Direct)?;
        let projector = prepared
            .content
            .contains_images()
            .then(|| vision_projector::options(&artifacts.root))
            .transpose()?;
        let resident = self.acquire_gguf_runtime(
            &artifacts,
            config.context_tokens,
            config.strict,
            Some(&cancellation),
        )?;
        if let Some(projector) = projector {
            resident
                .runtime
                .configure_projector(projector)
                .map_err(map_generation_error)?;
        }
        let load_ms = if resident.loaded {
            resident.runtime.audit().load_ms
        } else {
            0.0
        };
        let mut timings = Vec::with_capacity(config.repeat);
        let mut final_report = None;
        for _ in 0..config.repeat {
            check_cancelled(Some(&cancellation))?;
            let started = Instant::now();
            let report = resident
                .runtime
                .score_parts(
                    &parts,
                    &prepared.labels,
                    GgufGenerationOptions {
                        max_new_tokens: None,
                        strict: config.strict,
                        context_tokens: config.context_tokens,
                        cancellation: Some(cancellation.clone()),
                        ..Default::default()
                    },
                )
                .map_err(map_generation_error)?;
            timings.push(started.elapsed().as_secs_f64() * 1000.0);
            final_report = Some(report);
        }
        let report = final_report.ok_or_else(|| {
            ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "decision repeat must be positive",
            )
        })?;
        prepared
            .finish(
                report.label_logits.into_iter().map(f64::from).collect(),
                report.label_token_ids,
                report.prompt_token_count,
                report.image_token_count,
                load_ms,
                timings,
            )
            .map_err(map_generation_error)
    }

    #[must_use]
    pub fn health(&self) -> ServiceHealth {
        ServiceHealth {
            service_name: "teamy-llm-service".to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            backend: "burn-qwen35,makepad-gguf-cuda".to_owned(),
            ready: true,
        }
    }

    pub fn list_models(&self) -> Result<Vec<ModelStatus>, ServiceError> {
        let statuses = list_known_llm_model_statuses(&self.app_home, &self.cache_home)
            .map_err(map_internal_error)?;
        Ok(statuses.into_iter().map(map_model_status).collect())
    }

    /// Report the explicit preference or the existing registered/built-in fallback.
    pub fn default_model(&self) -> Result<ModelDefaultInfo, ServiceError> {
        model_defaults::default_model(&self.app_home, &self.cache_home)
    }

    /// Select an existing, compatible managed model without changing registration order.
    pub fn set_default_model(&self, model: &str) -> Result<ModelDefaultInfo, ServiceError> {
        model_defaults::set_default_model(&self.app_home, &self.cache_home, model)
    }

    /// Observe this process's selected generation cache without loading weights.
    pub fn generation_residency(
        &self,
        selector: &ModelSelector,
    ) -> Result<(String, String, bool), ServiceError> {
        let root = self.resolve_model_dir(selector)?;
        let artifacts = self.inspect_artifacts(&root)?;
        let native = artifacts.metadata.model_name == ORCA_MODEL_NAME;
        let resident = if native {
            self.cached_gguf_runtimes
                .lock()
                .map_err(map_poison)?
                .contains_key(&root)
        } else {
            self.cached_burn_runtimes
                .lock()
                .map_err(map_poison)?
                .contains_key(&root)
        };
        Ok((
            artifacts.metadata.model_name.clone(),
            if native {
                "makepad-gguf-cuda"
            } else {
                "burn-qwen35"
            }
            .into(),
            resident,
        ))
    }

    pub fn inspect_model(&self, selector: ModelSelector) -> Result<ModelReport, ServiceError> {
        let model_dir = self.resolve_model_dir(&selector)?;
        let mut artifacts = self.inspect_artifacts(&model_dir)?;
        // One prepared-capability value drives both structured output and its
        // human-readable details, even when on-disk metadata predates preparation.
        if artifacts.metadata.model_name == ORCA_MODEL_NAME {
            artifacts.metadata.supports_vision = vision_projector::options(&artifacts.root).is_ok();
        }
        let burn_support = inspect_burn_runtime_support(&artifacts).map_err(map_internal_error)?;
        Ok(ModelReport {
            model_root: artifacts.root.display().to_string(),
            display_name: artifacts.metadata.display_name.clone(),
            family: artifacts.metadata.family.clone(),
            architecture: artifacts.metadata.architecture.clone(),
            quantization: artifacts.metadata.quantization.clone(),
            supports_tool_calling: artifacts.metadata.supports_tool_calling,
            supports_vision: artifacts.metadata.supports_vision,
            burn_support_state: format!("{:?}", burn_support.state),
            details: render_model_report(&artifacts),
        })
    }

    pub async fn prepare_model(
        &self,
        request: PrepareModelRequest,
        mut events: impl FnMut(PrepareEvent) -> Result<(), ServiceError>,
    ) -> Result<PrepareModelResult, ServiceError> {
        events(PrepareEvent::Started {
            model: request.model.clone(),
        })?;
        let prepared = prepare_known_llm_model(
            &self.app_home,
            &self.cache_home,
            &request.model,
            request.overwrite,
            request.include_mmproj,
            request.download_main_model_file,
        )
        .await
        .map_err(map_internal_error)?;
        self.cached_tokenizers
            .invalidate(&prepared.artifacts.tokenizer_path)
            .map_err(map_internal_error)?;
        // Preparation changed the files even if a later observer or export fails.
        // Publish the new artifact snapshot and discard resident runtimes before callbacks.
        self.inspected_models
            .lock()
            .map_err(|_| {
                ServiceError::new(ServiceErrorKind::Internal, "model cache mutex poisoned")
            })?
            .insert(prepared.artifacts.root.clone(), prepared.artifacts.clone());
        self.cached_burn_runtimes
            .lock()
            .map_err(|_| {
                ServiceError::new(
                    ServiceErrorKind::Internal,
                    "Burn runtime cache mutex poisoned",
                )
            })?
            .remove(&prepared.artifacts.root);
        self.cached_gguf_runtimes
            .lock()
            .map_err(|_| {
                ServiceError::new(
                    ServiceErrorKind::Internal,
                    "GGUF runtime cache mutex poisoned",
                )
            })?
            .remove(&prepared.artifacts.root);
        events(PrepareEvent::ModelPrepared {
            model_dir: prepared.managed_dir.display().to_string(),
        })?;
        if request.export_burn_text {
            events(PrepareEvent::BurnTextExportStarted)?;
            let artifacts = prepared.artifacts.clone();
            let overwrite = request.overwrite;
            let burn_text_dtype = request.burn_text_dtype.clone();
            let message = tokio::task::spawn_blocking(move || {
                prepare_burn_text_runtime_bundle(&artifacts, overwrite, burn_text_dtype.as_deref())
            })
            .await
            .map_err(|error| {
                ServiceError::new(
                    ServiceErrorKind::Internal,
                    format!("Burn text export task failed: {error}"),
                )
            })?
            .map_err(map_internal_error)?;
            events(PrepareEvent::BurnTextExportCompleted { message })?;
        }
        let model_dir = prepared.managed_dir.display().to_string();
        events(PrepareEvent::Completed {
            model_dir: model_dir.clone(),
        })?;
        Ok(PrepareModelResult {
            model_dir,
            registered_model_dirs: prepared
                .registered_model_dirs
                .iter()
                .map(|path| path.display().to_string())
                .collect(),
            registration_warning: prepared.registration_warning,
        })
    }

    pub fn generate(
        &self,
        request: GenerateRequest,
        sink: &mut impl GenerateEventSink,
    ) -> Result<GenerateResult, ServiceError> {
        self.generate_with_cancellation(request, None, sink)
    }

    #[tracing::instrument(level = "debug", name = "llm_generate", skip_all)]
    pub fn generate_with_cancellation(
        &self,
        mut request: GenerateRequest,
        cancellation_token: Option<CancellationToken>,
        sink: &mut impl GenerateEventSink,
    ) -> Result<GenerateResult, ServiceError> {
        check_cancelled(cancellation_token.as_ref())?;
        conversation::validate(&request)?;
        if request.max_new_tokens == Some(0) || request.timeout_ms == Some(0) {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "Generation token limit and timeout must be greater than zero",
            ));
        }
        if let Some(context) = request.context_tokens {
            teamy_llm_makepad_gguf::validate_context_tokens(context)
                .map_err(map_invalid_request_error)?;
        }
        let image_parts = if let Some(content) = request.user_content.take() {
            content
                .validate()
                .map_err(|message| ServiceError::new(ServiceErrorKind::InvalidRequest, message))?;
            if !request.user_prompt.is_empty() {
                return Err(ServiceError::new(
                    ServiceErrorKind::InvalidRequest,
                    "user-prompt and user-content are mutually exclusive",
                ));
            }
            if content.contains_images() {
                Some(vision_input::decode_content(
                    &content,
                    cancellation_token.as_ref(),
                )?)
            } else {
                request.user_prompt = content
                    .parts
                    .into_iter()
                    .map(|part| match part {
                        teamy_llm_core::GenerateContentPart::Text { text } => text,
                        _ => unreachable!("Text-only content"),
                    })
                    .collect();
                None
            }
        } else {
            None
        };
        if request.user_prompt.is_empty() && image_parts.is_none() {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "Prompt is empty",
            ));
        }
        let model_dir = self.resolve_model_dir(&request.selector)?;
        check_cancelled(cancellation_token.as_ref())?;
        let artifacts = self.inspect_artifacts(&model_dir)?;
        if artifacts.metadata.model_name == ORCA_MODEL_NAME {
            return self.generate_gguf(request, cancellation_token, &artifacts, image_parts, sink);
        }
        let _gpu_guard = self.lock_gpu_queue(cancellation_token.as_ref())?;
        let queue = self.queue_for_model(&model_dir)?;
        let _queue_guard = {
            let _span = tracing::debug_span!("llm_wait_model_queue").entered();
            queue.lock().map_err(|_| {
                ServiceError::new(
                    ServiceErrorKind::Internal,
                    "model generation queue mutex poisoned",
                )
            })?
        };

        check_cancelled(cancellation_token.as_ref())?;
        if image_parts.is_some() {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "This provider accepts text only; image templates require the Orca GGUF model",
            ));
        }
        if request.context_tokens.is_some() && request.conversation.is_none() {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "--context-tokens is supported by the Orca GGUF provider; legacy Burn context is unchanged",
            ));
        }
        {
            let _span = tracing::debug_span!("llm_cuda_preflight").entered();
            verify_required_cuda_runtime().map_err(map_generation_error)?;
        }
        let burn_support = inspect_burn_runtime_support(&artifacts).map_err(map_internal_error)?;
        if burn_support.state != BurnLlmSupportState::Ready {
            return Err(ServiceError::new(
                ServiceErrorKind::ModelNotPrepared,
                format!(
                    "model at {} is not ready for Burn generation: {}",
                    artifacts.root.display(),
                    burn_support.reason
                ),
            ));
        }
        sink.send(GenerateEvent::Started {
            model_dir: artifacts.root.display().to_string(),
        })?;
        let mut rendered = render_qwen_single_turn_prompt(
            request.system_prompt.as_deref(),
            &request.user_prompt,
            request.thinking_mode,
        );
        rendered.prompt = conversation::insert_history(
            rendered.prompt,
            request.conversation.as_ref(),
            &request.user_prompt,
            request.thinking_mode,
        );
        sink.send(GenerateEvent::RenderedPrompt {
            prompt: rendered.prompt.clone(),
        })?;
        let token_ids = {
            let _span = tracing::debug_span!("llm_tokenize").entered();
            self.tokenize_prompt(&artifacts.tokenizer_path, &rendered.prompt)?
        };
        let bounded_completion = conversation::completion_limit(&request, token_ids.len())?;
        tracing::debug!(prompt_tokens = token_ids.len(), "prompt tokenized");
        validate_burn_generation_request(
            &artifacts,
            token_ids.len(),
            bounded_completion,
            request.strict || request.conversation.is_some(),
        )
        .map_err(map_invalid_request_error)?;
        check_cancelled(cancellation_token.as_ref())?;
        let cached_runtime = self.cached_burn_runtime(&artifacts)?;
        check_cancelled(cancellation_token.as_ref())?;
        let options = BurnTextGenerationOptions {
            max_new_tokens: bounded_completion.unwrap_or(usize::MAX),
            strict: request.strict || request.conversation.is_some(),
            generation_timeout: request.timeout_ms.map(Duration::from_millis),
            cancellation_token,
        };
        let mut backend_sink = ServiceBackendSink { sink };
        let report = generate_with_cached_burn_text_runtime_to_sink(
            &cached_runtime,
            &artifacts,
            &token_ids,
            &options,
            &mut backend_sink,
        )
        .map_err(map_generation_error)?;
        sink.send(GenerateEvent::Completed {
            generated_text: report.generated_text.clone(),
        })?;
        Ok(GenerateResult {
            rendered_prompt: rendered.prompt,
            generated_token_ids: report.generated_token_ids,
            generated_text: report.generated_text,
        })
    }

    /// Return the highest next-token logits from the configured local CUDA model.
    ///
    /// Unless `raw_prompt` is set, the prompt is rendered with the same Qwen template and thinking
    /// mode as normal generation.
    pub fn inspect_top_tokens(
        &self,
        request: TopTokensRequest,
    ) -> Result<TopTokensResult, ServiceError> {
        let _gpu_guard = self.lock_gpu_queue(None)?;
        if request.top_k == 0 {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "top-k must be at least 1",
            ));
        }
        verify_required_cuda_runtime().map_err(map_generation_error)?;
        let model_dir = self.resolve_model_dir(&request.selector)?;
        let queue = self.queue_for_model(&model_dir)?;
        let _queue_guard = queue.lock().map_err(|_| {
            ServiceError::new(
                ServiceErrorKind::Internal,
                "model generation queue mutex poisoned",
            )
        })?;

        let artifacts = self.inspect_artifacts(&model_dir)?;
        let burn_support = inspect_burn_runtime_support(&artifacts).map_err(map_internal_error)?;
        if burn_support.state != BurnLlmSupportState::Ready {
            return Err(ServiceError::new(
                ServiceErrorKind::ModelNotPrepared,
                format!(
                    "model at {} is not ready for Burn top-token inspection: {}",
                    artifacts.root.display(),
                    burn_support.reason
                ),
            ));
        }
        if request.raw_prompt && request.system_prompt.is_some() {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "--raw-prompt cannot be combined with a system prompt",
            ));
        }
        let (rendered_prompt, token_ids) = if let Some(token_ids) = request.prompt_token_ids {
            if token_ids.is_empty() {
                return Err(ServiceError::new(
                    ServiceErrorKind::InvalidRequest,
                    "pre-tokenized top-token inspection requires at least one prompt token",
                ));
            }
            (request.user_prompt, token_ids)
        } else {
            let rendered_prompt = if request.raw_prompt {
                request.user_prompt
            } else {
                render_qwen_single_turn_prompt(
                    request.system_prompt.as_deref(),
                    &request.user_prompt,
                    request.thinking_mode,
                )
                .prompt
            };
            let token_ids = self.tokenize_prompt(&artifacts.tokenizer_path, &rendered_prompt)?;
            (rendered_prompt, token_ids)
        };
        let cached_runtime = self.cached_burn_runtime(&artifacts)?;
        let candidates = inspect_top_tokens_with_cached_burn_text_runtime(
            &cached_runtime,
            &token_ids,
            request.top_k,
        )
        .map_err(map_generation_error)?;
        let tokenizer = self
            .cached_tokenizers
            .get(&artifacts.tokenizer_path)
            .map_err(map_invalid_request_error)?;
        let top_tokens = candidates
            .into_iter()
            .map(|candidate| {
                let token_id = u32::try_from(candidate.token_id).map_err(|_| {
                    ServiceError::new(
                        ServiceErrorKind::Internal,
                        format!("Token id {} exceeded u32 range", candidate.token_id),
                    )
                })?;
                let text = tokenizer.decode(&[token_id], false).map_err(|error| {
                    ServiceError::new(ServiceErrorKind::Internal, error.to_string())
                })?;
                Ok(TopToken {
                    token_id,
                    text,
                    logit: candidate.logit,
                })
            })
            .collect::<Result<Vec<_>, ServiceError>>()?;
        Ok(TopTokensResult {
            rendered_prompt,
            input_token_count: token_ids.len(),
            input_token_ids: token_ids,
            top_tokens,
        })
    }

    /// Rank candidate continuations by their length-normalized conditional likelihood.
    pub fn rank_continuations(
        &self,
        request: RankContinuationsRequest,
    ) -> Result<RankContinuationsResult, ServiceError> {
        let _gpu_guard = self.lock_gpu_queue(None)?;
        if request.candidates.is_empty() {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "rank command requires at least one candidate continuation",
            ));
        }
        if request.raw_prompt && request.system_prompt.is_some() {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "--raw-prompt cannot be combined with a system prompt",
            ));
        }
        verify_required_cuda_runtime().map_err(map_generation_error)?;
        let model_dir = self.resolve_model_dir(&request.selector)?;
        let queue = self.queue_for_model(&model_dir)?;
        let _queue_guard = queue.lock().map_err(|_| {
            ServiceError::new(
                ServiceErrorKind::Internal,
                "model generation queue mutex poisoned",
            )
        })?;

        let artifacts = self.inspect_artifacts(&model_dir)?;
        let burn_support = inspect_burn_runtime_support(&artifacts).map_err(map_internal_error)?;
        if burn_support.state != BurnLlmSupportState::Ready {
            return Err(ServiceError::new(
                ServiceErrorKind::ModelNotPrepared,
                format!(
                    "model at {} is not ready for Burn continuation ranking: {}",
                    artifacts.root.display(),
                    burn_support.reason
                ),
            ));
        }
        let rendered_prompt = if request.raw_prompt {
            request.user_prompt
        } else {
            render_qwen_single_turn_prompt(
                request.system_prompt.as_deref(),
                &request.user_prompt,
                request.thinking_mode,
            )
            .prompt
        };
        let prompt_token_ids = self.tokenize_prompt(&artifacts.tokenizer_path, &rendered_prompt)?;
        let tokenizer = self
            .cached_tokenizers
            .get(&artifacts.tokenizer_path)
            .map_err(map_invalid_request_error)?;
        let cached_runtime = self.cached_burn_runtime(&artifacts)?;
        let mut rankings = Vec::with_capacity(request.candidates.len());
        for candidate in request.candidates {
            let candidate_ids = tokenizer
                .encode(candidate.as_str(), false)
                .map_err(|error| {
                    ServiceError::new(ServiceErrorKind::InvalidRequest, error.to_string())
                })?
                .get_ids()
                .to_vec();
            if candidate_ids.is_empty() {
                return Err(ServiceError::new(
                    ServiceErrorKind::InvalidRequest,
                    format!("candidate {:?} produced no tokens", candidate),
                ));
            }
            let score = score_continuation_with_cached_burn_text_runtime(
                &cached_runtime,
                &prompt_token_ids,
                &candidate_ids,
            )
            .map_err(map_generation_error)?;
            rankings.push(RankedContinuation {
                candidate,
                token_count: score.token_count,
                total_log_probability: score.total_log_probability,
                mean_log_probability: score.mean_log_probability,
                mean_negative_log_likelihood: score.mean_negative_log_likelihood,
                perplexity: score.perplexity,
            });
        }
        rankings.sort_by(|left, right| {
            left.mean_negative_log_likelihood
                .total_cmp(&right.mean_negative_log_likelihood)
                .then_with(|| left.candidate.cmp(&right.candidate))
        });
        Ok(RankContinuationsResult {
            rendered_prompt,
            prompt_token_count: prompt_token_ids.len(),
            rankings,
        })
    }

    fn resolve_model_dir(&self, selector: &ModelSelector) -> Result<PathBuf, ServiceError> {
        if selector.model.is_none()
            && selector.model_dir.is_none()
            && let Some(model_dir) =
                model_defaults::explicit_model_dir(&self.app_home, &self.cache_home)?
        {
            return Ok(model_dir);
        }
        resolve_llm_model_dir(
            &self.app_home,
            &self.cache_home,
            selector.model.as_deref(),
            selector.model_dir.as_deref().map(Path::new),
        )
        .map_err(map_internal_error)
    }

    fn lock_gpu_queue(
        &self,
        cancellation: Option<&CancellationToken>,
    ) -> Result<std::sync::RwLockWriteGuard<'_, ()>, ServiceError> {
        let _span = tracing::debug_span!("llm_wait_gpu_queue").entered();
        loop {
            check_cancelled(cancellation)?;
            match self.gpu_queue.try_write() {
                Ok(guard) => return Ok(guard),
                Err(std::sync::TryLockError::WouldBlock) => {
                    std::thread::sleep(Duration::from_millis(20))
                }
                Err(std::sync::TryLockError::Poisoned(_)) => {
                    return Err(ServiceError::new(
                        ServiceErrorKind::Internal,
                        "GPU queue mutex poisoned",
                    ));
                }
            }
        }
    }

    fn read_gpu_access(
        &self,
        cancellation: Option<&CancellationToken>,
    ) -> Result<RwLockReadGuard<'_, ()>, ServiceError> {
        let _span = tracing::debug_span!("llm_wait_shared_gpu_access").entered();
        loop {
            check_cancelled(cancellation)?;
            match self.gpu_queue.try_read() {
                Ok(access) => return Ok(access),
                Err(std::sync::TryLockError::WouldBlock) => {
                    std::thread::sleep(Duration::from_millis(10))
                }
                Err(std::sync::TryLockError::Poisoned(error)) => return Err(map_poison(error)),
            }
        }
    }

    /// Cache initialization is exclusive; each submitted job holds a shared lease
    /// until completion so another backend cannot evict active numerical state.
    fn acquire_gguf_runtime(
        &self,
        artifacts: &LlmModelArtifacts,
        context: Option<u32>,
        strict: bool,
        cancellation: Option<&CancellationToken>,
    ) -> Result<GgufLease<'_>, ServiceError> {
        let mut loaded = false;
        loop {
            let access = self.read_gpu_access(cancellation)?;
            let runtime = self
                .cached_gguf_runtimes
                .lock()
                .map_err(map_poison)?
                .get(&artifacts.root)
                .cloned();
            if let Some(runtime) = runtime {
                tracing::debug!(loaded, "using shared resident Qwen weights");
                return Ok(GgufLease {
                    runtime,
                    loaded,
                    _access: access,
                });
            }
            drop(access);
            let _exclusive = self.lock_gpu_queue(cancellation)?;
            if self
                .cached_gguf_runtimes
                .lock()
                .map_err(map_poison)?
                .contains_key(&artifacts.root)
            {
                continue;
            }
            // Validate both CPU artifacts before evicting an unrelated resident
            // model. A bad tokenizer or cancelled read need not disturb the GPU.
            let prepared = self.preflight_gguf(artifacts, context, strict, cancellation)?;
            self.cached_burn_runtimes
                .lock()
                .map_err(map_poison)?
                .clear();
            self.cached_gguf_runtimes
                .lock()
                .map_err(map_poison)?
                .clear();
            let _span =
                tracing::debug_span!("llm_load_runtime", provider = "makepad-gguf-cuda").entered();
            let runtime = Arc::new(
                GgufRuntime::load_preflight(prepared, cancellation.cloned().unwrap_or_default())
                    .map_err(map_generation_error)?,
            );
            let audit = runtime.audit();
            tracing::debug!(device = %audit.actual_device_name, model_bytes = audit.model_bytes,
                load_ms = audit.load_ms, "resident Qwen model loaded for shared scheduling");
            self.cached_gguf_runtimes
                .lock()
                .map_err(map_poison)?
                .insert(artifacts.root.clone(), runtime);
            loaded = true;
        }
    }

    fn generate_gguf(
        &self,
        request: GenerateRequest,
        cancellation: Option<CancellationToken>,
        artifacts: &LlmModelArtifacts,
        image_parts: Option<Vec<GgufPromptPart>>,
        sink: &mut impl GenerateEventSink,
    ) -> Result<GenerateResult, ServiceError> {
        sink.send(GenerateEvent::Started {
            model_dir: artifacts.root.display().to_string(),
        })?;
        let mixed_parts = image_parts
            .map(|parts| {
                qwen_chat::render_orca_qwen_parts(
                    request.system_prompt.as_deref(),
                    parts,
                    request.thinking_mode,
                )
            })
            .transpose()?;
        let projector = mixed_parts
            .as_ref()
            .map(|_| vision_projector::options(&artifacts.root))
            .transpose()?;
        let mut image_token_count = 0usize;
        let rendered = if let Some(parts) = &mixed_parts {
            let projector = projector.as_ref().expect("Mixed prompt has projector");
            let mut rendered = String::new();
            for part in parts {
                match part {
                    GgufPromptPart::Text(text) => rendered.push_str(text),
                    GgufPromptPart::Image(image) => {
                        let count = projector
                            .image_token_count_for_dimensions(image.width, image.height)
                            .map_err(map_invalid_request_error)?;
                        image_token_count =
                            image_token_count.checked_add(count).ok_or_else(|| {
                                ServiceError::new(
                                    ServiceErrorKind::InvalidRequest,
                                    "Image token count overflow",
                                )
                            })?;
                        rendered.push_str(&"<|image_pad|>".repeat(count));
                    }
                }
            }
            rendered
        } else {
            qwen_chat::render_orca_qwen_single_turn_prompt(
                request.system_prompt.as_deref(),
                &request.user_prompt,
                request.thinking_mode,
            )
        };
        let rendered = conversation::insert_history(
            rendered,
            request.conversation.as_ref(),
            &request.user_prompt,
            request.thinking_mode,
        );
        let mut generation_options = GgufGenerationOptions {
            max_new_tokens: request.max_new_tokens,
            context_tokens: request.context_tokens,
            strict: request.strict,
            timeout: request.timeout_ms.map(Duration::from_millis),
            cancellation: cancellation.clone(),
            ..Default::default()
        };
        generation_options
            .validate(&rendered)
            .map_err(map_invalid_request_error)?;
        sink.send(GenerateEvent::RenderedPrompt {
            prompt: rendered.clone(),
        })?;
        let expected_prompt_token_ids: Vec<usize> = {
            let _span =
                tracing::debug_span!("llm_tokenize", provider = "makepad-gguf-cuda").entered();
            let ids = if let Some(parts) = &mixed_parts {
                let mut ids = Vec::new();
                for part in parts {
                    if let GgufPromptPart::Text(text) = part {
                        ids.extend(self.tokenize_prompt(&artifacts.tokenizer_path, text)?);
                    }
                }
                ids
            } else {
                self.tokenize_prompt(&artifacts.tokenizer_path, &rendered)?
            };
            ids.into_iter().map(|id| id as usize).collect()
        };
        tracing::debug!(prompt_tokens = expected_prompt_token_ids.len(), image_token_count,
            context_tokens = ?request.context_tokens, max_new_tokens = ?request.max_new_tokens,
            strict = request.strict, "submitting generation to resident scheduler");
        generation_options.max_new_tokens =
            conversation::completion_limit(&request, expected_prompt_token_ids.len())?;
        if let Some(chat) = &request.conversation {
            generation_options.context_tokens = Some(chat.context_tokens);
            generation_options.strict = true;
        }
        generation_options.expected_prompt_token_ids = Some(expected_prompt_token_ids);
        let resident = self.acquire_gguf_runtime(
            artifacts,
            generation_options.context_tokens,
            generation_options.strict,
            cancellation.as_ref(),
        )?;
        let runtime = &resident.runtime;
        if let Some(projector) = projector {
            runtime
                .configure_projector(projector)
                .map_err(map_generation_error)?;
        }
        let mut token_sink = |token_id, text: &str| {
            sink.send(GenerateEvent::Token {
                token_id,
                text: text.to_owned(),
            })
            .map_err(|error| eyre::eyre!(error.to_string()))
        };
        let report = match &mixed_parts {
            Some(parts) => {
                runtime.generate_parts_with_events(parts, generation_options, &mut token_sink)
            }
            None => runtime.generate_with_events(&rendered, generation_options, &mut token_sink),
        }
        .map_err(map_generation_error)?;
        tracing::debug!(prompt_tokens = report.prompt_token_count, image_tokens = report.image_token_count,
            generated_tokens = report.generated_token_ids.len(), prefill_ms = report.prefill_ms,
            decode_ms = report.decode_ms, stop_reason = %report.stop_reason, "GGUF generation completed");
        sink.send(GenerateEvent::Completed {
            generated_text: report.generated_text.clone(),
        })?;
        Ok(GenerateResult {
            rendered_prompt: rendered,
            generated_token_ids: report.generated_token_ids,
            generated_text: report.generated_text,
        })
    }

    fn tokenize_prompt(&self, path: &Path, prompt: &str) -> Result<Vec<u32>, ServiceError> {
        let tokenizer = self
            .cached_tokenizers
            .get(path)
            .map_err(map_invalid_request_error)?;
        let encoded = tokenizer.encode(prompt, true).map_err(|error| {
            ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                format!("Failed to tokenize rendered prompt: {error}"),
            )
        })?;
        Ok(encoded.get_ids().to_vec())
    }

    fn cached_burn_runtime(
        &self,
        artifacts: &LlmModelArtifacts,
    ) -> Result<Arc<CachedBurnTextCudaRuntime>, ServiceError> {
        self.cached_gguf_runtimes
            .lock()
            .map_err(|_| {
                ServiceError::new(
                    ServiceErrorKind::Internal,
                    "GGUF runtime cache mutex poisoned",
                )
            })?
            .clear();
        self.cached_burn_runtimes
            .lock()
            .map_err(|_| {
                ServiceError::new(
                    ServiceErrorKind::Internal,
                    "Burn runtime cache mutex poisoned",
                )
            })?
            .retain(|root, _| root == &artifacts.root);
        let cached = self
            .cached_burn_runtimes
            .lock()
            .map_err(|_| {
                ServiceError::new(
                    ServiceErrorKind::Internal,
                    "Burn runtime cache mutex poisoned",
                )
            })?
            .get(&artifacts.root)
            .cloned();
        if let Some(cached) = cached {
            tracing::debug!(model_dir = %artifacts.root.display(), "reusing cached Burn CUDA runtime");
            return Ok(cached);
        }

        let _span = tracing::debug_span!("llm_load_runtime").entered();
        tracing::debug!(model_dir = %artifacts.root.display(), "loading Burn CUDA runtime into service cache");
        let loaded =
            Arc::new(load_cached_burn_text_cuda_runtime(artifacts).map_err(map_generation_error)?);
        let mut runtimes = self.cached_burn_runtimes.lock().map_err(|_| {
            ServiceError::new(
                ServiceErrorKind::Internal,
                "Burn runtime cache mutex poisoned",
            )
        })?;
        Ok(runtimes
            .entry(artifacts.root.clone())
            .or_insert_with(|| loaded.clone())
            .clone())
    }

    /// Look up a validated entry or inspect the directory structure only. First
    /// use validates the tokenizer alongside the GGUF weights, before caching.
    fn inspect_gguf_files(&self, model_dir: &Path) -> Result<LlmModelArtifacts, ServiceError> {
        let cached = self
            .inspected_models
            .lock()
            .map_err(map_poison)?
            .get(model_dir)
            .cloned();
        let artifacts = match cached {
            Some(artifacts) => artifacts,
            None => inspect_model_files(model_dir).map_err(|error| {
                ServiceError::new(ServiceErrorKind::ModelNotPrepared, error.to_string())
            })?,
        };
        if artifacts.metadata.model_name != ORCA_MODEL_NAME {
            return Err(ServiceError::new(
                ServiceErrorKind::ModelNotPrepared,
                "Qwen decisions require the Orca GGUF model",
            ));
        }
        Ok(artifacts)
    }

    fn preflight_gguf(
        &self,
        artifacts: &LlmModelArtifacts,
        context_tokens: Option<u32>,
        strict: bool,
        cancellation: Option<&CancellationToken>,
    ) -> Result<GgufPreflight, ServiceError> {
        let mut options = GgufLoadOptions::orca_qwen_q4(artifacts.model_path.clone());
        let scheduling = *self.scheduling.lock().map_err(map_poison)?;
        options.max_sequences = scheduling.max_concurrent;
        options.batch_wait = scheduling.batch_wait;
        options.vram_reserve_bytes = scheduling.vram_reserve_bytes;
        options.prefill_batch_size = scheduling.prefill_tokens;
        options.strict = strict;
        if let Some(context) = context_tokens {
            options.max_context = context;
        }
        let token = cancellation
            .map(CancellationToken::child_token)
            .unwrap_or_default();
        let validate_tokenizer = || {
            self.cached_tokenizers
                .validate(&artifacts.tokenizer_path)
                .map_err(|error| {
                    ServiceError::new(ServiceErrorKind::ModelNotPrepared, error.to_string())
                })
        };
        let worker_token = token.clone();
        let preflight = cpu_preflight::validate_with_preflight(
            &token,
            move || GgufRuntime::preflight(options, &worker_token).map_err(map_generation_error),
            validate_tokenizer,
        )?;
        check_cancelled(Some(&token))?;
        self.inspected_models
            .lock()
            .map_err(map_poison)?
            .insert(artifacts.root.clone(), artifacts.clone());
        Ok(preflight)
    }

    fn inspect_artifacts(&self, model_dir: &Path) -> Result<LlmModelArtifacts, ServiceError> {
        let cache_key = model_dir.to_path_buf();
        if let Some(artifacts) = self
            .inspected_models
            .lock()
            .map_err(|_| {
                ServiceError::new(ServiceErrorKind::Internal, "model cache mutex poisoned")
            })?
            .get(&cache_key)
            .cloned()
        {
            return Ok(artifacts);
        }
        let artifacts = inspect_model_dir_with_tokenizer_validation(model_dir, |path| {
            self.cached_tokenizers.validate(path)
        })
        .map_err(|error| {
            ServiceError::new(ServiceErrorKind::ModelNotPrepared, error.to_string())
        })?;
        self.inspected_models
            .lock()
            .map_err(|_| {
                ServiceError::new(ServiceErrorKind::Internal, "model cache mutex poisoned")
            })?
            .insert(cache_key, artifacts.clone());
        Ok(artifacts)
    }

    fn queue_for_model(&self, model_dir: &Path) -> Result<Arc<Mutex<()>>, ServiceError> {
        let mut queues = self.generation_queues.lock().map_err(|_| {
            ServiceError::new(ServiceErrorKind::Internal, "queue map mutex poisoned")
        })?;
        Ok(queues
            .entry(model_dir.to_path_buf())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .clone())
    }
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

fn check_cancelled(cancellation_token: Option<&CancellationToken>) -> Result<(), ServiceError> {
    let Some(cancellation_token) = cancellation_token else {
        return Ok(());
    };
    bail_if_cancelled(cancellation_token)
        .map_err(|error| ServiceError::new(ServiceErrorKind::Cancelled, error.to_string()))
}

fn map_poison<T>(_: std::sync::PoisonError<T>) -> ServiceError {
    ServiceError::new(
        ServiceErrorKind::Internal,
        "GPU residency state lock poisoned",
    )
}

struct ServiceBackendSink<'a, S: GenerateEventSink> {
    sink: &'a mut S,
}

impl<S: GenerateEventSink> BackendGenerationEventSink for ServiceBackendSink<'_, S> {
    fn generated_token(&mut self, token_id: usize, text: &str) -> eyre::Result<()> {
        self.sink
            .send(GenerateEvent::Token {
                token_id,
                text: text.to_owned(),
            })
            .map_err(|error| eyre::eyre!(error.to_string()))
    }
}

fn map_model_status(
    status: teamy_llm_burn_qwen35::model::LlmModelPreparationStatus,
) -> ModelStatus {
    ModelStatus {
        model_name: status.model_name,
        state: match status.state {
            LlmModelPreparationState::Missing => ModelPreparationState::Missing,
            LlmModelPreparationState::DownloadedUnprocessed => {
                ModelPreparationState::DownloadedUnprocessed
            }
            LlmModelPreparationState::Compatible => ModelPreparationState::Compatible,
        },
        locations: status
            .locations
            .into_iter()
            .map(|location| ModelLocationStatus {
                label: location.label,
                path: location.path.display().to_string(),
                exists: location.exists,
                compatible: location.compatible,
            })
            .collect(),
    }
}

fn map_invalid_request_error(error: eyre::Report) -> ServiceError {
    ServiceError::new(ServiceErrorKind::InvalidRequest, error.to_string())
}

fn map_internal_error(error: eyre::Report) -> ServiceError {
    ServiceError::new(ServiceErrorKind::Internal, error.to_string())
}

fn map_generation_error(error: eyre::Report) -> ServiceError {
    if teamy_llm_makepad_gguf::is_gpu_resource_exhausted(&error) {
        ServiceError::new(
            ServiceErrorKind::GpuResourceExhausted,
            "GPU allocation or VRAM capacity check failed",
        )
    } else if is_generation_timeout_error(&error)
        || teamy_llm_makepad_gguf::is_generation_timeout_error(&error)
    {
        ServiceError::new(ServiceErrorKind::Timeout, error.to_string())
    } else if is_generation_cancelled_error(&error)
        || teamy_llm_makepad_gguf::is_generation_cancelled_error(&error)
        || error.to_string().contains("Cancelled")
        || error.to_string().contains("cancelled")
    {
        ServiceError::new(ServiceErrorKind::Cancelled, error.to_string())
    } else {
        ServiceError::new(ServiceErrorKind::BackendUnavailable, error.to_string())
    }
}

pub fn default_prepare_request(model: Option<String>) -> PrepareModelRequest {
    PrepareModelRequest {
        model: model.unwrap_or_else(|| DEFAULT_LLM_MODEL_NAME.to_owned()),
        overwrite: false,
        include_mmproj: false,
        export_burn_text: false,
        burn_text_dtype: None,
        download_main_model_file: true,
    }
}

#[cfg(test)]
mod queue_tests {
    use super::*;
    #[test]
    fn qwen_rejects_unverified_artifacts_before_populating_caches_or_allocating_cuda() {
        use teamy_llm_burn_qwen35::model::{
            HF_CONFIG_FILE_NAME, TOKENIZER_CONFIG_FILE_NAME, TOKENIZER_FILE_NAME, known_llm_model,
            write_model_metadata,
        };
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let service =
            TeamyLlmService::new(AppHome(root.join("app")), CacheHome(root.join("cache")));
        let model = known_llm_model(ORCA_MODEL_NAME).unwrap();
        std::fs::write(root.join(model.model_file_name), b"truncated fixture").unwrap();
        std::fs::write(root.join(HF_CONFIG_FILE_NAME), b"{}").unwrap();
        std::fs::write(root.join(TOKENIZER_CONFIG_FILE_NAME), b"{}").unwrap();
        let tokenizer = root.join(TOKENIZER_FILE_NAME);
        std::fs::write(&tokenizer, b"invalid JSON").unwrap();
        write_model_metadata(root, model, false).unwrap();

        let reject = |kind| {
            let files = service.inspect_gguf_files(root).unwrap();
            assert!(service.inspected_models.lock().unwrap().is_empty());
            let error = match service.acquire_gguf_runtime(&files, Some(1024), true, None) {
                Ok(_) => panic!("fixture unexpectedly loaded"),
                Err(error) => error,
            };
            assert_eq!(error.kind, kind);
            assert!(service.inspected_models.lock().unwrap().is_empty());
            assert!(service.cached_gguf_runtimes.lock().unwrap().is_empty());
        };
        reject(ServiceErrorKind::ModelNotPrepared);
        // Fix only the tokenizer. The GGUF must still fail its frozen size check.
        tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default())
            .save(&tokenizer, false)
            .unwrap();
        reject(ServiceErrorKind::BackendUnavailable);
    }

    #[test]
    fn prefill_default_and_explicit_configuration_have_stable_precedence() {
        let temp = tempfile::tempdir().unwrap();
        let service = TeamyLlmService::new(
            AppHome(temp.path().join("app")),
            CacheHome(temp.path().join("cache")),
        );
        assert_eq!(service.scheduling.lock().unwrap().prefill_tokens, 64);
        service.configure_prefill(16).unwrap();
        service.configure_scheduling(2, 0).unwrap();
        for invalid in [0, 257] {
            assert!(service.configure_prefill(invalid).is_err());
            assert_eq!(service.scheduling.lock().unwrap().prefill_tokens, 16);
        }
        service.configure_prefill(DEFAULT_PREFILL_TOKENS).unwrap();
        assert_eq!(service.scheduling.lock().unwrap().prefill_tokens, 64);
    }
    #[test]
    fn invalid_generation_bounds_fail_before_model_or_gpu_access() {
        let temp = tempfile::tempdir().unwrap();
        let service = TeamyLlmService::new(
            AppHome(temp.path().join("app")),
            CacheHome(temp.path().join("cache")),
        );
        for (max_new_tokens, timeout_ms) in [(0, None), (1, Some(0))] {
            let request = GenerateRequest {
                conversation: None,
                selector: ModelSelector::default(),
                system_prompt: None,
                user_prompt: "Synthetic prompt".into(),
                user_content: None,
                thinking_mode: ThinkingMode::Direct,
                max_new_tokens: Some(max_new_tokens),
                timeout_ms,
                context_tokens: None,
                strict: false,
            };
            let error = service
                .generate(request, &mut |_| {
                    panic!("Invalid request reached model events")
                })
                .unwrap_err();
            assert_eq!(error.kind, ServiceErrorKind::InvalidRequest);
        }
        assert!(!temp.path().join("app").exists());
        assert!(!temp.path().join("cache").exists());
    }
    #[test]
    fn waiting_request_cancels_without_waiting_for_another_generation() {
        let temp = tempfile::tempdir().unwrap();
        let service = TeamyLlmService::new(
            AppHome(temp.path().join("app")),
            CacheHome(temp.path().join("cache")),
        );
        let guard = service.lock_gpu_queue(None).unwrap();
        let cancellation = CancellationToken::new();
        let queued_service = service.clone();
        let queued_token = cancellation.clone();
        let (sender, receiver) = std::sync::mpsc::channel();
        let waiting = std::thread::spawn(move || {
            let result = queued_service.lock_gpu_queue(Some(&queued_token)).map(drop);
            sender.send(result).unwrap();
        });
        std::thread::sleep(Duration::from_millis(40));
        cancellation.request_cancel("queue test");
        let outcome = receiver.recv_timeout(Duration::from_secs(1));
        // Always release before asserting, including the failure case, to avoid hanging this test.
        drop(guard);
        waiting.join().unwrap();
        assert_eq!(
            outcome.unwrap().unwrap_err().kind,
            ServiceErrorKind::Cancelled
        );
    }

    #[test]
    fn qwen_read_leases_share_access_and_exclude_backend_replacement() {
        let temp = tempfile::tempdir().unwrap();
        let service = TeamyLlmService::new(
            AppHome(temp.path().join("app")),
            CacheHome(temp.path().join("cache")),
        );
        let first = service.read_gpu_access(None).unwrap();
        let second = service.read_gpu_access(None).unwrap();
        assert!(service.gpu_queue.try_write().is_err());
        drop(first);
        assert!(service.gpu_queue.try_write().is_err());
        drop(second);
        assert!(service.gpu_queue.try_write().is_ok());
    }

    #[test]
    fn cancelled_shared_request_does_not_wait_for_exclusive_owner() {
        let temp = tempfile::tempdir().unwrap();
        let service = TeamyLlmService::new(
            AppHome(temp.path().join("app")),
            CacheHome(temp.path().join("cache")),
        );
        let exclusive = service.lock_gpu_queue(None).unwrap();
        let cancellation = CancellationToken::new();
        cancellation.request_cancel("synthetic cancellation");
        assert_eq!(
            service
                .read_gpu_access(Some(&cancellation))
                .unwrap_err()
                .kind,
            ServiceErrorKind::Cancelled
        );
        drop(exclusive);
    }
}

#[cfg(feature = "vox")]
pub mod vox_api;

#[cfg(test)]
mod routine_logging_tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    #[derive(Clone)]
    struct Sink(Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for Sink {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    fn capture(level: tracing::Level) -> String {
        let bytes = Arc::new(Mutex::new(Vec::new()));
        let sink = Sink(bytes.clone());
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(level)
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
            .with_writer(move || sink.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            let service =
                TeamyLlmService::new(AppHome("unused".into()), CacheHome("unused".into()));
            let request = GenerateRequest {
                conversation: None,
                selector: ModelSelector::default(),
                system_prompt: None,
                user_prompt: String::new(),
                user_content: None,
                thinking_mode: teamy_llm_core::ThinkingMode::Direct,
                max_new_tokens: Some(1),
                timeout_ms: None,
                context_tokens: None,
                strict: false,
            };
            let error = service
                .generate_with_cancellation(request, None, &mut |_event| Ok(()))
                .unwrap_err();
            assert!(error.to_string().contains("empty"));
        });
        String::from_utf8(bytes.lock().unwrap().clone()).unwrap()
    }
    #[test]
    fn actual_generation_entry_span_is_quiet_at_info_and_retains_debug_close_timing() {
        let info = capture(tracing::Level::INFO);
        assert!(!info.contains("llm_generate"));
        assert!(!info.contains("close"));
        let debug = capture(tracing::Level::DEBUG);
        assert!(debug.contains("llm_generate"));
        assert!(debug.contains("time.busy"));
        assert!(debug.contains("time.idle"));
    }
}

#[cfg(test)]
mod failure_mapping_tests {
    use super::*;
    #[test]
    fn typed_allocation_survives_service_mapping_without_raw_details() {
        let error = eyre::eyre!("FAKE_ARG_SECRET FAKE_ENV_SECRET")
            .wrap_err(teamy_llm_makepad_gguf::GpuResourceExhausted);
        let mapped = map_generation_error(error);
        assert_eq!(mapped.kind, ServiceErrorKind::GpuResourceExhausted);
        assert!(!mapped.message.contains("SECRET"));
        for text in [
            "out of memory FAKE_SECRET",
            "provider failed FAKE_SECRET",
            "invalid CUDA driver FAKE_SECRET",
        ] {
            assert_eq!(
                map_generation_error(eyre::eyre!(text)).kind,
                ServiceErrorKind::BackendUnavailable
            );
        }
    }
}
