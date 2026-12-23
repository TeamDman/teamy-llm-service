//! Shared resident Julia decision engine. CLI input/output stays in the CLI.
mod actor;
mod decision_model;
#[cfg(test)]
mod logging_tests;
pub use decision_model::DecisionModel;
mod model_dir;
mod qwen;
pub use actor::DecisionActor;
pub use qwen::{
    PreparedQwenDecision, QwenDecisionEncoding, QwenDecisionLabel, is_qwen_request,
    prepare_qwen_request,
};

use std::path::{Path, PathBuf};
use std::time::Instant;

use eyre::{Result, WrapErr, ensure, eyre};
use facet::Facet;
use teamy_cancellation::CancellationToken;
use teamy_llm_burn_julia::{NativeDevice, NativeJuliaMetadata, NativeJuliaProvider};
use teamy_llm_burn_qwen35::paths::AppHome;
use teamy_llm_core::finite_choice::{
    ChoiceContent, FiniteChoiceOption, FiniteChoiceRequest, FiniteChoiceResult,
};
use teamy_llm_core::{GenerateContent, ModelSelector};
use teamy_llm_julia_common::{
    EncodedJuliaRequest, EncodingPolicy, JuliaEncoder, julia_capabilities,
};
use teamy_llm_onnx_julia::{JuliaOnnxOptions, JuliaOnnxProvider, OnnxAudit, OnnxDevice};

pub const MAX_REQUEST_BYTES: usize = 2 * 1024 * 1024;
/// Encoded image byte arrays expand in JSON; decoded image bounds remain independently enforced.
pub const MAX_QWEN_REQUEST_BYTES: usize = 80 * 1024 * 1024;

#[derive(Debug, Facet)]
#[facet(rename_all = "kebab-case", deny_unknown_fields)]
pub struct DecideRequest {
    pub version: u32,
    #[facet(default)]
    pub model: Option<String>,
    #[facet(default)]
    pub question: Option<String>,
    pub input: ChoiceContent,
    pub options: Vec<FiniteChoiceOption>,
    /// Ordered typed content. Images contain client-acquired encoded bytes, never paths.
    #[facet(default)]
    pub input_content: Option<GenerateContent>,
    #[facet(default)]
    pub option_contents: Vec<DecisionOptionContent>,
}

#[derive(Debug, Clone, Facet)]
#[facet(rename_all = "kebab-case", deny_unknown_fields)]
pub struct DecisionOptionContent {
    pub option_id: String,
    pub content: GenerateContent,
}

#[derive(Debug, Clone, Facet)]
#[facet(rename_all = "kebab-case")]
pub struct DecideOutput {
    pub version: u32,
    pub task: String,
    pub model: String,
    pub provider: String,
    pub device: String,
    pub question: String,
    pub encoding_policy: Option<EncodingPolicy>,
    pub token_count: usize,
    pub option_count: usize,
    pub load_ms: f64,
    pub inference_ms: Vec<f64>,
    pub best_option_id: String,
    pub result: FiniteChoiceResult,
    pub encoding: Option<EncodedJuliaRequest>,
    pub onnx_audit: Option<OnnxAudit>,
    pub native_metadata: Option<NativeJuliaMetadata>,
    pub profiling_file: Option<String>,
    pub qwen_encoding: Option<QwenDecisionEncoding>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum DecisionProvider {
    Native,
    Onnx,
    Qwen,
}
impl DecisionProvider {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Onnx => "onnx",
            Self::Qwen => "qwen",
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum DecisionDevice {
    Cuda,
    Cpu,
}
impl DecisionDevice {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Cpu => "cpu",
        }
    }
}

/// Inference configuration shared by local execution and local IPC.
/// Paths are UTF-8 strings on the wire; callers normalize explicit paths before IPC.
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
#[facet(rename_all = "kebab-case", deny_unknown_fields)]
pub struct DecisionConfig {
    pub provider: DecisionProvider,
    pub model: Option<String>,
    pub model_dir: Option<String>,
    pub device: DecisionDevice,
    pub runtime_library: Option<String>,
    pub question: Option<String>,
    pub repeat: usize,
    pub include_encoding: bool,
    pub max_tokens: usize,
    pub head_tokens: usize,
    pub allow_cpu_fallback: bool,
    pub profile_prefix: Option<String>,
    #[facet(default)]
    pub context_tokens: Option<u32>,
    #[facet(default)]
    pub strict: bool,
}

impl DecisionConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=1000).contains(&self.repeat),
            "--repeat must be in 1..=1000"
        );
        ensure!(
            self.provider != DecisionProvider::Onnx || self.runtime_library.is_some(),
            "ONNX requires an explicit --runtime-library path"
        );
        ensure!(
            self.provider == DecisionProvider::Onnx || self.runtime_library.is_none(),
            "--runtime-library applies only to ONNX"
        );
        ensure!(
            self.provider == DecisionProvider::Onnx
                || (!self.allow_cpu_fallback && self.profile_prefix.is_none()),
            "--allow-cpu-fallback and --profile-prefix apply only to ONNX"
        );
        ensure!(
            !self.allow_cpu_fallback || self.device == DecisionDevice::Cuda,
            "--allow-cpu-fallback requires --device cuda"
        );
        for (name, value) in [
            ("model-dir", &self.model_dir),
            ("runtime-library", &self.runtime_library),
            ("profile-prefix", &self.profile_prefix),
        ] {
            if let Some(value) = value {
                ensure!(
                    !value.is_empty() && !value.contains('\0') && value.len() <= 32 * 1024,
                    "{name} must be nonempty UTF-8 without NUL and at most 32 KiB"
                );
            }
        }
        ensure!(
            self.model.as_ref().is_none_or(|model| model.len() <= 1024),
            "model name exceeds 1 KiB"
        );
        ensure!(
            self.question
                .as_ref()
                .is_none_or(|question| question.len() <= MAX_REQUEST_BYTES),
            "question exceeds 2 MiB"
        );
        let selected = self
            .model
            .as_deref()
            .map(DecisionModel::resolve)
            .transpose()?;
        ensure!(
            self.provider != DecisionProvider::Qwen || selected != Some(DecisionModel::Julia),
            "--model julia-1 requires --provider native or onnx; run `teamy-llm decide model list`"
        );
        if self.provider == DecisionProvider::Qwen || selected == Some(DecisionModel::Qwen) {
            qwen::validate_config(self)?;
        } else {
            if self.model.is_some() || self.provider == DecisionProvider::Onnx {
                ensure!(
                    self.context_tokens.is_none() && !self.strict,
                    "--context-tokens and --strict apply only to Qwen decisions"
                );
            }
            self.encoding_policy().validate()?;
        }
        Ok(())
    }

    /// Local IPC paths are interpreted on the server, so explicit client paths
    /// must already be absolute. Omitted native location stays server-owned.
    pub fn validate_for_ipc(&self) -> Result<()> {
        self.validate()?;
        for (field, value) in [
            ("model-dir", &self.model_dir),
            ("runtime-library", &self.runtime_library),
            ("profile-prefix", &self.profile_prefix),
        ] {
            if let Some(value) = value {
                ensure!(
                    Path::new(value).is_absolute(),
                    "IPC {field} must be absolute"
                );
            }
        }
        Ok(())
    }

    fn encoding_policy(&self) -> EncodingPolicy {
        let mut policy = EncodingPolicy {
            max_tokens: self.max_tokens,
            head_tokens: self.head_tokens,
            ..Default::default()
        };
        if let Some(question) = &self.question {
            policy.question.clone_from(question);
        }
        policy
    }
}

enum Provider {
    Native(Box<NativeJuliaProvider>),
    Onnx(Box<JuliaOnnxProvider>),
}
impl Provider {
    fn infer_encoded(
        &mut self,
        encoding: &EncodedJuliaRequest,
        cancellation: &CancellationToken,
    ) -> Result<Vec<f64>> {
        match self {
            Self::Native(provider) => {
                provider.infer_encoded_with_cancellation(encoding, cancellation)
            }
            Self::Onnx(provider) => {
                provider.infer_encoded_with_cancellation(encoding, cancellation)
            }
        }
    }
}

/// Persistent decision configuration. Construction validates options without artifact reads.
/// Providers use the current evaluation token. Drop and replace an engine after
/// cancellation or provider errors; a sequential owner can continue with fresh state.
/// Executing GPU kernels cannot be preempted.
pub struct DecisionEngine {
    options: DecisionConfig,
    app_home: AppHome,
    model_dir: Option<PathBuf>,
    encoder: Option<(EncodingPolicy, JuliaEncoder)>,
    resident: Option<ResidentDecision>,
}
struct ResidentDecision {
    provider: Provider,
    audit: Option<OnnxAudit>,
    native_metadata: Option<NativeJuliaMetadata>,
}
impl DecisionEngine {
    pub fn new(options: DecisionConfig) -> Result<Self> {
        Self::new_in(options, AppHome::resolve()?)
    }

    pub fn new_in(options: DecisionConfig, app_home: AppHome) -> Result<Self> {
        options.validate()?;
        ensure!(
            options.provider != DecisionProvider::Qwen,
            "Qwen decisions must use the shared TeamyLlmService language runtime"
        );
        Ok(Self {
            options,
            app_home,
            model_dir: None,
            encoder: None,
            resident: None,
        })
    }
    #[must_use]
    pub fn has_loaded_artifacts(&self) -> bool {
        self.encoder.is_some() || self.resident.is_some()
    }

    /// Decode and validate the same bounded versioned request as `decide`, then infer.
    /// No output stream is touched. Encoder and numerical provider remain resident.
    #[tracing::instrument(level = "debug", skip_all)]
    pub fn evaluate_json(
        &mut self,
        bytes: &[u8],
        cancellation: CancellationToken,
    ) -> Result<DecideOutput> {
        let (model, policy, request) = prepare_request(&self.options, bytes)?;
        // Capability checks still precede tokenizer and numerical artifact reads.
        let validated = request.validate_for(&julia_capabilities())?;
        crate::bail_if_cancelled(&cancellation)?;
        if self.model_dir.is_none() {
            self.model_dir = Some(model_dir::resolve(
                self.options.model_dir.as_deref().map(Path::new),
                self.options.provider,
                &self.app_home,
            )?);
        }
        let mut initial_load_ms = None;
        if self.resident.is_none()
            && self.encoder.is_none()
            && self.options.provider == DecisionProvider::Native
        {
            let started = Instant::now();
            let _span = tracing::debug_span!(
                "julia_load",
                provider = "native",
                device = self.options.device.as_str()
            )
            .entered();
            // Capability/policy checks precede startup. Tokenizer parsing overlaps
            // bounded numerical loading; encoding must succeed before inference.
            let provider = NativeJuliaProvider::load(
                self.model_dir.as_deref().expect("resolved Julia directory"),
                if self.options.device == DecisionDevice::Cuda {
                    NativeDevice::Cuda
                } else {
                    NativeDevice::Cpu
                },
                policy.clone(),
                cancellation.clone(),
            )?;
            self.encoder = Some((policy.clone(), provider.encoder().clone()));
            self.resident = Some(ResidentDecision {
                native_metadata: Some(provider.metadata().clone()),
                provider: Provider::Native(Box::new(provider)),
                audit: None,
            });
            initial_load_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
        }
        if self
            .encoder
            .as_ref()
            .is_none_or(|(cached, _)| cached != &policy)
        {
            self.encoder = Some((
                policy.clone(),
                JuliaEncoder::load(
                    self.model_dir.as_deref().expect("resolved Julia directory"),
                    policy.clone(),
                )?,
            ));
        }
        let encoding = self
            .encoder
            .as_ref()
            .expect("encoder loaded")
            .1
            .encode(&validated)?;
        crate::bail_if_cancelled(&cancellation)?;
        let load_started = Instant::now();
        let load_ms = if let Some(initial) = initial_load_ms {
            initial
        } else if self.resident.is_none() {
            self.resident = Some(self.load_provider(policy.clone(), cancellation.clone())?);
            load_started.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let mut inference_ms = Vec::with_capacity(self.options.repeat);
        let mut last = None;
        for repetition in 0..self.options.repeat {
            crate::bail_if_cancelled(&cancellation)?;
            let _span = tracing::debug_span!("julia_decide", repetition).entered();
            let started = Instant::now();
            // Retain the timing contract: encode + completed inference + result validation.
            let encoded = self
                .encoder
                .as_ref()
                .expect("encoder loaded")
                .1
                .encode(&validated)?;
            let logits = self
                .resident
                .as_mut()
                .expect("provider loaded")
                .provider
                .infer_encoded(&encoded, &cancellation);
            let logits = match logits {
                Ok(values) => values,
                Err(error) => {
                    self.resident = None;
                    return Err(error);
                }
            };
            let result = FiniteChoiceResult::from_logits(&validated, logits)?;
            // Preserve finite_choice's final contract guard as well as constructing
            // scores from exact input IDs and max-shifted softmax probabilities.
            result.validate(&validated)?;
            crate::bail_if_cancelled(&cancellation)?;
            inference_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            last = Some(result);
        }
        let result = last.ok_or_else(|| eyre!("no inference result"))?;
        let resident = self.resident.as_mut().expect("provider loaded");
        let profiling_file = match &mut resident.provider {
            Provider::Onnx(provider) if self.options.profile_prefix.is_some() => {
                Some(provider.finish_profiling()?.display().to_string())
            }
            _ => None,
        };
        let output = DecideOutput {
            version: 1,
            task: "finite-choice".into(),
            model,
            provider: self.options.provider.as_str().into(),
            device: self.options.device.as_str().into(),
            question: policy.question.clone(),
            encoding_policy: Some(policy),
            token_count: encoding.token_count(),
            option_count: encoding.option_count(),
            load_ms,
            inference_ms,
            best_option_id: result
                .best_option()
                .ok_or_else(|| eyre!("empty result"))?
                .option_id
                .clone(),
            result,
            encoding: self.options.include_encoding.then_some(encoding),
            onnx_audit: resident.audit.clone(),
            native_metadata: resident.native_metadata.clone(),
            profiling_file,
            qwen_encoding: None,
        };
        // An explicit profile finalizes a session. Subsequent evaluations start a new trace.
        if self.options.profile_prefix.is_some() {
            self.resident = None;
        }
        Ok(output)
    }
    fn load_provider(
        &self,
        policy: EncodingPolicy,
        cancellation: CancellationToken,
    ) -> Result<ResidentDecision> {
        let _span = tracing::debug_span!(
            "julia_load",
            provider = self.options.provider.as_str(),
            device = self.options.device.as_str()
        )
        .entered();
        if self.options.provider == DecisionProvider::Native {
            let device = if self.options.device == DecisionDevice::Cuda {
                NativeDevice::Cuda
            } else {
                NativeDevice::Cpu
            };
            let provider = NativeJuliaProvider::load_with_encoder(
                self.model_dir.as_deref().expect("resolved Julia directory"),
                device,
                self.encoder.as_ref().expect("encoder loaded").1.clone(),
                cancellation,
            )?;
            let metadata = provider.metadata().clone();
            Ok(ResidentDecision {
                provider: Provider::Native(Box::new(provider)),
                audit: None,
                native_metadata: Some(metadata),
            })
        } else {
            let provider = JuliaOnnxProvider::load(
                JuliaOnnxOptions {
                    model_dir: self.model_dir.clone().expect("resolved Julia directory"),
                    runtime_library: PathBuf::from(
                        self.options
                            .runtime_library
                            .as_ref()
                            .expect("validated ONNX runtime path"),
                    ),
                    device: if self.options.device == DecisionDevice::Cuda {
                        OnnxDevice::Cuda { device_id: 0 }
                    } else {
                        OnnxDevice::Cpu
                    },
                    encoding: policy,
                    allow_cpu_fallback: self.options.allow_cpu_fallback,
                    tf32: false,
                    intra_threads: 1,
                    profile_prefix: self.options.profile_prefix.as_ref().map(PathBuf::from),
                    runtime_sha256: None,
                    graph_sha256: None,
                    weights_sha256: None,
                },
                cancellation,
            )?;
            let audit = provider.audit().clone();
            Ok(ResidentDecision {
                provider: Provider::Onnx(Box::new(provider)),
                audit: Some(audit),
                native_metadata: None,
            })
        }
    }
}

/// Validate an IPC request without resolving locations, reading artifacts or using GPU.
pub fn validate_request(config: &DecisionConfig, bytes: &[u8]) -> Result<()> {
    if is_qwen_request(config, bytes)? {
        prepare_qwen_request(config, bytes)?;
        return Ok(());
    }
    let (_, _, request) = prepare_request(config, bytes)?;
    request.validate_for(&julia_capabilities())?;
    Ok(())
}

fn prepare_request(
    config: &DecisionConfig,
    bytes: &[u8],
) -> Result<(String, EncodingPolicy, FiniteChoiceRequest)> {
    config.validate()?;
    let wire = decode_request(bytes)?;
    ensure!(
        config.context_tokens.is_none() && !config.strict,
        "--context-tokens and --strict apply only to Qwen decisions"
    );
    ensure!(
        bytes.len() <= MAX_REQUEST_BYTES,
        "Julia request exceeds 2 MiB limit"
    );
    let has_images = !wire.input.visuals.is_empty()
        || wire
            .options
            .iter()
            .any(|option| !option.content.visuals.is_empty())
        || wire
            .input_content
            .as_ref()
            .is_some_and(GenerateContent::contains_images)
        || wire
            .option_contents
            .iter()
            .any(|option| option.content.contains_images());
    ensure!(!has_images, "{}", DecisionModel::image_alternatives());
    ensure!(
        wire.input_content.is_none() && wire.option_contents.is_empty(),
        "Julia accepts the text input/options fields; typed content requires an image-capable decision provider"
    );
    let model = config.model.clone().or(wire.model).ok_or_else(|| {
        eyre!("specify --model or model in the request; run `teamy-llm decide model list`")
    })?;
    ensure!(
        DecisionModel::resolve(&model)? == DecisionModel::Julia,
        "model {model} requires the Qwen decision path; run `teamy-llm decide model list`"
    );
    let mut policy = config.encoding_policy();
    if let Some(question) = config.question.clone().or(wire.question) {
        policy.question = question;
    }
    policy.validate()?;
    let request = FiniteChoiceRequest {
        selector: ModelSelector {
            model: Some(model.clone()),
            model_dir: config.model_dir.clone(),
        },
        input: wire.input,
        options: wire.options,
    };
    Ok((model, policy, request))
}

pub fn decode_request(bytes: &[u8]) -> Result<DecideRequest> {
    ensure!(
        bytes.len() <= MAX_QWEN_REQUEST_BYTES,
        "request exceeds 80 MiB encoded-image JSON limit"
    );
    let text = std::str::from_utf8(bytes).wrap_err("request must be UTF-8 JSON")?;
    let request: DecideRequest = facet_json::from_str(text).wrap_err("invalid decide request")?;
    ensure!(
        request.version == 1,
        "unsupported decide request version {}; expected 1",
        request.version
    );
    Ok(request)
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_llm_core::finite_choice::FiniteChoiceScore;

    pub(super) fn config() -> DecisionConfig {
        DecisionConfig {
            provider: DecisionProvider::Native,
            model: Some("julia-1".into()),
            model_dir: None,
            device: DecisionDevice::Cpu,
            runtime_library: None,
            question: None,
            repeat: 1,
            include_encoding: false,
            max_tokens: 1024,
            head_tokens: 256,
            allow_cpu_fallback: false,
            profile_prefix: None,
            context_tokens: None,
            strict: false,
        }
    }
    #[test]
    fn decision_validation_resolves_wire_models_and_rejects_provider_conflicts_without_io() {
        let mut options = config();
        options.model = None;
        let wire = request("fixture");
        assert!(validate_request(&options, wire.as_bytes()).is_ok());
        let unknown = wire.replace("julia-1", "qwen");
        assert!(
            validate_request(&options, unknown.as_bytes())
                .unwrap_err()
                .to_string()
                .contains("decide model list")
        );
        options.device = DecisionDevice::Cuda;
        let qwen = wire.replace("julia-1", DecisionModel::Qwen.name());
        assert!(validate_request(&options, qwen.as_bytes()).is_ok());
        options.provider = DecisionProvider::Qwen;
        options.model = Some("julia-1".into());
        assert!(
            options
                .validate()
                .unwrap_err()
                .to_string()
                .contains("native or onnx")
        );
    }

    pub(super) fn request(text: &str) -> String {
        facet_json::to_string(&DecideRequest {
            version: 1,
            model: Some("julia-1".into()),
            question: None,
            input: ChoiceContent::text(text),
            input_content: None,
            option_contents: Vec::new(),
            options: vec![
                FiniteChoiceOption {
                    id: "first".into(),
                    content: ChoiceContent::text("same"),
                },
                FiniteChoiceOption {
                    id: "second".into(),
                    content: ChoiceContent::text("same"),
                },
            ],
        })
        .unwrap()
    }
    pub(super) fn output(load_ms: f64) -> DecideOutput {
        DecideOutput {
            version: 1,
            task: "finite-choice".into(),
            model: "julia-1".into(),
            provider: "native".into(),
            device: "cpu".into(),
            question: EncodingPolicy::default().question,
            encoding_policy: Some(EncodingPolicy::default()),
            token_count: 4,
            option_count: 2,
            load_ms,
            inference_ms: vec![1.0],
            best_option_id: "second".into(),
            result: FiniteChoiceResult {
                scores: vec![
                    FiniteChoiceScore {
                        option_id: "first".into(),
                        logit: 0.25_f64.ln(),
                        probability: 0.25,
                    },
                    FiniteChoiceScore {
                        option_id: "second".into(),
                        logit: 0.75_f64.ln(),
                        probability: 0.75,
                    },
                ],
            },
            encoding: None,
            onnx_audit: None,
            native_metadata: None,
            profiling_file: None,
            qwen_encoding: None,
        }
    }

    #[test]
    fn wire_configuration_roundtrips_and_normalized_paths_are_required() {
        let options = config();
        let text = facet_json::to_string(&options).unwrap();
        let decoded: DecisionConfig = facet_json::from_str(&text).unwrap();
        assert_eq!(decoded, options);
        decoded.validate_for_ipc().unwrap();
        let mut relative = options.clone();
        relative.model_dir = Some("relative-model".into());
        assert!(
            relative
                .validate_for_ipc()
                .unwrap_err()
                .to_string()
                .contains("absolute")
        );
        relative.validate().unwrap();
        relative.model_dir = Some(
            std::env::current_dir()
                .unwrap()
                .join("model café")
                .to_str()
                .unwrap()
                .into(),
        );
        relative.validate_for_ipc().unwrap();
    }

    #[test]
    fn engine_rejects_bad_requests_before_location_or_artifact_reads() {
        let mut options = config();
        options.model_dir = Some("deliberately-missing-artifacts".into());
        let mut engine =
            DecisionEngine::new_in(options.clone(), AppHome(PathBuf::from("missing-app-home")))
                .unwrap();
        let bad_version = request("text").replace("\"version\":1", "\"version\":2");
        assert!(
            engine
                .evaluate_json(bad_version.as_bytes(), CancellationToken::new())
                .is_err()
        );
        assert!(!engine.has_loaded_artifacts());
        let duplicate = request("text").replace("\"second\"", "\"first\"");
        assert!(
            engine
                .evaluate_json(duplicate.as_bytes(), CancellationToken::new())
                .is_err()
        );
        assert!(!engine.has_loaded_artifacts());
        assert!(decode_request(&[0xff]).is_err());
        assert!(decode_request(&vec![b' '; MAX_REQUEST_BYTES + 1]).is_err());
    }

    #[test]
    fn shared_preflight_rejects_images_and_preserves_option_order() {
        let options = config();
        let bytes = request("café");
        validate_request(&options, bytes.as_bytes()).unwrap();
        let wire = decode_request(bytes.as_bytes()).unwrap();
        assert_eq!(
            wire.options
                .iter()
                .map(|option| option.id.as_str())
                .collect::<Vec<_>>(),
            ["first", "second"]
        );
        let mut wire = wire;
        wire.input
            .visuals
            .push(teamy_llm_core::finite_choice::VisualInput {
                format: teamy_llm_core::finite_choice::VisualFormat::Png,
                bytes: vec![1],
            });
        let image = facet_json::to_string(&wire).unwrap();
        assert!(validate_request(&options, image.as_bytes()).is_err());
    }

    #[test]
    fn shared_result_retains_the_complete_output_contract() {
        let expected = output(0.0);
        let text = facet_json::to_string(&expected).unwrap();
        let actual: DecideOutput = facet_json::from_str(&text).unwrap();
        assert_eq!(actual.version, 1);
        assert_eq!(actual.result, expected.result);
        assert_eq!(actual.best_option_id, "second");
        assert_eq!(actual.encoding_policy, expected.encoding_policy);
        assert_eq!(actual.inference_ms, [1.0]);
    }
}

#[cfg(test)]
mod image_errors {
    use super::*;
    #[test]
    fn julia_images_report_actual_model_and_provider_before_artifact_reads() {
        let mut request = decode_request(tests::request("fixture").as_bytes()).unwrap();
        request
            .input
            .visuals
            .push(teamy_llm_core::finite_choice::VisualInput {
                format: teamy_llm_core::finite_choice::VisualFormat::Png,
                bytes: vec![1],
            });
        let bytes = facet_json::to_string(&request).unwrap();
        let mut config = tests::config();
        config.model_dir = Some("deliberately-missing-artifacts".into());
        let error = validate_request(&config, bytes.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(error.contains(DecisionModel::Qwen.name()));
        assert!(error.contains("--provider qwen"));
        assert!(error.contains("MODEL | PROVIDERS"));
    }
}
