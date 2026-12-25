//! Versioned finite-choice CLI. Requests are data, not authorization to act on a choice.
use std::fs::File;
use std::io::{self, IsTerminal, Read, Write};
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use crate::cli::output::OutputFormat;
use eyre::{Result, WrapErr, ensure, eyre};
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationToken;
use teamy_llm_core::finite_choice::{ChoiceContent, FiniteChoiceOption};
#[cfg(test)]
use teamy_llm_core::finite_choice::{FiniteChoiceResult, PROBABILITY_TOLERANCE};
use teamy_llm_core::{GenerateContent, GenerateContentPart};
#[cfg(test)]
use teamy_llm_julia_common::EncodingPolicy;
use teamy_llm_service::TeamyLlmService;

const MAX_REQUEST_BYTES: usize = 2 * 1024 * 1024;

use teamy_llm_service::decision::DecisionConfig;
#[cfg(test)]
use teamy_llm_service::decision::decode_request;
pub use teamy_llm_service::decision::{
    DecideOutput, DecideRequest, DecisionDevice, DecisionProvider,
};

/// Choose between 2–20 options using Julia or the resident Qwen language model.
///
/// Supply literal text with --prompt and repeated --choice flags. Explicit
/// --prompt-template and --choice-template values render Liquid; Qwen accepts images.
/// --request accepts quoted '@file', '-' for stdin, or inline JSON. Omitted
/// --request reads piped UTF-8 stdin, bounded to 2 MiB. Default output is a styled
/// text report, also when redirected (without ANSI). --output-format tsv emits
/// ordered IDs, choices and full-precision numeric scores; json retains all metadata.
/// --prompt - reads UTF-8 stdin. These input modes cannot be mixed.
/// CUDA never silently falls back. Executing GPU kernels cannot be preempted.
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
pub struct DecideCli {
    /// Inspect decision-compatible models without loading weights.
    #[facet(args::subcommand)]
    pub command: Option<super::DecideCommand>,
    #[facet(flatten, default)]
    pub execution: crate::cli::daemon_args::DaemonArgs,
    /// Request source: '@file', '-', or inline JSON; omitted means piped stdin.
    #[facet(args::named)]
    pub request: Option<String>,
    /// Text to evaluate, or - to read bounded UTF-8 stdin.
    #[facet(args::named)]
    pub prompt: Option<String>,
    /// Explicit Liquid input template; image tags read client-local encoded PNG/JPEG bytes.
    #[facet(args::named)]
    pub prompt_template: Option<String>,
    /// Repeat --choice for each of 2–20 text options, preserving supplied order.
    #[facet(args::named, default)]
    pub choice: Vec<String>,
    /// Repeat for each ordered Liquid option template. Cannot be mixed with --choice.
    #[facet(args::named, default)]
    pub choice_template: Vec<String>,
    /// Literal name=value variables shared by every explicit template.
    #[facet(args::named, default)]
    pub var: Vec<String>,
    /// Backend: native Julia (default), onnx Julia, or qwen. A Qwen --model infers qwen.
    #[facet(args::named, default = DecisionProvider::Native)]
    pub provider: DecisionProvider,
    /// Decision model name; run `decide model list`. Omitted text decisions use julia-1.
    #[facet(args::named)]
    pub model: Option<String>,
    /// Existing Julia directory; native defaults to its separately recorded location.
    #[facet(args::named)]
    pub model_dir: Option<PathBuf>,
    /// Explicit compute device; no automatic fallback.
    #[facet(args::named, default = DecisionDevice::Cuda)]
    pub device: DecisionDevice,
    /// Explicit ONNX runtime library path; required for ONNX only.
    #[facet(args::named)]
    pub runtime_library: Option<PathBuf>,
    /// Selection criterion, not input text. Supply input with --prompt or --prompt-template.
    /// Default: Which option should be chosen?
    #[facet(args::named)]
    pub question: Option<String>,
    /// Repeated inference requests against the same resident provider, 1–1000.
    #[facet(args::named, default = 1)]
    pub repeat: usize,
    /// Include exact encoded arrays in the JSON result.
    #[facet(args::named, default)]
    pub include_encoding: bool,
    /// Julia encoding limit, including options and question.
    #[facet(args::named, default = 1024)]
    pub max_tokens: usize,
    /// Julia input head-token budget.
    #[facet(args::named, default = 256)]
    pub head_tokens: usize,
    /// Explicitly permit mixed CPU/CUDA placement; ONNX CUDA only.
    #[facet(args::named, default)]
    pub allow_cpu_fallback: bool,
    /// Write an ONNX node trace; output reports the timestamped filename.
    #[facet(args::named)]
    pub profile_prefix: Option<PathBuf>,
    /// Qwen context capacity for the formatted input and label prediction.
    #[facet(args::named)]
    pub context_tokens: Option<u32>,
    /// Reject a Qwen context request exceeding model or memory capacity.
    #[facet(args::named, default)]
    pub strict: bool,
}
impl DecideCli {
    fn elapsed_duration_warn_threshold(&self) -> Option<Duration> {
        let waits_for_stdin = if self.uses_text_input() {
            self.prompt_template.is_none() && self.prompt.as_deref() == Some("-")
        } else {
            self.request.as_deref().is_none_or(|source| source == "-")
        };
        if waits_for_stdin {
            None
        } else {
            Some(
                Duration::from_secs(30).saturating_add(
                    Duration::from_secs(10)
                        .saturating_mul(u32::try_from(self.repeat).unwrap_or(u32::MAX)),
                ),
            )
        }
    }

    fn validate_model_discovery(&self) -> Result<()> {
        ensure!(
            self.execution.endpoint()?.is_none(),
            "decide model list reports the local registry; omit --daemon"
        );
        ensure!(
            !self.uses_text_input()
                && self.request.is_none()
                && self.var.is_empty()
                && self.provider == DecisionProvider::Native
                && self.model.is_none()
                && self.model_dir.is_none()
                && self.device == DecisionDevice::Cuda
                && self.runtime_library.is_none()
                && self.question.is_none()
                && self.repeat == 1
                && !self.include_encoding
                && self.max_tokens == 1024
                && self.head_tokens == 256
                && !self.allow_cpu_fallback
                && self.profile_prefix.is_none()
                && self.context_tokens.is_none()
                && !self.strict,
            "decide model list cannot be combined with decision input or inference options"
        );
        Ok(())
    }
    pub fn uses_text_input(&self) -> bool {
        self.prompt.is_some()
            || self.prompt_template.is_some()
            || !self.choice.is_empty()
            || !self.choice_template.is_empty()
    }

    pub fn validate(&self) -> Result<()> {
        self.execution.endpoint()?;
        if self.uses_text_input() {
            ensure!(
                self.request.is_none(),
                "--prompt/--choice cannot be combined with --request"
            );
            ensure!(
                usize::from(self.prompt.is_some()) + usize::from(self.prompt_template.is_some())
                    == 1,
                "Supply input with exactly one --prompt or --prompt-template; --question sets the selection criterion, not the input text"
            );
            ensure!(
                self.choice.is_empty() || self.choice_template.is_empty(),
                "Choose ordered --choice values or ordered --choice-template values, without mixing them"
            );
            let prompt = self
                .prompt
                .as_deref()
                .or(self.prompt_template.as_deref())
                .expect("validated prompt input");
            let choices = if self.choice.is_empty() {
                &self.choice_template
            } else {
                &self.choice
            };
            validate_text_input(prompt, choices)?;
        }
        ensure!(
            self.var.is_empty()
                || self.prompt_template.is_some()
                || !self.choice_template.is_empty(),
            "--var requires --prompt-template or --choice-template"
        );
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
        self.decision_config(false)?;
        Ok(())
    }
    pub fn decision_config(&self, for_ipc: bool) -> Result<DecisionConfig> {
        let path = |value: &Option<PathBuf>, field: &str| -> Result<Option<String>> {
            value
                .as_deref()
                .map(|value| {
                    ensure!(!value.as_os_str().is_empty(), "{field} must not be empty");
                    let path = if for_ipc {
                        std::path::absolute(value)
                            .wrap_err_with(|| format!("cannot resolve {field}"))?
                    } else {
                        value.to_path_buf()
                    };
                    path.to_str()
                        .map(str::to_owned)
                        .ok_or_else(|| eyre!("{field} must be valid UTF-8"))
                })
                .transpose()
        };
        let config = DecisionConfig {
            provider: self.provider,
            model: self.model.clone(),
            model_dir: path(&self.model_dir, "model-dir")?,
            device: self.device,
            runtime_library: path(&self.runtime_library, "runtime-library")?,
            question: self.question.clone(),
            repeat: self.repeat,
            include_encoding: self.include_encoding,
            max_tokens: self.max_tokens,
            head_tokens: self.head_tokens,
            allow_cpu_fallback: self.allow_cpu_fallback,
            profile_prefix: path(&self.profile_prefix, "profile-prefix")?,
            context_tokens: self.context_tokens,
            strict: self.strict,
        };
        config.validate()?;
        Ok(config)
    }
}

impl DecideCli {
    pub fn for_interactive(args: &crate::cli::interactive::InteractiveCli) -> Result<Self> {
        let remote = args.execution.endpoint()?.is_some();
        let options =
            Self {
                command: None,
                execution: args.execution.clone(),
                request: None,
                prompt: None,
                prompt_template: None,
                choice: Vec::new(),
                choice_template: Vec::new(),
                var: Vec::new(),
                provider: args
                    .decision_provider
                    .or(remote.then_some(DecisionProvider::Native))
                    .ok_or_else(|| {
                        eyre!("interactive decisions require --decision-provider native|onnx")
                    })?,
                model: if args.decision_provider == Some(DecisionProvider::Qwen) {
                    args.selection
                        .model
                        .clone()
                        .or_else(|| Some(teamy_llm_burn_qwen35::model::ORCA_QWEN_MODEL_NAME.into()))
                } else {
                    Some("julia-1".into())
                },
                model_dir: if args.decision_provider == Some(DecisionProvider::Qwen) {
                    None
                } else if remote {
                    args.decision_model_dir.clone()
                } else {
                    Some(args.decision_model_dir.clone().ok_or_else(|| {
                        eyre!("interactive decisions require --decision-model-dir")
                    })?)
                },
                device: args.device,
                runtime_library: args.runtime_library.clone(),
                question: None,
                repeat: 1,
                include_encoding: false,
                max_tokens: args.max_tokens,
                head_tokens: args.head_tokens,
                allow_cpu_fallback: args.allow_cpu_fallback,
                profile_prefix: None,
                context_tokens: if args.decision_provider == Some(DecisionProvider::Qwen) {
                    args.context_tokens
                } else {
                    None
                },
                strict: if args.decision_provider == Some(DecisionProvider::Qwen) {
                    args.strict
                } else {
                    false
                },
            };
        options.validate()?;
        Ok(options)
    }
}

/// Adapter preserving the CLI/interactive worker's direct engine entry point.
pub struct DecisionEngine {
    engine: Option<teamy_llm_service::decision::DecisionEngine>,
    service: TeamyLlmService,
    config: DecisionConfig,
}
impl DecisionEngine {
    pub fn new(options: DecideCli) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            engine: None,
            service: TeamyLlmService::from_default_dirs()
                .wrap_err(crate::safe_failure::SafeFailure::Configuration)?,
            config: options.decision_config(false)?,
        })
    }
    pub fn evaluate_json(
        &mut self,
        bytes: &[u8],
        cancellation: CancellationToken,
    ) -> Result<DecideOutput> {
        if teamy_llm_service::decision::is_qwen_request(&self.config, bytes)? {
            crate::resolve_cublas()?;
            return tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?
                .block_on(self.service.decide_json(
                    self.config.clone(),
                    String::from_utf8(bytes.to_vec()).wrap_err("request must be UTF-8 JSON")?,
                    cancellation,
                ))
                .map_err(Into::into);
        }
        if self.engine.is_none() {
            self.engine = Some(teamy_llm_service::decision::DecisionEngine::new(
                self.config.clone(),
            )?);
        }
        self.engine
            .as_mut()
            .expect("resident Julia engine")
            .evaluate_json(bytes, cancellation)
    }
}

fn read_bounded(mut reader: impl Read, cancellation: &CancellationToken) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    let mut buffer = [0_u8; 8192];
    loop {
        crate::bail_if_cancelled(cancellation)?;
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        ensure!(
            result.len() + count <= MAX_REQUEST_BYTES,
            "request exceeds 2 MiB limit"
        );
        result.extend_from_slice(&buffer[..count]);
    }
    Ok(result)
}

fn read_request(source: Option<String>, cancellation: &CancellationToken) -> Result<Vec<u8>> {
    if let Some(value) = source.as_deref().filter(|value| *value != "-") {
        if let Some(path) = value.strip_prefix('@') {
            ensure!(!path.is_empty(), "@file request requires a file path");
            return read_bounded(
                File::open(path).wrap_err("cannot open request file")?,
                cancellation,
            );
        }
        ensure!(
            value.len() <= MAX_REQUEST_BYTES,
            "request exceeds 2 MiB limit"
        );
        return Ok(value.as_bytes().to_vec());
    }
    ensure!(
        !io::stdin().is_terminal(),
        "provide --request '@choice.json', inline JSON or piped stdin"
    );
    // The reader may block on a producer. The command can still observe Ctrl+C or a deadline
    // without waiting for that producer to close its pipe. Process exit releases the worker.
    let (sender, receiver) = mpsc::sync_channel(1);
    let token = cancellation.clone();
    std::thread::spawn(move || {
        let _ = sender.send(read_bounded(io::stdin().lock(), &token));
    });
    loop {
        crate::bail_if_cancelled(cancellation)?;
        match receiver.recv_timeout(Duration::from_millis(25)) {
            Ok(result) => return result,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(error) => return Err(eyre!(error)),
        }
    }
}

fn validate_text_input(prompt: &str, choices: &[String]) -> Result<()> {
    ensure!(!prompt.trim().is_empty(), "--prompt must contain text");
    ensure!(
        prompt.len() <= MAX_REQUEST_BYTES,
        "prompt exceeds 2 MiB limit"
    );
    ensure!(
        (2..=20).contains(&choices.len()),
        "text decisions require 2–20 --choice values"
    );
    ensure!(
        choices.iter().all(|choice| !choice.trim().is_empty()),
        "--choice values must contain text"
    );
    Ok(())
}

fn text_request(
    prompt: String,
    choices: &[String],
    model: Option<String>,
    question: Option<String>,
) -> Result<DecideRequest> {
    validate_text_input(&prompt, choices)?;
    Ok(DecideRequest {
        version: 1,
        // Text decisions use Julia independently of prompt's configured text
        // generation model. Explicit selection still goes through the engine.
        model: model.or_else(|| Some("julia-1".into())),
        question,
        input: ChoiceContent::text(prompt),
        options: choices
            .iter()
            .enumerate()
            .map(|(index, choice)| FiniteChoiceOption {
                // IDs identify positions, so duplicate labels remain distinct.
                id: format!("choice-{}", index + 1),
                content: ChoiceContent::text(choice.clone()),
            })
            .collect(),
        input_content: None,
        option_contents: Vec::new(),
    })
}

async fn command_request(
    options: &mut DecideCli,
    cancellation: &CancellationToken,
) -> Result<DecideRequest> {
    let base_dir = std::env::current_dir().wrap_err("cannot resolve invocation directory")?;
    let input = if let Some(source) = options.prompt_template.take() {
        let rendered = crate::cli::prompt::template_input::render(
            Some(source),
            None,
            &options.var,
            cancellation,
        )
        .await?;
        crate::cli::prompt::template_input::acquire(rendered, &base_dir, cancellation).await?
    } else {
        let source = options.prompt.take().expect("validated input source");
        let text = if source == "-" {
            String::from_utf8(read_request(Some(source), cancellation)?)
                .wrap_err("stdin prompt must be UTF-8")?
        } else {
            source
        };
        GenerateContent {
            version: 1,
            parts: vec![GenerateContentPart::Text { text }],
        }
    };
    let mut contents = Vec::new();
    if !options.choice_template.is_empty() {
        for source in &options.choice_template {
            let rendered = crate::cli::prompt::template_input::render(
                Some(source.clone()),
                None,
                &options.var,
                cancellation,
            )
            .await?;
            contents.push(
                crate::cli::prompt::template_input::acquire(rendered, &base_dir, cancellation)
                    .await?,
            );
        }
    } else {
        contents.extend(options.choice.iter().map(|text| GenerateContent {
            version: 1,
            parts: vec![GenerateContentPart::Text { text: text.clone() }],
        }));
    }
    let text = |content: &GenerateContent| {
        content
            .parts
            .iter()
            .filter_map(|part| match part {
                GenerateContentPart::Text { text } => Some(text.as_str()),
                GenerateContentPart::Image { .. } => None,
            })
            .collect::<String>()
    };
    let qwen = options.provider == DecisionProvider::Qwen
        || options
            .model
            .as_deref()
            .map(teamy_llm_service::decision::DecisionModel::resolve)
            .transpose()?
            == Some(teamy_llm_service::decision::DecisionModel::Qwen);
    let has_images =
        input.contains_images() || contents.iter().any(GenerateContent::contains_images);
    ensure!(
        qwen || !has_images,
        "{}",
        teamy_llm_service::decision::DecisionModel::image_alternatives()
    );
    let placeholder = |content: &GenerateContent| {
        let value = text(content);
        if value.is_empty() && content.contains_images() {
            "[image content]".into()
        } else {
            value
        }
    };
    let model = options.model.clone().or_else(|| {
        Some(if qwen {
            teamy_llm_burn_qwen35::model::ORCA_QWEN_MODEL_NAME.into()
        } else {
            "julia-1".into()
        })
    });
    let choices = contents.iter().map(&placeholder).collect::<Vec<_>>();
    let mut request = text_request(
        placeholder(&input),
        &choices,
        model,
        options.question.clone(),
    )?;
    if has_images {
        request.input_content = Some(input);
        request.option_contents = contents
            .into_iter()
            .enumerate()
            .map(
                |(index, content)| teamy_llm_service::decision::DecisionOptionContent {
                    option_id: format!("choice-{}", index + 1),
                    content,
                },
            )
            .collect();
    }
    options.var.clear();
    Ok(request)
}

#[cfg(test)]
fn write_probabilities(
    writer: &mut (impl Write + ?Sized),
    result: &FiniteChoiceResult,
    option_count: usize,
) -> Result<()> {
    ensure!(
        (2..=20).contains(&option_count) && result.scores.len() == option_count,
        "probability count must match the supplied choices"
    );
    for (index, score) in result.scores.iter().enumerate() {
        ensure!(
            score.option_id == format!("choice-{}", index + 1),
            "probabilities must preserve the supplied choice order"
        );
        ensure!(
            score.logit.is_finite()
                && score.probability.is_finite()
                && (0.0..=1.0).contains(&score.probability),
            "choice scores must be finite probabilities in [0, 1]"
        );
    }
    let sum: f64 = result.scores.iter().map(|score| score.probability).sum();
    ensure!(
        (sum - 1.0).abs() <= PROBABILITY_TOLERANCE,
        "choice probabilities must sum to one"
    );
    // Validate every row before the first write; malformed results must not
    // leave a partial list that looks like a valid subset of the choices.
    for score in &result.scores {
        writeln!(writer, "{}", score.probability)?;
    }
    writer.flush()?;
    Ok(())
}

fn write_json(writer: &mut (impl Write + ?Sized), output: &DecideOutput) -> Result<()> {
    let encoded = facet_json::to_string(output)?;
    writeln!(writer, "{encoded}")?;
    writer.flush()?;
    Ok(())
}

pub fn run(
    mut options: DecideCli,
    output_format: Option<OutputFormat>,
    cancellation: CancellationToken,
) -> Result<crate::cli::cli_output::CliOutput> {
    if let Some(command) = options.command.take() {
        options.validate_model_discovery()?;
        return command.invoke(&TeamyLlmService::from_default_dirs()?, output_format);
    }
    // Waiting on a producer is unbounded; finite inference scales with repeat count.
    let elapsed_duration_warn_threshold = options.elapsed_duration_warn_threshold();
    let text_mode = options.uses_text_input();
    let output_format = output_format.unwrap_or(OutputFormat::Text);
    ensure!(
        output_format != OutputFormat::Csv,
        "decide supports text, JSON or TSV; CSV is not supported"
    );
    options
        .validate()
        .wrap_err(crate::safe_failure::SafeFailure::InvalidInput)?;
    let bytes = if text_mode {
        let request = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(command_request(&mut options, &cancellation))?;
        // Once translated, both transports follow exactly the same validated
        // numerical engine and capability checks.
        let bytes = facet_json::to_string(&request)?.into_bytes();
        options.choice.clear();
        options.choice_template.clear();
        bytes
    } else {
        read_request(options.request.take(), &cancellation)?
    };
    let presentation = if output_format == OutputFormat::Json {
        None
    } else {
        Some(super::presentation::Presentation::from_request(
            &teamy_llm_service::decision::decode_request(&bytes)?,
        ))
    };
    // Flush the answer before a local runner releases its mapped weights.
    // The runner lock and normal synchronous teardown still cover process exit.
    let mut local_engine;
    let output = if let Some(address) = options.execution.endpoint()? {
        let config = options.decision_config(true)?;
        let request_json = String::from_utf8(bytes).wrap_err("request must be UTF-8 JSON")?;
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .wrap_err("cannot create decision IPC runtime")?
            .block_on(crate::cli::daemon_client::decide_remote(
                &address,
                config,
                request_json,
                cancellation.clone(),
                &mut crate::remote_logging::replay,
            ))?
    } else {
        local_engine = DecisionEngine::new(options)?;
        local_engine.evaluate_json(&bytes, cancellation.clone())?
    };
    crate::bail_if_cancelled(&cancellation)?;
    let mut stdout = io::stdout().lock();
    match output_format {
        OutputFormat::Text => presentation
            .ok_or_else(|| eyre!("Missing text presentation"))?
            .write_text(
                &mut stdout,
                &output,
                io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none(),
            ),
        OutputFormat::Tsv => presentation
            .ok_or_else(|| eyre!("Missing TSV presentation"))?
            .write_tsv(&mut stdout, &output),
        OutputFormat::Json => write_json(&mut stdout, &output),
        OutputFormat::Csv => unreachable!("validated output format"),
    }?;
    Ok(crate::cli::cli_output::CliOutput::none(
        elapsed_duration_warn_threshold,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_llm_core::ModelSelector;
    use teamy_llm_core::finite_choice::{FiniteChoiceRequest, FiniteChoiceScore};
    use teamy_llm_julia_common::julia_capabilities;
    const VALID: &str = r#"{"version":1,"model":"julia-1","input":{"text":"Sort a note","visuals":[]},"options":[{"id":"writing","content":{"text":"Writing programs","visuals":[]}},{"id":"playing","content":{"text":"Playing games","visuals":[]}}]}"#;

    #[test]
    fn decision_discovery_rejects_inference_options_without_reading_a_registry() {
        let options = parse_decide(&["decide", "model", "list"]);
        assert!(options.command.is_some());
        options.validate_model_discovery().unwrap();
        for flags in [
            vec!["--model", "qwen"],
            vec!["--provider", "qwen"],
            vec!["--model-dir", "missing"],
            vec!["--question", "criterion"],
        ] {
            let mut arguments = vec!["decide", "model", "list"];
            arguments.extend(flags);
            let options = parse_decide(&arguments);
            assert!(
                run(options, None, CancellationToken::new())
                    .unwrap_err()
                    .to_string()
                    .contains("inference options")
            );
        }
    }

    #[tokio::test]
    async fn decision_selection_preserves_direct_input_and_rejects_unknown_models_before_io() {
        let mut options = parse_decide(&[
            "decide",
            "--prompt",
            "What language?",
            "--choice",
            "Rust",
            "--choice",
            "Python",
            "--question",
            "Choose a language",
        ]);
        options.validate().unwrap();
        let request = command_request(&mut options, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(request.model.as_deref(), Some("julia-1"));
        assert_eq!(request.input.text.as_deref(), Some("What language?"));
        assert_eq!(request.question.as_deref(), Some("Choose a language"));
        let mut options = parse_decide(&[
            "decide",
            "--prompt",
            "What language?",
            "--choice",
            "Rust",
            "--choice",
            "Python",
            "--model",
            teamy_llm_service::decision::DecisionModel::Qwen.name(),
        ]);
        options.validate().unwrap();
        let request = command_request(&mut options, &CancellationToken::new())
            .await
            .unwrap();
        let config = options.decision_config(false).unwrap();
        let bytes = facet_json::to_string(&request).unwrap();
        assert!(teamy_llm_service::decision::is_qwen_request(&config, bytes.as_bytes()).unwrap());
        for name in ["qwen", "qwopus-3.5-9b-coder-q4-k-m"] {
            let options = parse_decide(&[
                "decide",
                "--model",
                name,
                "--prompt-template",
                "{% image \"missing.png\" %}",
                "--choice",
                "a",
                "--choice",
                "b",
            ]);
            let error = run(options, None, CancellationToken::new()).unwrap_err();
            assert!(
                error
                    .downcast_ref::<crate::safe_failure::SafeFailure>()
                    .is_some()
            );
            // Preserve reviewed terminal context and detailed internal causes separately.
            assert!(!crate::entrypoint::default_failure_message(&error).contains(name));
            let causes = error
                .chain()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("\n");
            assert!(causes.contains(name));
            assert!(causes.contains("decide model list"));
            assert!(!causes.contains("cannot open"));
        }
        let question_only = parse_decide(&[
            "decide",
            "--question",
            "What language?",
            "--choice",
            "Rust",
            "--choice",
            "Python",
        ]);
        let error = question_only.validate().unwrap_err().to_string();
        assert!(error.contains("--prompt"));
        assert!(error.contains("--question sets the selection criterion"));
    }

    #[tokio::test]
    async fn templates_are_explicit_and_variables_remain_literal() {
        let mut options = parse_decide(&[
            "decide",
            "--provider",
            "qwen",
            "--prompt-template",
            "{{ literal }}",
            "--choice-template",
            "{{ option }}",
            "--choice-template",
            "second",
            "--var",
            "literal={% image \"missing.png\" %}",
            "--var",
            "option=first",
        ]);
        options.validate().unwrap();
        let request = command_request(&mut options, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(
            request.input.text.as_deref(),
            Some("{% image \"missing.png\" %}")
        );
        assert!(request.input_content.is_none());
        assert_eq!(request.options[0].content.text.as_deref(), Some("first"));
        assert_eq!(request.options[1].id, "choice-2");
        let mut options = parse_decide(&[
            "decide",
            "--prompt",
            "{{ literal }}",
            "--choice",
            "{% image \"missing.png\" %}",
            "--choice",
            "second",
        ]);
        let request = command_request(&mut options, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(request.input.text.as_deref(), Some("{{ literal }}"));
        assert_eq!(
            request.options[0].content.text.as_deref(),
            Some("{% image \"missing.png\" %}")
        );
    }

    #[test]
    fn qwen_selection_and_template_modes_are_validated_without_loading() {
        let named = parse_decide(&[
            "decide",
            "--model",
            teamy_llm_burn_qwen35::model::ORCA_QWEN_MODEL_NAME,
            "--prompt",
            "source",
            "--choice",
            "first",
            "--choice",
            "second",
            "--context-tokens",
            "8192",
            "--strict",
        ]);
        assert!(named.validate().is_ok());
        for arguments in [
            vec!["decide", "--provider", "qwen", "--device", "cpu"],
            vec!["decide", "--provider", "qwen", "--model-dir", "model"],
            vec![
                "decide",
                "--prompt",
                "source",
                "--prompt-template",
                "source",
                "--choice",
                "first",
                "--choice",
                "second",
            ],
            vec![
                "decide",
                "--prompt",
                "source",
                "--choice",
                "first",
                "--choice-template",
                "second",
            ],
        ] {
            assert!(parse_decide(&arguments).validate().is_err());
        }
    }

    fn parse_decide(arguments: &[&str]) -> DecideCli {
        let cli = crate::cli::parse(arguments.iter().copied())
            .into_result()
            .unwrap();
        let crate::cli::Command::Decide(options) = cli.value.command else {
            panic!("decide command")
        };
        options
    }

    fn synthetic_output() -> DecideOutput {
        DecideOutput {
            version: 1,
            task: "finite-choice".into(),
            model: "julia-1".into(),
            provider: "native".into(),
            device: "cuda".into(),
            question: EncodingPolicy::default().question,
            encoding_policy: Some(EncodingPolicy::default()),
            token_count: 1,
            option_count: 2,
            load_ms: 0.0,
            inference_ms: vec![1.0],
            best_option_id: "choice-2".into(),
            result: FiniteChoiceResult {
                scores: vec![
                    FiniteChoiceScore {
                        option_id: "choice-1".into(),
                        logit: 0.25_f64.ln(),
                        probability: 0.25,
                    },
                    FiniteChoiceScore {
                        option_id: "choice-2".into(),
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
    fn repeated_choice_flags_preserve_order_unicode_and_duplicate_labels() {
        let options = parse_decide(&[
            "decide",
            "--model-dir",
            "synthetic-model",
            "--model",
            "julia-1",
            "--prompt",
            "  Où ranger café ?\n",
            "--choice",
            "β",
            "--choice",
            "café",
            "--choice",
            "β",
        ]);
        options.validate().unwrap();
        assert_eq!(options.provider, DecisionProvider::Native);
        assert_eq!(options.choice, ["β", "café", "β"]);
        let request = text_request(
            options.prompt.unwrap(),
            &options.choice,
            options.model,
            options.question,
        )
        .unwrap();
        assert_eq!(request.input.text.as_deref(), Some("  Où ranger café ?\n"));
        assert_eq!(request.options[0].id, "choice-1");
        assert_eq!(request.options[2].id, "choice-3");
        assert_eq!(request.options[2].content.text.as_deref(), Some("β"));
        let encoded = facet_json::to_string(&request).unwrap();
        let decoded = decode_request(encoded.as_bytes()).unwrap();
        assert_eq!(decoded.options, request.options);
        assert_eq!(decoded.input, request.input);
        FiniteChoiceRequest {
            selector: ModelSelector::default(),
            input: decoded.input,
            options: decoded.options,
        }
        .validate_for(&julia_capabilities())
        .unwrap();
    }

    #[test]
    fn text_flags_reject_mixed_transport_missing_fields_and_empty_labels() {
        for input_flags in [
            vec!["--prompt", "text"],
            vec!["--choice", "a", "--choice", "b"],
            vec!["--prompt", "", "--choice", "a", "--choice", "b"],
            vec!["--prompt", "text", "--choice", "a", "--choice", " "],
            vec![
                "--request",
                VALID,
                "--prompt",
                "text",
                "--choice",
                "a",
                "--choice",
                "b",
            ],
        ] {
            let mut arguments = vec!["decide", "--model-dir", "synthetic-model"];
            arguments.extend(input_flags);
            assert!(parse_decide(&arguments).validate().is_err());
        }
        for count in [0, 1, 21] {
            let choices = vec!["option".to_owned(); count];
            assert!(text_request("text".into(), &choices, None, None).is_err());
        }
        for count in [2, 20] {
            let choices = vec!["option".to_owned(); count];
            assert!(text_request("text".into(), &choices, None, None).is_ok());
        }
        assert!(text_request("\n\t".into(), &["a".into(), "b".into()], None, None).is_err());
    }

    #[test]
    fn explicit_dash_selects_text_stdin_without_changing_choice_order() {
        let options = parse_decide(&[
            "decide",
            "--model-dir",
            "synthetic-model",
            "--prompt",
            "-",
            "--choice",
            "a",
            "--choice",
            "b",
        ]);
        options.validate().unwrap();
        assert_eq!(options.prompt.as_deref(), Some("-"));
        assert_eq!(options.choice, ["a", "b"]);
        let prompt = "  café\n$(not-a-command)\r\n";
        let bytes = read_bounded(prompt.as_bytes(), &CancellationToken::default()).unwrap();
        let decoded = String::from_utf8(bytes).unwrap();
        let request = text_request(decoded, &options.choice, None, None).unwrap();
        assert_eq!(request.input.text.as_deref(), Some(prompt));
        assert_eq!(request.model.as_deref(), Some("julia-1"));
    }

    #[test]
    fn probability_lines_preserve_choice_order_and_prevalidate_all_rows() {
        let output = synthetic_output();
        let mut bytes = Vec::new();
        write_probabilities(&mut bytes, &output.result, output.option_count).unwrap();
        assert_eq!(bytes, b"0.25\n0.75\n");

        let mut precise = output.result.clone();
        precise.scores[0].probability = 0.000_000_001;
        precise.scores[1].probability = 0.999_999_999;
        bytes.clear();
        write_probabilities(&mut bytes, &precise, output.option_count).unwrap();
        assert_eq!(bytes, b"0.000000001\n0.999999999\n");

        let mut invalid = output.result.clone();
        invalid.scores[1].probability = f64::NAN;
        bytes.clear();
        assert!(write_probabilities(&mut bytes, &invalid, output.option_count).is_err());
        assert!(bytes.is_empty());
        invalid = output.result.clone();
        invalid.scores.swap(0, 1);
        assert!(write_probabilities(&mut bytes, &invalid, output.option_count).is_err());
        assert!(bytes.is_empty());
        invalid = output.result.clone();
        invalid.scores[1].probability = 0.5;
        assert!(write_probabilities(&mut bytes, &invalid, output.option_count).is_err());
        assert!(bytes.is_empty());
        assert!(write_probabilities(&mut bytes, &output.result, 3).is_err());
        assert!(bytes.is_empty());
    }

    #[test]
    fn structured_decision_json_retains_ids_order_and_metadata() {
        let mut output = synthetic_output();
        output.result.scores[0].probability = 0.123_456_789_012_345_6;
        output.result.scores[1].probability = 1.0 - output.result.scores[0].probability;
        let mut bytes = Vec::new();
        write_json(&mut bytes, &output).unwrap();
        assert!(bytes.ends_with(b"\n"));
        let text = std::str::from_utf8(&bytes).unwrap();
        let decoded: DecideOutput = facet_json::from_str(text).unwrap();
        assert_eq!(decoded.version, 1);
        assert_eq!(decoded.option_count, 2);
        assert_eq!(decoded.result, output.result);
        assert_eq!(decoded.provider, "native");
        assert_eq!(decoded.inference_ms, [1.0]);
    }

    #[test]
    fn text_and_json_output_propagate_writer_and_flush_failures() {
        struct FailingWriter {
            fail_write: bool,
        }
        impl Write for FailingWriter {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if self.fail_write {
                    Err(io::Error::other("closed sink"))
                } else {
                    Ok(bytes.len())
                }
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::other("cannot flush sink"))
            }
        }
        let output = synthetic_output();
        for fail_write in [true, false] {
            assert!(
                write_probabilities(
                    &mut FailingWriter { fail_write },
                    &output.result,
                    output.option_count
                )
                .is_err()
            );
            assert!(write_json(&mut FailingWriter { fail_write }, &output).is_err());
        }
    }
    #[test]
    fn request_transport_preserves_ids_and_rejects_schema_drift() {
        let parsed = decode_request(VALID.as_bytes()).unwrap();
        assert_eq!(parsed.options[1].id, "playing");
        assert!(
            decode_request(VALID.replace("\"version\":1", "\"version\":2").as_bytes()).is_err()
        );
        assert!(
            decode_request(
                VALID
                    .replace("\"version\":1", "\"typo\":1,\"version\":1")
                    .as_bytes()
            )
            .is_err()
        );
        assert!(decode_request(&[0xff]).is_err());
        assert!(read_bounded(io::repeat(b' '), &CancellationToken::default()).is_err());
    }
    #[test]
    fn capability_validation_rejects_visuals_and_duplicate_ids() {
        let mut wire = decode_request(VALID.as_bytes()).unwrap();
        wire.options[1].id = wire.options[0].id.clone();
        let mut request = FiniteChoiceRequest {
            selector: ModelSelector::default(),
            input: wire.input,
            options: wire.options,
        };
        assert!(request.validate_for(&julia_capabilities()).is_err());
        request.options[1].id = "playing".into();
        request
            .input
            .visuals
            .push(teamy_llm_core::finite_choice::VisualInput {
                format: teamy_llm_core::finite_choice::VisualFormat::Png,
                bytes: vec![1],
            });
        assert!(request.validate_for(&julia_capabilities()).is_err());
    }
    #[test]
    fn resident_engine_rejects_bad_requests_before_artifact_reads() {
        let cli = crate::cli::parse([
            "decide",
            "--provider",
            "native",
            "--model-dir",
            "deliberately-missing-artifacts",
            "--model",
            "julia-1",
        ])
        .into_result()
        .unwrap();
        let crate::cli::Command::Decide(options) = cli.value.command else {
            panic!("decide")
        };
        let mut engine = DecisionEngine::new(options).unwrap();
        let error = engine
            .evaluate_json(
                VALID.replace("\"version\":1", "\"version\":2").as_bytes(),
                CancellationToken::default(),
            )
            .unwrap_err();
        assert!(error.to_string().contains("version"));
        assert!(
            engine
                .engine
                .as_ref()
                .is_none_or(|engine| !engine.has_loaded_artifacts())
        );
        let invalid_ids = VALID.replace("\"playing\"", "\"writing\"");
        assert!(
            engine
                .evaluate_json(invalid_ids.as_bytes(), CancellationToken::default())
                .is_err()
        );
        assert!(
            engine
                .engine
                .as_ref()
                .is_none_or(|engine| !engine.has_loaded_artifacts())
        );
    }
    #[test]
    fn provider_selection_and_no_positional_shortcut_are_enforced() {
        fn parsed(arguments: &[&str]) -> Result<DecideCli> {
            let cli = crate::cli::parse(arguments.iter().copied()).into_result()?;
            let crate::cli::Command::Decide(options) = cli.value.command else {
                panic!("decide command")
            };
            options.validate()?;
            Ok(options)
        }
        assert!(parsed(&["decide", "--provider", "native", "--model-dir", "model"]).is_ok());
        assert!(parsed(&["decide", "src.txt", "dest.txt"]).is_err());
        assert!(parsed(&["decide", "--provider", "onnx", "--model-dir", "model"]).is_err());
        assert!(
            parsed(&[
                "decide",
                "--provider",
                "native",
                "--model-dir",
                "model",
                "--repeat",
                "0"
            ])
            .is_err()
        );
    }
}

#[cfg(test)]
mod elapsed_budget_tests {
    use super::*;
    fn options(arguments: &[&str]) -> DecideCli {
        match crate::cli::parse(arguments.iter().copied())
            .into_result()
            .unwrap()
            .value
            .command
        {
            crate::cli::Command::Decide(options) => options,
            _ => panic!("expected decide"),
        }
    }
    #[test]
    fn explicit_and_implicit_request_stdin_are_exempt() {
        for arguments in [
            vec!["decide"],
            vec!["decide", "--request", "-"],
            vec!["decide", "--prompt", "-", "--choice", "a", "--choice", "b"],
        ] {
            assert_eq!(options(&arguments).elapsed_duration_warn_threshold(), None);
        }
    }
    #[test]
    fn finite_and_literal_dash_inputs_keep_workload_budgets() {
        for arguments in [
            vec!["decide", "--request", "{}"],
            vec!["decide", "--request", "@input.json"],
            vec![
                "decide",
                "--prompt",
                "literal -",
                "--choice",
                "-",
                "--choice",
                "b",
            ],
            vec![
                "decide",
                "--prompt-template",
                "-",
                "--choice",
                "a",
                "--choice",
                "b",
            ],
        ] {
            assert_eq!(
                options(&arguments).elapsed_duration_warn_threshold(),
                Some(Duration::from_secs(40))
            );
        }
        assert_eq!(
            options(&["decide", "--request", "{}", "--repeat", "3"])
                .elapsed_duration_warn_threshold(),
            Some(Duration::from_secs(60))
        );
    }
    #[tokio::test]
    async fn dash_in_inline_template_is_literal_input_without_stdin_acquisition() {
        let mut options = options(&[
            "decide",
            "--prompt-template",
            "-",
            "--choice",
            "a",
            "--choice",
            "b",
        ]);
        options.validate().unwrap();
        let request = command_request(&mut options, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(request.input.text.as_deref(), Some("-"));
    }
}
