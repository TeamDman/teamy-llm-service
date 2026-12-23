use crate::cli::{
    model_selection::ModelSelectionArgs,
    output::{OutputFormat, emit_report},
};
use eyre::{Result, WrapErr, ensure};
use facet::Facet;
use figue as args;
use std::io::{self, Write};
use std::time::Instant;
use teamy_cancellation::CancellationToken;
use teamy_llm_core::{
    GenerateContent, GenerateContentPart, GenerateEvent, GenerateRequest, GenerateResult,
    ThinkingMode,
};
use teamy_llm_service::TeamyLlmService;

/// Generate text from the local model and stream it to stdout.
///
/// Orca accepts PNG/JPEG images in explicit Liquid templates after --with-mmproj preparation.
/// --context-tokens sets the total text/image-input plus output capacity.
/// Generation continues until the model ends its response unless --max-new-tokens is supplied.
/// --timeout-ms excludes queue/language loading but includes first vision loading; global
/// --stop-after-duration cooperatively cancels from CLI startup.
#[derive(Debug, Facet)]
pub struct PromptCli {
    #[facet(flatten, default)]
    pub selection: ModelSelectionArgs,
    #[facet(flatten, default)]
    pub execution: crate::cli::daemon_args::DaemonArgs,
    /// Optional text-generation system prompt.
    #[facet(args::named)]
    pub system_prompt: Option<String>,
    /// Enable reasoning; --no-thinking selects the default direct mode.
    #[facet(args::named, default)]
    pub thinking: bool,
    /// Positive generation limit. Omit to continue until the model ends its response.
    #[facet(args::named)]
    pub max_new_tokens: Option<usize>,
    /// Generation timeout after language loading; includes first vision loading.
    #[facet(args::named)]
    pub timeout_ms: Option<u64>,
    /// Positive total formatted input and output token capacity.
    #[facet(args::named)]
    pub context_tokens: Option<u32>,
    /// Reject token budgets that exceed model or available memory capacity instead of warning.
    #[facet(args::named, default)]
    pub strict: bool,
    /// Explicit Liquid template; images use {% image "local path.png" %}.
    #[facet(args::named)]
    pub template: Option<String>,
    /// UTF-8 Liquid template file, or - for bounded stdin. Image paths use the invocation directory.
    #[facet(args::named)]
    pub template_file: Option<String>,
    /// Repeat name=value to supply literal text variables; values are never reparsed.
    #[facet(args::named, default)]
    pub var: Vec<String>,
    /// Preview ordered template parts without opening images or loading any model.
    #[facet(args::named, default)]
    pub render_only: bool,
    /// Prompt text, or a solitary - for bounded UTF-8 stdin.
    /// Put literal flag-like text after --.
    #[facet(args::positional, default)]
    pub prompt: Vec<String>,
}
#[derive(Debug, Facet)]
#[facet(rename_all = "kebab-case")]
struct PromptOutput {
    version: u32,
    elapsed_ms: f64,
    result: GenerateResult,
}

pub fn generation_request(
    _service: &TeamyLlmService,
    selection: &ModelSelectionArgs,
    system_prompt: Option<String>,
    thinking: bool,
    max_new_tokens: Option<usize>,
    timeout_ms: Option<u64>,
    user_prompt: String,
) -> Result<GenerateRequest> {
    generation_request_with_content(
        _service,
        selection,
        system_prompt,
        thinking,
        max_new_tokens,
        timeout_ms,
        (user_prompt, None),
    )
}

fn generation_request_with_content(
    _service: &TeamyLlmService,
    selection: &ModelSelectionArgs,
    system_prompt: Option<String>,
    thinking: bool,
    max_new_tokens: Option<usize>,
    timeout_ms: Option<u64>,
    input: (String, Option<GenerateContent>),
) -> Result<GenerateRequest> {
    let (user_prompt, user_content) = input;
    ensure!(
        !user_prompt.is_empty()
            || user_content
                .as_ref()
                .is_some_and(GenerateContent::contains_images),
        "prompt command requires prompt text"
    );
    ensure!(timeout_ms != Some(0), "--timeout-ms must be at least 1");
    let selector = selection.to_selector()?;
    let thinking_mode = if thinking {
        ThinkingMode::Thinking
    } else {
        ThinkingMode::Direct
    };
    ensure!(
        max_new_tokens != Some(0),
        "--max-new-tokens must be at least 1"
    );
    Ok(GenerateRequest {
        conversation: None,
        selector,
        system_prompt,
        user_prompt,
        user_content,
        thinking_mode,
        max_new_tokens,
        timeout_ms,
        context_tokens: None,
        strict: false,
    })
}

impl PromptCli {
    fn elapsed_duration_warn_threshold(&self) -> Option<std::time::Duration> {
        // Match acquisition, not the appearance of a dash in literal/template text.
        let waits_for_stdin = self.template_file.as_deref() == Some("-")
            || (self.template.is_none()
                && self.template_file.is_none()
                && super::prompt_input::uses_stdin(&self.prompt));
        if waits_for_stdin {
            None
        } else if self.render_only {
            Some(std::time::Duration::from_secs(3))
        } else {
            // Completion expectation, not a generation timeout or watchdog.
            Some(std::time::Duration::from_secs(30).saturating_add(
                std::time::Duration::from_millis(self.timeout_ms.unwrap_or(60_000)),
            ))
        }
    }
    pub fn into_request(self, service: &TeamyLlmService) -> Result<GenerateRequest> {
        self.into_request_with_content(service, None)
    }
    fn into_request_with_content(
        self,
        service: &TeamyLlmService,
        content: Option<GenerateContent>,
    ) -> Result<GenerateRequest> {
        ensure!(
            self.context_tokens != Some(0),
            "--context-tokens must be at least 1"
        );
        let mut request = generation_request_with_content(
            service,
            &self.selection,
            self.system_prompt,
            self.thinking,
            self.max_new_tokens,
            self.timeout_ms,
            (self.prompt.join(" "), content),
        )?;
        request.context_tokens = self.context_tokens;
        request.strict = self.strict;
        Ok(request)
    }
    #[tracing::instrument(level = "debug", name = "llm_prompt", skip_all)]
    pub async fn invoke(
        self,
        service: &TeamyLlmService,
        output: Option<OutputFormat>,
        cancellation: CancellationToken,
    ) -> Result<crate::cli::cli_output::CliOutput> {
        let elapsed_duration_warn_threshold = self.elapsed_duration_warn_threshold();
        self.run(service, output, cancellation).await?;
        Ok(crate::cli::cli_output::CliOutput::none(
            elapsed_duration_warn_threshold,
        ))
    }

    async fn run(
        mut self,
        service: &TeamyLlmService,
        output: Option<OutputFormat>,
        cancellation: CancellationToken,
    ) -> Result<()> {
        ensure!(
            matches!(output, None | Some(OutputFormat::Text | OutputFormat::Json)),
            "prompt supports text or JSON output"
        );
        let requested_at = Instant::now();
        let address = self.execution.endpoint()?;
        super::template_input::validate_inputs(
            &self.prompt,
            self.template.as_deref(),
            self.template_file.as_deref(),
            &self.var,
            self.render_only,
        )?;
        if !self.render_only {
            ensure!(
                self.max_new_tokens != Some(0),
                "--max-new-tokens must be at least 1"
            );
            ensure!(
                self.timeout_ms != Some(0),
                "--timeout-ms must be at least 1"
            );
            ensure!(
                self.context_tokens != Some(0),
                "--context-tokens must be at least 1"
            );
            self.selection.to_selector()?;
            if address.is_some() {
                ensure!(
                    self.selection.model_dir.is_none(),
                    "daemon prompts use named --model selections; --model-dir is local only"
                );
            }
        }
        let content = if self.template.is_some() || self.template_file.is_some() {
            let rendered = super::template_input::render(
                self.template.take(),
                self.template_file.take(),
                &self.var,
                &cancellation,
            )
            .await?;
            if self.render_only {
                emit_report(&rendered, output)?;
                return Ok(());
            }
            let base_dir =
                std::env::current_dir().wrap_err("Cannot resolve invocation directory")?;
            let content =
                super::template_input::acquire(rendered, &base_dir, &cancellation).await?;
            if content.contains_images() {
                Some(content)
            } else {
                self.prompt = vec![
                    content
                        .parts
                        .into_iter()
                        .map(|part| match part {
                            GenerateContentPart::Text { text } => text,
                            GenerateContentPart::Image { .. } => unreachable!("No image parts"),
                        })
                        .collect::<String>(),
                ];
                None
            }
        } else {
            self.prompt = vec![
                super::prompt_input::resolve_prompt(
                    std::mem::take(&mut self.prompt),
                    &cancellation,
                )
                .await?,
            ];
            None
        };
        if let Some(address) = address.as_deref()
            && self.selection.model.is_none()
        {
            let default =
                crate::cli::daemon_client::default_model_remote(address, cancellation.clone())
                    .await?;
            tracing::debug!(model = %default.model_name, "No --model supplied; using the daemon's configured default. Specify --model for reproducible selection.");
            self.selection.model = Some(default.model_name);
        }
        ensure!(
            self.context_tokens != Some(0),
            "--context-tokens must be at least 1"
        );
        if self.selection.model.is_none() && self.selection.model_dir.is_none() {
            tracing::debug!(
                "No --model supplied; using the configured default. Specify --model for reproducible selection. Run `teamy-llm model default show` to inspect the default and `teamy-llm model list` to inspect available models."
            );
        }
        let request = self.into_request_with_content(service, content)?;
        let stream_text = output != Some(OutputFormat::Json);
        let mut stdout = io::stdout();
        let mut observer = PromptObserver {
            writer: &mut stdout,
            stream_text,
            requested_at,
            first_token: true,
            first_visible: true,
        };
        let result = if let Some(address) = address.as_deref() {
            crate::cli::daemon_client::generate_remote(
                address,
                request,
                cancellation.clone(),
                &mut |event| {
                    observer.observe(event).map_err(|error| {
                        teamy_llm_core::ServiceError::new(
                            teamy_llm_core::ServiceErrorKind::Internal,
                            error.to_string(),
                        )
                    })
                },
                &mut crate::remote_logging::replay,
            )
            .await?
        } else {
            service.generate_with_cancellation(request, Some(cancellation), &mut |event| {
                observer.observe(event).map_err(|error| {
                    teamy_llm_core::ServiceError::new(
                        teamy_llm_core::ServiceErrorKind::Internal,
                        error.to_string(),
                    )
                })
            })?
        };
        if stream_text {
            writeln!(stdout)?;
            stdout.flush()?;
        } else {
            emit_report(
                &PromptOutput {
                    version: 1,
                    elapsed_ms: requested_at.elapsed().as_secs_f64() * 1000.0,
                    result,
                },
                Some(OutputFormat::Json),
            )?;
        }
        Ok(())
    }
}

struct PromptObserver<'a, W> {
    writer: &'a mut W,
    stream_text: bool,
    requested_at: Instant,
    first_token: bool,
    first_visible: bool,
}
impl<W: Write> PromptObserver<'_, W> {
    fn observe(&mut self, event: GenerateEvent) -> io::Result<()> {
        match event {
            GenerateEvent::Token { text, .. } => {
                if self.first_token {
                    tracing::debug!(
                        elapsed_ms = self.requested_at.elapsed().as_secs_f64() * 1000.0,
                        "first generated token"
                    );
                    self.first_token = false;
                }
                // Empty tokens, whitespace and format controls do not qualify
                // as the first visible model text. JSON records are emitted
                // only after the complete result; this event records readiness.
                // Log before writing so the diagnostic cannot split the first
                // visible token from the rest of its streamed response.
                let first_visible_ready = self.first_visible && has_visible_text(&text);
                if first_visible_ready {
                    tracing::debug!(
                        elapsed_ms = self.requested_at.elapsed().as_secs_f64() * 1000.0,
                        streaming_to_stdout = self.stream_text,
                        "first visible model text"
                    );
                }
                if self.stream_text {
                    self.writer.write_all(text.as_bytes())?;
                    self.writer.flush()?;
                }
                // A readiness diagnostic does not establish that output was
                // delivered. Leave the state unchanged if writing or flushing
                // fails, and propagate that failure to the caller.
                if first_visible_ready {
                    self.first_visible = false;
                }
            }
            GenerateEvent::Failed { message } => tracing::error!(message, "generation failed"),
            _ => {}
        }
        Ok(())
    }
}
fn has_visible_text(text: &str) -> bool {
    text.chars().any(|character| {
        !character.is_whitespace()
            && !character.is_control()
            && !matches!(character, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{feff}')
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use teamy_llm_burn_qwen35::paths::{AppHome, CacheHome};

    // These fixtures exercise the same tracing callsites with and without a scoped
    // subscriber. Keep callsite registration/interest changes out of each other's runs.
    static OBSERVER_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[derive(Clone)]
    struct RecordingSink(Arc<Mutex<Vec<u8>>>);

    impl Write for RecordingSink {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn first_visible_diagnostic_precedes_streamed_text_in_a_shared_terminal_sink() {
        let _guard = OBSERVER_TEST_LOCK.lock().unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let mut output = RecordingSink(captured.clone());
        let diagnostics = output.clone();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_target(false)
            .with_max_level(tracing::Level::DEBUG)
            .with_writer(move || diagnostics.clone())
            .finish();

        tracing::subscriber::with_default(subscriber, || {
            let mut observer = PromptObserver {
                writer: &mut output,
                stream_text: true,
                requested_at: Instant::now(),
                first_token: true,
                first_visible: true,
            };
            for (token_id, text) in [(1, "The"), (2, " sky appears blue.")] {
                observer
                    .observe(GenerateEvent::Token {
                        token_id,
                        text: text.into(),
                    })
                    .unwrap();
            }
        });

        let captured = String::from_utf8(captured.lock().unwrap().clone()).unwrap();
        let first_token = captured.find("first generated token").unwrap();
        let first_visible = captured.find("first visible model text").unwrap();
        let text = captured.find("The sky appears blue.").unwrap();
        assert!(first_token < first_visible);
        assert!(first_visible < text);
        assert!(captured[..text].ends_with('\n'));
        assert!(captured[..text].contains("streaming_to_stdout=true"));
        assert!(captured.ends_with("The sky appears blue."));
        assert_eq!(captured.matches("first visible model text").count(), 1);
    }

    #[test]
    fn omitted_generation_limit_is_unlimited_in_direct_and_thinking_modes() {
        // Building a request must not read models or the default-model record
        // merely to invent a generation length.
        let service = TeamyLlmService::new(
            AppHome("synthetic-app-home".into()),
            CacheHome("synthetic-cache-home".into()),
        );
        for thinking in [false, true] {
            let request = generation_request(
                &service,
                &ModelSelectionArgs::default(),
                None,
                thinking,
                None,
                None,
                "example".into(),
            )
            .unwrap();
            assert_eq!(request.max_new_tokens, None);
            assert_eq!(
                request.thinking_mode,
                if thinking {
                    ThinkingMode::Thinking
                } else {
                    ThinkingMode::Direct
                }
            );
            assert!(!request.strict);
        }
    }

    #[test]
    fn parser_preserves_explicit_large_budgets_and_strict_without_clamping() {
        let cli = crate::cli::parse([
            "prompt",
            "--max-new-tokens",
            "300000",
            "--context-tokens",
            "300000",
            "--strict",
            "example",
        ])
        .into_result()
        .unwrap()
        .value;
        let crate::cli::Command::Prompt(prompt) = cli.command else {
            panic!("prompt");
        };
        let service = TeamyLlmService::new(
            AppHome("synthetic-app-home".into()),
            CacheHome("synthetic-cache-home".into()),
        );
        let request = prompt.into_request(&service).unwrap();
        assert_eq!(request.max_new_tokens, Some(300000));
        assert_eq!(request.context_tokens, Some(300000));
        assert!(request.strict);
    }

    #[test]
    fn request_rejects_only_an_explicit_zero_generation_limit() {
        let service = TeamyLlmService::new(
            AppHome("synthetic-app-home".into()),
            CacheHome("synthetic-cache-home".into()),
        );
        let error = generation_request(
            &service,
            &ModelSelectionArgs::default(),
            None,
            false,
            Some(0),
            None,
            "example".into(),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("--max-new-tokens must be at least 1")
        );
    }

    #[test]
    fn empty_tokens_do_not_count_as_visible_and_json_does_not_stream() {
        let _guard = OBSERVER_TEST_LOCK.lock().unwrap();
        let mut bytes = Vec::new();
        let mut observer = PromptObserver {
            writer: &mut bytes,
            stream_text: false,
            requested_at: Instant::now(),
            first_token: true,
            first_visible: true,
        };
        for text in ["", "\n \t", "\u{200b}\u{202e}"] {
            observer
                .observe(GenerateEvent::Token {
                    token_id: 1,
                    text: text.into(),
                })
                .unwrap();
            assert!(observer.first_visible);
        }
        observer
            .observe(GenerateEvent::Token {
                token_id: 2,
                text: "café".into(),
            })
            .unwrap();
        assert!(!observer.first_visible);
        assert!(bytes.is_empty());
    }

    #[test]
    fn streamed_unicode_is_preserved_and_writer_failures_are_errors() {
        let _guard = OBSERVER_TEST_LOCK.lock().unwrap();
        let mut bytes = Vec::new();
        let mut observer = PromptObserver {
            writer: &mut bytes,
            stream_text: true,
            requested_at: Instant::now(),
            first_token: true,
            first_visible: true,
        };
        observer
            .observe(GenerateEvent::Token {
                token_id: 1,
                text: "café\n".into(),
            })
            .unwrap();
        assert_eq!(bytes, "café\n".as_bytes());
        struct Broken;
        impl Write for Broken {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::Error::other("closed sink"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut broken = Broken;
        let mut observer = PromptObserver {
            writer: &mut broken,
            stream_text: true,
            requested_at: Instant::now(),
            first_token: true,
            first_visible: true,
        };
        assert!(
            observer
                .observe(GenerateEvent::Token {
                    token_id: 1,
                    text: "x".into()
                })
                .is_err()
        );
        assert!(observer.first_visible);

        struct Unflushed(Vec<u8>);
        impl Write for Unflushed {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.0.extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::other("cannot flush sink"))
            }
        }
        let mut unflushed = Unflushed(Vec::new());
        let mut observer = PromptObserver {
            writer: &mut unflushed,
            stream_text: true,
            requested_at: Instant::now(),
            first_token: true,
            first_visible: true,
        };
        assert!(
            observer
                .observe(GenerateEvent::Token {
                    token_id: 1,
                    text: "x".into()
                })
                .is_err()
        );
        assert!(observer.first_visible);
        assert_eq!(unflushed.0, b"x");
    }
}

#[cfg(test)]
mod elapsed_budget_tests {
    use super::*;
    fn options(arguments: &[&str]) -> PromptCli {
        match crate::cli::parse(arguments.iter().copied())
            .into_result()
            .unwrap()
            .value
            .command
        {
            crate::cli::Command::Prompt(options) => options,
            _ => panic!("expected prompt"),
        }
    }
    #[test]
    fn only_actual_stdin_sources_are_exempt() {
        for arguments in [
            vec!["prompt", "--", "-"],
            vec!["prompt", "--template-file", "-"],
        ] {
            assert_eq!(options(&arguments).elapsed_duration_warn_threshold(), None);
        }
        for arguments in [
            vec!["prompt"],
            vec!["prompt", "hello"],
            vec!["prompt", "--", "hello", "-"],
            vec!["prompt", "--template", "-"],
        ] {
            assert_eq!(
                options(&arguments).elapsed_duration_warn_threshold(),
                Some(std::time::Duration::from_secs(90))
            );
        }
        assert_eq!(
            options(&["prompt", "--template", "-", "--render-only"])
                .elapsed_duration_warn_threshold(),
            Some(std::time::Duration::from_secs(3))
        );
    }
    #[test]
    fn finite_budget_uses_requested_timeout() {
        assert_eq!(
            options(&["prompt", "--timeout-ms", "2000", "hello"]).elapsed_duration_warn_threshold(),
            Some(std::time::Duration::from_secs(32))
        );
    }
}
