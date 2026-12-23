use std::io;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::cli::{
    cli_output::CliOutput,
    model_selection::ModelSelectionArgs,
    output::{OutputFormat, emit_report},
    tokens::TokenCountReport,
};
use eyre::{Result, WrapErr};
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationToken;
use teamy_llm_service::TeamyLlmService;

/// Count tokens for text, a UTF-8 file, or stdin without loading model weights.
///
/// Supply either --file <path> or positional text (use a solitary - for UTF-8 stdin).
/// Put literal flag-like text after --. Uses the configured default model unless
/// --model or --model-dir is specified.
#[derive(Debug, Facet)]
pub struct TokensCli {
    #[facet(flatten, default)]
    pub selection: ModelSelectionArgs,
    /// UTF-8 text file to tokenize. Cannot be combined with positional text.
    #[facet(args::named)]
    pub file: Option<PathBuf>,
    /// Include tokenizer special tokens (such as BOS/EOS); pass --no-special-tokens to exclude them.
    #[facet(args::named, default = true)]
    pub special_tokens: bool,
    /// Text to tokenize, or a solitary - to read UTF-8 text from stdin.
    /// Put literal flag-like text after --.
    #[facet(args::positional, default)]
    pub text: Vec<String>,
}

impl TokensCli {
    pub fn validate(&self) -> Result<()> {
        super::tokens_input::validate_inputs(self.file.as_deref(), &self.text)?;
        self.selection.to_selector()?;
        Ok(())
    }

    fn elapsed_duration_warn_threshold(&self) -> Option<Duration> {
        let waits_for_stdin = self.file.is_none() && super::tokens_input::uses_stdin(&self.text);
        if waits_for_stdin {
            None
        } else {
            Some(Duration::from_secs(10))
        }
    }

    /// Validate input, resolve text, and count tokens offline via the service tokenizer cache.
    pub async fn execute(
        self,
        service: &TeamyLlmService,
        cancellation: &CancellationToken,
    ) -> Result<TokenCountReport> {
        self.validate()
            .wrap_err(crate::safe_failure::SafeFailure::InvalidInput)?;
        let selector = self
            .selection
            .to_selector()
            .wrap_err(crate::safe_failure::SafeFailure::InvalidInput)?;
        let text = super::tokens_input::resolve_text(self.file, self.text, cancellation).await?;
        crate::bail_if_cancelled(cancellation)?;
        if selector.model.is_none() && selector.model_dir.is_none() {
            tracing::debug!(
                "No --model supplied; using the configured default. Specify --model or --model-dir for reproducible selection."
            );
        }
        let started = Instant::now();
        let result = service.count_tokens(&selector, &text, self.special_tokens)?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        crate::bail_if_cancelled(cancellation)?;
        Ok(TokenCountReport::from_service_result(result, elapsed_ms))
    }

    #[tracing::instrument(level = "debug", name = "llm_tokens", skip_all)]
    pub async fn invoke(
        self,
        service: &TeamyLlmService,
        output: Option<OutputFormat>,
        cancellation: CancellationToken,
    ) -> Result<CliOutput> {
        let elapsed_duration_warn_threshold = self.elapsed_duration_warn_threshold();
        let report = self.execute(service, &cancellation).await?;
        match OutputFormat::resolved(output) {
            OutputFormat::Text => {
                let mut stdout = io::stdout().lock();
                report.write_text(&mut stdout)?;
            }
            format => emit_report(&report, Some(format))?,
        }
        Ok(CliOutput::none(elapsed_duration_warn_threshold))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use teamy_llm_burn_qwen35::{
        model::{
            HF_CONFIG_FILE_NAME, KNOWN_LLM_MODELS, MODEL_FILE_NAME, TOKENIZER_CONFIG_FILE_NAME,
            TOKENIZER_FILE_NAME, add_registered_model_dir, managed_model_dir, write_model_metadata,
        },
        paths::{AppHome, CacheHome},
    };

    const BPE_WITH_BOS_JSON: &str = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}}
            ],
            "pair": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}}
            ],
            "special_tokens": {
                "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]}
            }
        },
        "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": "<unk>",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": {
                "<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3,
                "▁": 4, "a": 5, "b": 6, "ab": 7, "▁ab": 8, "ba": 9, "▁ba": 10
            },
            "merges": [["a", "b"], ["▁", "ab"], ["b", "a"], ["▁", "ba"]]
        }
    }"#;

    fn parse_tokens(arguments: &[&str]) -> TokensCli {
        match crate::cli::parse(arguments.iter().copied())
            .into_result()
            .unwrap()
            .value
            .command
        {
            crate::cli::Command::Tokens(options) => options,
            _ => panic!("expected tokens command"),
        }
    }

    fn synthetic_service(root: &std::path::Path) -> (TeamyLlmService, PathBuf) {
        let app = AppHome(root.join("app"));
        let cache = CacheHome(root.join("cache"));
        let known = &KNOWN_LLM_MODELS[0];
        let model_dir = managed_model_dir(&cache, known.name);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join(MODEL_FILE_NAME), b"placeholder").unwrap();
        fs::write(model_dir.join(TOKENIZER_FILE_NAME), BPE_WITH_BOS_JSON).unwrap();
        fs::write(model_dir.join(TOKENIZER_CONFIG_FILE_NAME), b"{}").unwrap();
        fs::write(model_dir.join(HF_CONFIG_FILE_NAME), b"{}").unwrap();
        write_model_metadata(&model_dir, known, false).unwrap();
        add_registered_model_dir(&app, &model_dir).unwrap();
        (TeamyLlmService::new(app, cache), model_dir)
    }

    #[test]
    fn parser_accepts_flags_positional_and_literal_separator() {
        let positional = parse_tokens(&["tokens", "ab", "ba"]);
        assert!(positional.special_tokens);
        assert!(positional.file.is_none());
        assert_eq!(positional.text, ["ab", "ba"]);
        assert_eq!(
            positional.elapsed_duration_warn_threshold(),
            Some(Duration::from_secs(10))
        );

        let no_special = parse_tokens(&[
            "tokens",
            "--no-special-tokens",
            "--model",
            "qwopus-3.5-9b-coder-q4-k-m",
            "--",
            "--not-a-flag",
        ]);
        assert!(!no_special.special_tokens);
        assert_eq!(
            no_special.selection.model.as_deref(),
            Some("qwopus-3.5-9b-coder-q4-k-m")
        );
        assert_eq!(no_special.text, ["--not-a-flag"]);

        let explicit_special = parse_tokens(&["tokens", "--special-tokens", "ab"]);
        assert!(explicit_special.special_tokens);
        assert!(
            crate::cli::parse(["tokens", "--special-tokens", "--no-special-tokens", "ab"]).is_err()
        );

        let stdin_dash = parse_tokens(&["tokens", "--", "-"]);
        assert_eq!(stdin_dash.text, ["-"]);
        assert_eq!(stdin_dash.elapsed_duration_warn_threshold(), None);

        let bare_stdin_dash = parse_tokens(&["tokens", "-"]);
        assert_eq!(bare_stdin_dash.text, ["-"]);
        assert_eq!(bare_stdin_dash.elapsed_duration_warn_threshold(), None);

        let file_input = parse_tokens(&["tokens", "--file", "notes.txt"]);
        assert_eq!(file_input.file, Some(PathBuf::from("notes.txt")));
        assert!(file_input.text.is_empty());
        assert_eq!(
            file_input.elapsed_duration_warn_threshold(),
            Some(Duration::from_secs(10))
        );
    }

    #[test]
    fn help_and_short_help_cover_tokens_options() {
        for arguments in [
            vec!["tokens", "--help"],
            vec!["tokens", "-h"],
            vec!["tokens", "?"],
        ] {
            let figue::DriverError::Help {
                text, suggestion, ..
            } = crate::cli::parse(arguments).unwrap_err()
            else {
                panic!("expected help")
            };
            assert!(suggestion.is_none());
            assert!(text.contains("--file"), "{text}");
            assert!(text.contains("--[no-]special-tokens"), "{text}");
            assert!(text.contains("--model"), "{text}");
            assert!(text.contains("--model-dir"), "{text}");
            assert!(text.contains("--log-filter"), "{text}");
        }
        let figue::DriverError::Help {
            text, suggestion, ..
        } = crate::cli::parse(["tokens", "--help=short"]).unwrap_err()
        else {
            panic!("expected short help")
        };
        assert!(suggestion.is_none());
        assert!(text.contains("--[no-]special-tokens"), "{text}");
        assert!(!text.contains("Global options accepted"), "{text}");
    }

    #[test]
    fn validation_rejects_missing_and_conflicting_inputs_before_io() {
        let missing = parse_tokens(&["tokens"]);
        assert!(missing.validate().is_err());

        let both = parse_tokens(&["tokens", "--file", "notes.txt", "hello"]);
        let error = both.validate().unwrap_err();
        assert!(error.to_string().contains("--file"));

        let both_models = parse_tokens(&["tokens", "--model", "a", "--model-dir", "b", "hello"]);
        assert!(both_models.validate().is_err());
    }

    #[tokio::test]
    async fn execute_counts_positional_file_and_special_token_modes() {
        let temp = tempfile::tempdir().unwrap();
        let (service, model_dir) = synthetic_service(temp.path());
        let token = CancellationToken::new();

        let with_special = parse_tokens(&["tokens", "ab", "ba"])
            .execute(&service, &token)
            .await
            .unwrap();
        assert_eq!(with_special.version, 1);
        assert_eq!(with_special.model_id, KNOWN_LLM_MODELS[0].name);
        assert_eq!(
            PathBuf::from(&with_special.tokenizer_path),
            model_dir.join(TOKENIZER_FILE_NAME)
        );
        assert!(with_special.add_special_tokens);
        assert_eq!(with_special.token_count, 3);
        assert_eq!(with_special.char_count, 5);
        assert_eq!(with_special.byte_count, 5);
        assert_eq!(with_special.line_count, 1);
        assert!(with_special.elapsed_ms >= 0.0);

        let without_special = parse_tokens(&["tokens", "--no-special-tokens", "ab", "ba"])
            .execute(&service, &token)
            .await
            .unwrap();
        assert!(!without_special.add_special_tokens);
        assert_eq!(without_special.token_count, 2);

        let file_path = temp.path().join("sample.txt");
        fs::write(&file_path, "ab\nba\n").unwrap();
        let from_file = parse_tokens(&[
            "tokens",
            "--no-special-tokens",
            "--file",
            file_path.to_str().unwrap(),
        ])
        .execute(&service, &token)
        .await
        .unwrap();
        assert_eq!(from_file.line_count, 2);
        assert_eq!(from_file.char_count, 6);
        assert_eq!(from_file.byte_count, 6);
    }
}
