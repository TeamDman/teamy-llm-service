use std::path::PathBuf;
use std::time::Instant;

use crate::cli::tokens::TokenCountReport;
use eyre::{Result, WrapErr, ensure};
use facet::Facet;
use teamy_cancellation::CancellationToken;
use teamy_llm_core::ModelSelector;
use teamy_llm_service::TeamyLlmService;

/// Count tokens for text or a UTF-8 file without loading model weights.
#[derive(Debug, Default, Clone, PartialEq, Eq, Facet)]
pub struct CtmpTokensArgs {
    /// Managed model name. Cannot be combined with --model-dir.
    #[facet(figue::named, default)]
    pub model: Option<String>,
    /// Existing model artifact directory. Cannot be combined with --model.
    #[facet(figue::named, default)]
    pub model_dir: Option<PathBuf>,
    /// UTF-8 text file to tokenize. Cannot be combined with positional text.
    #[facet(figue::named, default)]
    pub file: Option<PathBuf>,
    /// Exclude tokenizer special tokens (such as BOS/EOS) from the count.
    #[facet(figue::named, default)]
    pub no_special_tokens: bool,
    /// Text to tokenize.
    #[facet(figue::positional, default)]
    pub text: Vec<String>,
}

impl CtmpTokensArgs {
    /// Validate arguments before reading any files or loading tokenizers.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.model.is_none() || self.model_dir.is_none(),
            "--model and --model-dir cannot be combined"
        );
        ensure!(
            self.file.is_none() || self.text.is_empty(),
            "--file cannot be combined with positional text"
        );
        ensure!(
            self.file.is_some() || !self.text.is_empty(),
            "tokens command requires positional text or --file <path>"
        );
        ensure!(
            !self
                .file
                .as_deref()
                .is_some_and(|path| path.as_os_str().is_empty()),
            "--file path must not be empty"
        );
        ensure!(
            !(self.file.is_none() && self.text.len() == 1 && self.text[0] == "-"),
            "stdin ('-') is not available over CTMP; pass text arguments or --file <path>"
        );
        Ok(())
    }

    /// Count tokens offline via the shared [`TeamyLlmService`] tokenizer cache
    /// without acquiring the GPU lock.
    pub async fn execute(
        self,
        service: &TeamyLlmService,
        cancellation: &CancellationToken,
    ) -> Result<TokenCountReport> {
        self.validate()?;
        crate::bail_if_cancelled(cancellation)?;
        let selector = ModelSelector {
            model: self.model,
            model_dir: self.model_dir.map(|path| path.display().to_string()),
        };
        let text = if let Some(path) = self.file {
            let bytes = tokio::select! {
                biased;
                () = cancellation.cancelled() => {
                    crate::bail_if_cancelled(cancellation)?;
                    unreachable!("cancellation wait only resolves after cancellation")
                }
                result = tokio::fs::read(&path) => result
                    .wrap_err_with(|| format!("cannot read input file {}", path.display()))?,
            };
            String::from_utf8(bytes)
                .wrap_err_with(|| format!("input file {} must be valid UTF-8", path.display()))?
        } else {
            self.text.join(" ")
        };
        crate::bail_if_cancelled(cancellation)?;
        let add_special_tokens = !self.no_special_tokens;
        let service = service.clone();
        let started = Instant::now();
        let result = tokio::task::spawn_blocking(move || {
            service.count_tokens(&selector, &text, add_special_tokens)
        })
        .await
        .wrap_err("token count worker failed")??;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        crate::bail_if_cancelled(cancellation)?;
        Ok(TokenCountReport::from_service_result(result, elapsed_ms))
    }
}
