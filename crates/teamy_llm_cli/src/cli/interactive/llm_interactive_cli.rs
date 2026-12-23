use crate::cli::decide::{DecisionDevice, DecisionProvider};
use crate::cli::model_selection::ModelSelectionArgs;
use facet::Facet;
use figue as args;
use std::path::PathBuf;

/// Prompt and make finite choices repeatedly with resident local models.
///
/// The >>> line prompt preserves terminal scrollback and completed chat turns.
/// /clear resets history; Ctrl+C cancels work or exits when idle.
/// The line prompt requires a terminal. --script uses the same engine for a repeatable
/// non-terminal session. Qwen decisions share generation weights through --daemon.
#[derive(Debug, Facet)]
pub struct InteractiveCli {
    #[facet(flatten, default)]
    pub execution: crate::cli::daemon_args::DaemonArgs,
    #[facet(flatten, default)]
    pub selection: ModelSelectionArgs,
    /// Optional text-generation system prompt.
    #[facet(args::named)]
    pub system_prompt: Option<String>,
    /// Enable visible reasoning; --no-thinking selects direct generation.
    #[facet(args::named, default)]
    pub thinking: bool,
    /// Positive generation limit. Omit to continue until EOS or the conversation budget.
    #[facet(args::named)]
    pub max_new_tokens: Option<usize>,
    /// Generation timeout excluding queue/model loading; must be positive.
    #[facet(args::named)]
    pub timeout_ms: Option<u64>,
    /// Hard conversation input plus output budget (default 8192); overflow requires /clear.
    #[facet(args::named)]
    pub context_tokens: Option<u32>,
    /// Reject budgets that exceed model or available memory capacity instead of warning.
    #[facet(args::named, default)]
    pub strict: bool,
    /// Explicit finite-choice backend: native, onnx or qwen.
    #[facet(args::named)]
    pub decision_provider: Option<DecisionProvider>,
    /// Existing Julia finite-choice model artifacts.
    #[facet(args::named)]
    pub decision_model_dir: Option<PathBuf>,
    /// Required ONNX runtime library for an ONNX decision provider.
    #[facet(args::named)]
    pub runtime_library: Option<PathBuf>,
    /// Requested finite-choice device; CUDA never silently falls back.
    #[facet(args::named, default = DecisionDevice::Cuda)]
    pub device: DecisionDevice,
    /// Explicitly permit mixed CPU/CUDA ONNX graph placement.
    #[facet(args::named, default)]
    pub allow_cpu_fallback: bool,
    /// Julia encoding limit, including options and question.
    #[facet(args::named, default = 1024)]
    pub max_tokens: usize,
    /// Julia input head-token budget.
    #[facet(args::named, default = 256)]
    pub head_tokens: usize,
    /// Run a repeatable session script through the interactive engine.
    #[facet(args::named, rename = "script")]
    pub script_file: Option<PathBuf>,
}

#[cfg(test)]
mod tests {
    #[test]
    fn interactive_generation_defaults_are_unlimited_and_strict_is_explicit() {
        for (arguments, expected, strict) in [
            (vec!["interactive", "--thinking"], None, false),
            (
                vec!["interactive", "--max-new-tokens", "300000", "--strict"],
                Some(300000),
                true,
            ),
        ] {
            let cli = crate::cli::parse(arguments).into_result().unwrap().value;
            let crate::cli::Command::Interactive(options) = cli.command else {
                panic!("interactive");
            };
            assert_eq!(options.max_new_tokens, expected);
            assert_eq!(options.strict, strict);
        }
    }
}
