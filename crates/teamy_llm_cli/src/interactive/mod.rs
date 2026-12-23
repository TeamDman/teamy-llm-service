//! Persistent, sequential inference with a separate terminal owner.
mod conversation;
mod engine;
mod protocol;
mod repl;
mod script;
pub(crate) mod terminal_output;
mod worker;

use crate::cli::{decide::DecideCli, interactive::InteractiveCli};
use eyre::{Result, ensure};
use teamy_cancellation::CancellationToken;
use teamy_llm_core::GenerateRequest;
use teamy_llm_service::TeamyLlmService;
pub(crate) use worker::run_worker;

pub(crate) async fn run_interactive(
    mut args: InteractiveCli,
    service: TeamyLlmService,
    cancellation: CancellationToken,
) -> Result<()> {
    let daemon_address = args.execution.endpoint()?;
    args.selection.to_selector()?;
    if daemon_address.is_some() {
        ensure!(
            args.selection.model_dir.is_none(),
            "interactive --daemon accepts managed --model names, not --model-dir"
        );
    }
    ensure!(
        args.max_new_tokens != Some(0),
        "--max-new-tokens must be positive"
    );
    ensure!(args.timeout_ms != Some(0), "--timeout-ms must be positive");
    ensure!(
        args.context_tokens != Some(0),
        "--context-tokens must be positive"
    );
    if args.decision_provider.is_some()
        || args.decision_model_dir.is_some()
        || args.runtime_library.is_some()
        || args.allow_cpu_fallback
    {
        decision_config(&args)?;
    }
    // Snapshot implicit selection once. The displayed model and the requests
    // stay aligned even if another process changes the preference meanwhile;
    // repeated thinking prompts do not reparse a tokenizer for default lookup.
    let model_label = if args.selection.model.is_none() && args.selection.model_dir.is_none() {
        let selected = if let Some(address) = daemon_address.as_deref() {
            crate::cli::daemon_client::default_model_remote(address, cancellation.clone()).await?
        } else {
            service.default_model()?
        };
        if daemon_address.is_some() {
            args.selection.model = Some(selected.model_name.clone());
        } else {
            args.selection.model_dir = Some(selected.model_dir.into());
        }
        Some(format!("{} (default)", selected.model_name))
    } else {
        None
    };
    if args.script_file.is_some() {
        script::run_script(args, service, cancellation).await
    } else {
        repl::run_repl(args, service, cancellation, model_label).await
    }
}

fn prompt_request(
    args: &InteractiveCli,
    service: &TeamyLlmService,
    text: String,
) -> Result<GenerateRequest> {
    let mut request = crate::cli::prompt::generation_request(
        service,
        &args.selection,
        args.system_prompt.clone(),
        args.thinking,
        args.max_new_tokens,
        args.timeout_ms,
        text,
    )?;
    request.context_tokens = args.context_tokens;
    request.strict = args.strict;
    Ok(request)
}

fn decision_config(args: &InteractiveCli) -> Result<protocol::DecisionConfig> {
    protocol::DecisionConfig::try_from(&DecideCli::for_interactive(args)?)
}

async fn wait_cancelled(cancellation: &CancellationToken) {
    while !cancellation.is_cancelled() {
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
}
