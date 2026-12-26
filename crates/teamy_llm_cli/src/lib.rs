//! Opinionated Teamy CLI startup with typed Figue commands and resident inference.
mod elapsed_duration;
mod entrypoint;
mod failure_record;
mod runner_lock;
mod safe_failure;
mod service_failure;
pub use entrypoint::{entrypoint, entrypoint_with_failure_message};
pub mod cli;
pub mod ctmp;
mod interactive;
mod logging;
pub(crate) mod remote_logging;

use cli::{Cli, Command};
use eyre::{Result, WrapErr, eyre};
use std::{env, io::IsTerminal};
use teamy_cancellation::CtrlCHandler;
use teamy_llm_service::TeamyLlmService;

/// Resolve cuBLAS in execution owners only, before entering the GPU provider.
/// The DLL name comes from the same toolkit as the linked import library.
pub(crate) fn resolve_cublas() -> Result<()> {
    #[cfg(delay_cublas)]
    {
        unsafe extern "C" {
            fn teamy_resolve_cublas(name: *const std::ffi::c_char) -> i32;
        }
        const DLL: &str = env!("TEAMY_CUBLAS_DLL");
        let name = concat!(env!("TEAMY_CUBLAS_DLL"), "\0");
        // SAFETY: the linked helper reads a static NUL-terminated import
        // name, retains no pointer and translates loader failures to HRESULT.
        let status = unsafe { teamy_resolve_cublas(name.as_ptr().cast()) };
        if status < 0 {
            let error = if (status >> 16) & 0x1fff == 7 {
                std::io::Error::from_raw_os_error(status & 0xffff)
            } else {
                std::io::Error::other(format!("HRESULT 0x{status:08X}"))
            };
            tracing::error!(
                dll = DLL,
                hresult = %format_args!("0x{status:08X}"),
                %error,
                "Cannot load cuBLAS"
            );
            return Err(error).wrap_err(crate::safe_failure::SafeFailure::CudaImports);
        }
    }
    Ok(())
}

pub(crate) fn bail_if_cancelled(
    token: &teamy_cancellation::CancellationToken,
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

pub(crate) fn version() -> String {
    format!(
        "{} (repo {}, branch {}, rev {}, worktree {}, built unix {})",
        env!("CARGO_PKG_VERSION"),
        env!("CARGO_PKG_REPOSITORY"),
        option_env!("GIT_BRANCH").unwrap_or("unknown"),
        option_env!("GIT_REVISION").unwrap_or("unknown"),
        option_env!("GIT_WORKTREE_STATUS").unwrap_or("unknown"),
        option_env!("BUILD_TIMESTAMP_UNIX").unwrap_or("unknown")
    )
}

/// Process entrypoint. Help and version use Figue's success exit before runtime setup.
pub fn main() -> Result<()> {
    #[cfg(windows)]
    if env::var_os("CUBLAS_WORKSPACE_CONFIG").is_none() {
        // SAFETY: Windows environment mutation is thread-safe and precedes our workers.
        unsafe { env::set_var("CUBLAS_WORKSPACE_CONFIG", ":4096:8") };
    }
    // Binary boundary owns safe failure and panic presentation; library callers own their hooks.
    let arguments = env::args_os()
        .skip(1)
        .map(|argument| {
            argument
                .into_string()
                .map_err(|_| eyre!("command-line arguments must be valid UTF-8"))
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(flag) = ctmp::invocation_flag(&arguments) {
        return ctmp::run(flag);
    }
    // Figue d0 has no hidden-command attribute. Only this exact private bootstrap
    // vector enters the worker; every other invocation is checked by the typed CLI.
    if is_worker_invocation(&arguments) {
        let cancellation = CtrlCHandler::default().install()?;
        let options = logging::LoggingOptions {
            ansi: Some(false),
            compact_worker: true,
            daemon_filter: env::var("TEAMY_LLM_WORKER_DAEMON_LOG_FILTER").ok(),
            ..Default::default()
        };
        // The parent forwards only its resolved span/message selector. Elapsed
        // duration stays parent-owned so it includes terminal and worker startup.
        let worker_stop_after = teamy_cancellation::StopAfterArgs {
            stop_after_span: env::var("TEAMY_LLM_WORKER_STOP_AFTER").ok(),
            ..Default::default()
        };
        logging::install(&options, &worker_stop_after, cancellation.clone())?;
        let service = TeamyLlmService::from_default_dirs()
            .wrap_err(crate::safe_failure::SafeFailure::Configuration)?;
        runtime()?.block_on(interactive::run_worker(service, cancellation))?;
        interactive::terminal_output::check_human_output()?;
        return Ok(());
    }
    let cli: Cli = entrypoint::finish_parse(cli::parse(arguments))?;
    cli.global_args
        .validate()
        .wrap_err(crate::safe_failure::SafeFailure::InvalidInput)?;
    let cancellation = CtrlCHandler::default().install()?;
    let _stop_after_duration_thread = cli
        .global_args
        .stop_after
        .start_stop_after_duration_thread(cancellation.clone())?;
    let logging_options = logging::LoggingOptions {
        debug: cli.global_args.debug,
        filter: cli.global_args.log_filter.clone(),
        file: cli.global_args.log_file.clone(),
        format: cli.global_args.log_format,
        file_filter: cli.global_args.log_file_filter.clone(),
        file_format: cli.global_args.log_file_format,
        daemon_filter: cli.global_args.daemon_log_filter.clone(),
        ansi: human_ansi_override(&cli.command, std::io::stderr().is_terminal()),
        compact_worker: false,
        local_daemon: matches!(&cli.command, Command::Serve(_)),
    };
    logging::install(
        &logging_options,
        &cli.global_args.stop_after,
        cancellation.clone(),
    )?;
    // Acquire before service construction, runtime setup, stdin, or backend loads.
    let _runner = if runner_lock::command_owns_execution(&cli.command)? {
        Some(runner_lock::RunnerLock::acquire()?)
    } else {
        None
    };
    if let Some(guard) = _runner {
        // Local decisions select their provider from the validated request.
        // Registry operations and Julia CPU decisions do not need cuBLAS.
        if !matches!(
            cli.command,
            Command::Decide(_) | Command::Model(_) | Command::Video(_)
        ) {
            resolve_cublas()?;
        }
        guard.retain_until_process_exit();
    }
    let operation = match &cli.command {
        Command::Status(_) => "status",
        Command::Stop(_) => "stop",
        Command::Doctor(_) => "doctor",
        Command::Serve(_) => "serve",
        Command::Model(_) => "model",
        Command::Prompt(_) => "prompt",
        Command::Interactive(_) => "interactive",
        Command::Decide(_) => "decide",
        Command::Tokens(_) => "tokens",
        Command::Video(_) => "video",
    };
    tracing::debug!(command = operation, "Dispatching command");
    let started = std::time::Instant::now();
    let command_cancellation = cancellation.clone();
    let result = (|| -> Result<crate::cli::cli_output::CliOutput> {
        let _span = tracing::info_span!("command", command = operation).entered();
        let requested_output = cli.global_args.output_format;
        // Finite-choice evaluation and its bounded stdin reader are synchronous.
        // Avoid starting and joining a Tokio worker pool for this single request.
        if let Command::Decide(args) = cli.command {
            let output = cli::decide::run(args, requested_output, cancellation.clone())?;
            crate::bail_if_cancelled(&cancellation)?;
            interactive::terminal_output::check_human_output()?;
            return Ok(output);
        }
        runtime()?.block_on(async move {
            crate::bail_if_cancelled(&cancellation)?;
            let command = match cli.command {
                Command::Status(args) => return args.invoke(requested_output).await,
                Command::Stop(args) => return args.invoke(requested_output).await,
                command => command,
            };
            let service = TeamyLlmService::from_default_dirs()
                .wrap_err(crate::safe_failure::SafeFailure::Configuration)?;
            let output = match command {
                Command::Status(_) | Command::Stop(_) => {
                    unreachable!("runtime control was dispatched before local service creation")
                }
                Command::Doctor(args) => {
                    args.invoke(&service, requested_output, cancellation.clone())?
                }
                Command::Serve(args) => args.invoke(service, cancellation.clone()).await?,
                Command::Model(args) => args.invoke(&service, requested_output).await?,
                Command::Prompt(args) => {
                    args.invoke(&service, requested_output, cancellation.clone())
                        .await?
                }
                Command::Interactive(args) => {
                    interactive::run_interactive(args, service, cancellation.clone()).await?;
                    // Interactive screens and script-driven resident sessions are open-ended.
                    crate::cli::cli_output::CliOutput::none(None)
                }
                Command::Decide(_) => {
                    unreachable!("decide was dispatched before service construction")
                }
                Command::Video(args) => {
                    args.invoke(service, requested_output, cancellation.clone())
                        .await?
                }
                Command::Tokens(args) => {
                    args.invoke(&service, requested_output, cancellation.clone())
                        .await?
                }
            };
            crate::bail_if_cancelled(&cancellation)?;
            interactive::terminal_output::check_human_output()?;
            Ok(output)
        })
    })();
    if let Ok(output) = &result {
        elapsed_duration::warn_if_exceeded(
            operation,
            started.elapsed(),
            output.elapsed_duration_warn_threshold,
        );
    }
    tracing::debug!(
        command = operation,
        success = result.is_ok(),
        cancelled = command_cancellation.is_cancelled(),
        elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
        "Command finished"
    );
    result.map(|_| ())
}

fn human_ansi_override(command: &Command, stderr_terminal: bool) -> Option<bool> {
    match command {
        Command::Interactive(options) => Some(options.script_file.is_none() && stderr_terminal),
        _ => None,
    }
}
fn runtime() -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .wrap_err(crate::safe_failure::SafeFailure::Runtime)
}
fn is_worker_invocation(arguments: &[String]) -> bool {
    arguments == ["--internal-interactive-worker"]
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn private_worker_route_requires_the_exact_argument_vector() {
        assert!(is_worker_invocation(&[
            "--internal-interactive-worker".into()
        ]));
        assert!(!is_worker_invocation(&[
            "--internal-interactive-worker".into(),
            "extra".into()
        ]));
        assert!(cli::parse(["--internal-interactive-worker", "extra"]).is_err());
        assert!(cli::parse(["prompt", "--", "--internal-interactive-worker"]).is_ok());
    }

    #[test]
    fn ctmp_bootstrap_requires_exact_standalone_flag_vector() {
        assert_eq!(
            ctmp::invocation_flag(&["--ctmp-export".into()]),
            Some("--ctmp-export")
        );
        assert_eq!(
            ctmp::invocation_flag(&["--ctmp-serve".into()]),
            Some("--ctmp-serve")
        );
        assert_eq!(
            ctmp::invocation_flag(&["--ctmp-export".into(), "extra".into()]),
            None
        );
        assert!(cli::parse(["--ctmp-export", "extra"]).is_err());
        assert!(cli::parse(["prompt", "--", "--ctmp-export"]).is_ok());
    }

    #[test]
    fn only_a_real_interactive_screen_forces_styled_human_logs() {
        let tui = cli::parse(["interactive"]).into_result().unwrap().value;
        let script = cli::parse(["interactive", "--script", "./session.json"])
            .into_result()
            .unwrap()
            .value;
        let memory = cli::parse(["status"]).into_result().unwrap().value;
        assert_eq!(human_ansi_override(&tui.command, true), Some(true));
        assert_eq!(human_ansi_override(&tui.command, false), Some(false));
        assert_eq!(human_ansi_override(&script.command, true), Some(false));
        assert_eq!(human_ansi_override(&script.command, false), Some(false));
        assert_eq!(human_ansi_override(&memory.command, true), None);
        assert_eq!(human_ansi_override(&memory.command, false), None);
    }
}
