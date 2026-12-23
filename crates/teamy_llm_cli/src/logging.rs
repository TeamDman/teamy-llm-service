//! Template-derived diagnostics: stderr plus optional NDJSON, independent Tracy filtering.
use std::fs::OpenOptions;
use std::io::{self, IsTerminal};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use crate::cli::log_format::LogFormat;
#[cfg(test)]
use eyre::ensure;
use eyre::{Result, bail};
use teamy_cancellation::{CancellationToken, StopAfterArgs};

use tracing_subscriber::fmt::format::FmtSpan;
use tracing_subscriber::fmt::writer::BoxMakeWriter;
use tracing_subscriber::prelude::*;
use tracing_subscriber::{EnvFilter, Registry};

mod source_aware;
mod source_sink_filter;
use source_sink_filter::SourceSinkFilter;

/// Reserved for records already admitted by the owned child's tracing filter.
pub(crate) const SOURCE_FILTERED_WORKER_TARGET: &str = "teamy_llm::worker::filtered";
/// Private stderr transport marker, removed before a worker record is replayed.
pub(crate) const WORKER_SPAN_CLOSE_PREFIX: &str = "TEAMY_LLM_WORKER_SPAN_CLOSE ";
/// Source identity precedes formatted span context on the private worker stream.
pub(crate) const WORKER_TARGET_PREFIX: &str = "TEAMY_LLM_WORKER_TARGET ";

pub(crate) fn source_authorized_replay(meta: &tracing::Metadata<'_>) -> bool {
    meta.target() == crate::remote_logging::REMOTE_LOG_TARGET
        || meta.target() == SOURCE_FILTERED_WORKER_TARGET
}

#[derive(Debug, Default)]
pub struct LoggingOptions {
    pub debug: bool,
    pub filter: Option<String>,
    pub file: Option<PathBuf>,
    pub format: Option<LogFormat>,
    pub file_filter: Option<String>,
    pub file_format: Option<LogFormat>,
    pub daemon_filter: Option<String>,
    /// A real TUI converts formatter SGR into Ratatui styles; scripts stay plain.
    pub ansi: Option<bool>,
    /// The owned relay uses single-line records consumed by its parent's parser.
    pub compact_worker: bool,
    /// Identify ordinary logs emitted by the independently started server.
    pub local_daemon: bool,
}

impl LoggingOptions {
    #[cfg(test)]
    pub fn extract(args: &mut Vec<String>) -> Result<Self> {
        let mut result = Self::default();
        let mut cursor = 0;
        while cursor < args.len() {
            if args[cursor] == "--" {
                break;
            }
            match args[cursor].as_str() {
                "--debug" => {
                    ensure!(!result.debug, "--debug was specified more than once");
                    result.debug = true;
                    args.remove(cursor);
                }
                "--log-filter" | "--log-level" | "--log-file" => {
                    let flag = args.remove(cursor);
                    let value = args
                        .get(cursor)
                        .filter(|v| !v.starts_with("--"))
                        .ok_or_else(|| eyre::eyre!("{flag} requires a value"))?
                        .clone();
                    args.remove(cursor);
                    if flag == "--log-file" {
                        ensure!(
                            result.file.is_none(),
                            "--log-file was specified more than once"
                        );
                        result.file = Some(PathBuf::from(value));
                    } else {
                        ensure!(
                            result.filter.is_none(),
                            "only one log filter may be specified"
                        );
                        result.filter = Some(value);
                    }
                }
                _ => cursor += 1,
            }
        }

        Ok(result)
    }

    fn daemon_request_directive(&self) -> &str {
        self.daemon_filter
            .as_deref()
            .or(self.filter.as_deref())
            .unwrap_or("debug")
    }

    fn filter(&self) -> Result<EnvFilter> {
        let inherited = std::env::var("RUST_LOG").ok();
        let value = self.filter_directive(inherited.as_deref());
        Ok(EnvFilter::builder().with_regex(false).parse(value)?)
    }

    pub(crate) fn filter_directive(&self, inherited: Option<&str>) -> String {
        if let Some(explicit) = &self.filter {
            explicit.clone()
        } else if self.debug {
            "debug".into()
        } else {
            inherited.unwrap_or("info").into()
        }
    }
}

pub fn install(
    options: &LoggingOptions,
    stop_after: &StopAfterArgs,
    cancellation: CancellationToken,
) -> Result<()> {
    let stderr_filter = options.filter()?;
    let file_filter = EnvFilter::builder()
        .with_regex(false)
        .parse(options.file_filter.as_deref().unwrap_or("debug"))?;
    let daemon_filter = options.daemon_filter.as_deref().unwrap_or("debug");
    let _validated_daemon_filter = EnvFilter::builder()
        .with_regex(false)
        .parse(daemon_filter)?;
    let request_filter = options.daemon_request_directive();
    eyre::ensure!(
        daemon_filter.len() <= 4096 && request_filter.len() <= 4096,
        "daemon diagnostic filter exceeds 4 KiB"
    );
    let _validated_request_filter = EnvFilter::builder()
        .with_regex(false)
        .parse(request_filter)?;
    let worker_max = if options.file.is_some() {
        stderr_filter
            .max_level_hint()
            .unwrap_or(tracing::level_filters::LevelFilter::TRACE)
            .max(
                file_filter
                    .max_level_hint()
                    .unwrap_or(tracing::level_filters::LevelFilter::TRACE),
            )
    } else {
        stderr_filter
            .max_level_hint()
            .unwrap_or(tracing::level_filters::LevelFilter::TRACE)
    };
    let stderr_writer = crate::interactive::terminal_output::human_writer();
    let stderr = match options.format.unwrap_or_default() {
        LogFormat::Text => tracing_subscriber::fmt::layer()
            .pretty()
            // An owned child's stderr is a telemetry transport. Its explicitly
            // marked timing records reach the parent's file, not its terminal.
            .with_span_events(if options.compact_worker {
                FmtSpan::CLOSE
            } else {
                FmtSpan::NONE
            })
            .event_format(source_aware::HumanEventFormat {
                compact_worker: options.compact_worker,
                local_daemon: options.local_daemon,
            })
            .with_writer(stderr_writer)
            .log_internal_errors(false)
            .with_ansi(options.ansi.unwrap_or_else(|| io::stderr().is_terminal()))
            .with_filter(SourceSinkFilter::new(stderr_filter, true))
            .boxed(),
        LogFormat::Ndjson => tracing_subscriber::fmt::layer()
            .json()
            .with_ansi(false)
            .log_internal_errors(false)
            .with_writer(stderr_writer)
            .with_filter(SourceSinkFilter::new(stderr_filter, true))
            .boxed(),
    };
    let file_layer = if let Some(path) = &options.file {
        if path.is_dir() {
            bail!("--log-file requires an explicit file path in this CLI");
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let file = Mutex::new(OpenOptions::new().create(true).append(true).open(path)?);
        let writer = BoxMakeWriter::new(file);
        Some(match options.file_format.unwrap_or(LogFormat::Ndjson) {
            LogFormat::Ndjson => tracing_subscriber::fmt::layer()
                .json()
                .with_ansi(false)
                .log_internal_errors(false)
                .with_span_events(FmtSpan::CLOSE)
                .with_writer(writer)
                .with_filter(SourceSinkFilter::new(file_filter, false))
                .boxed(),
            LogFormat::Text => tracing_subscriber::fmt::layer()
                .with_ansi(false)
                .log_internal_errors(false)
                .with_span_events(FmtSpan::CLOSE)
                .with_writer(writer)
                .with_filter(SourceSinkFilter::new(file_filter, false))
                .boxed(),
        })
    } else {
        None
    };
    let subscriber = Registry::default()
        .with(tracing_error::ErrorLayer::default())
        .with(stderr)
        .with(file_layer)
        .with(teamy_llm_service::request_logs::RequestTraceLayer)
        .with(stop_after.stop_after_span_layer(cancellation));
    #[cfg(feature = "tracy")]
    let subscriber = subscriber.with(tracing_tracy::TracyLayer::default().with_filter(
        EnvFilter::try_new("trace,cranelift_codegen=warn,cubecl=info")?,
    ));
    tracing::subscriber::set_global_default(subscriber)?;
    if options.local_daemon {
        teamy_llm_service::request_logs::configure_daemon_filter(daemon_filter)?;
    }
    let _ = DAEMON_REQUEST_FILTER.set(request_filter.to_owned());
    // The child captures native stderr as well as tracing. Only the parent
    // opens an optional NDJSON destination; no environment mutation is needed.
    let _ = WORKER_FILTER.set(worker_max.to_string().to_ascii_lowercase());
    let _ = WORKER_STOP_AFTER.set(stop_after.stop_after_span.clone());
    tracing::debug!(debug = options.debug, "diagnostic logging initialized");
    Ok(())
}

static WORKER_FILTER: OnceLock<String> = OnceLock::new();
pub(crate) fn worker_filter() -> Option<&'static str> {
    WORKER_FILTER.get().map(String::as_str)
}
/// Client request selection is independent of inherited RUST_LOG and --debug.
static DAEMON_REQUEST_FILTER: OnceLock<String> = OnceLock::new();
pub(crate) fn effective_filter() -> String {
    DAEMON_REQUEST_FILTER
        .get()
        .cloned()
        .unwrap_or_else(|| "debug".into())
}
static WORKER_STOP_AFTER: OnceLock<Option<String>> = OnceLock::new();
pub(crate) fn worker_stop_after() -> Option<&'static str> {
    WORKER_STOP_AFTER.get().and_then(Option::as_deref)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_cli_filters_override_inherited_rust_log() {
        let debug = LoggingOptions {
            debug: true,
            ..LoggingOptions::default()
        };
        assert_eq!(debug.filter_directive(Some("warn")), "debug");
        let explicit = LoggingOptions {
            filter: Some("trace".into()),
            ..LoggingOptions::default()
        };
        assert_eq!(explicit.filter_directive(Some("off")), "trace");
        assert_eq!(
            LoggingOptions::default().filter_directive(Some("warn")),
            "warn"
        );
    }
    #[test]
    fn aliases_are_explicit_and_do_not_consume_literal_prompt_arguments() {
        let mut args = vec!["prompt", "--log-level", "trace", "--", "--debug"]
            .into_iter()
            .map(String::from)
            .collect();
        let parsed = LoggingOptions::extract(&mut args).unwrap();
        assert_eq!(parsed.filter.as_deref(), Some("trace"));
        assert_eq!(args, ["prompt", "--", "--debug"]);
    }
    #[test]
    fn malformed_or_conflicting_filters_fail() {
        for case in [
            vec!["--log-filter"],
            vec!["--log-level", "info", "--log-filter", "debug"],
        ] {
            let mut args = case.into_iter().map(String::from).collect();
            assert!(LoggingOptions::extract(&mut args).is_err());
        }
    }
}

#[cfg(test)]
mod routing_tests;
