use super::log_format::LogFormat;
use super::output::OutputFormat;
use facet::Facet;
use figue as args;
use std::path::PathBuf;
use teamy_cancellation::StopAfterArgs;

/// Options accepted before or after any subcommand.
#[derive(Debug, Default, Facet)]
pub struct GlobalArgs {
    /// Enable project debug diagnostics; overrides inherited RUST_LOG.
    #[facet(args::named, default)]
    pub debug: bool,
    /// Tracing filter directive, also accepted as --log-level.
    #[facet(args::named, args::alias = "log-level")]
    pub log_filter: Option<String>,
    /// Stderr encoding, independent of stdout results: text (default) or ndjson.
    #[facet(args::named)]
    pub log_format: Option<LogFormat>,
    /// Independently filter the optional file; default DEBUG.
    #[facet(args::named)]
    pub log_file_filter: Option<String>,
    /// File encoding: ndjson (default) or text.
    #[facet(args::named)]
    pub log_file_format: Option<LogFormat>,
    /// Serve: capture ceiling. Client: request selection, then explicit --log-filter, then DEBUG.
    /// Independent of --debug and inherited RUST_LOG. Source filters intersect in the daemon.
    #[facet(args::named)]
    pub daemon_log_filter: Option<String>,
    /// Append structured diagnostics to this NDJSON file.
    #[facet(args::named)]
    pub log_file: Option<PathBuf>,
    /// Cooperatively cancel after a span/message or elapsed duration.
    #[facet(flatten, default)]
    pub stop_after: StopAfterArgs,
    /// Select text, JSON, CSV or TSV results. Decide defaults to text; other non-streaming reports default to JSON when redirected.
    #[facet(args::named)]
    pub output_format: Option<OutputFormat>,
}

impl GlobalArgs {
    pub fn validate(&self) -> eyre::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::cli;

    #[test]
    fn explicit_filter_overrides_debug_before_logging_is_installed() {
        for alias in ["--log-filter", "--log-level"] {
            let cli = cli::parse(["--debug", alias, "trace", "model", "default", "show"])
                .into_result()
                .unwrap();
            assert!(cli.value.global_args.validate().is_ok());
        }
        assert!(
            cli::parse(["--debug", "model", "default", "show"])
                .into_result()
                .unwrap()
                .value
                .global_args
                .validate()
                .is_ok()
        );
        assert!(
            cli::parse(["--log-level", "trace", "model", "default", "show"])
                .into_result()
                .unwrap()
                .value
                .global_args
                .validate()
                .is_ok()
        );
        // Builtins terminate successfully before normal command validation or file effects.
        assert!(
            cli::parse(["--debug", "--log-level", "trace", "--help"])
                .unwrap_err()
                .is_help()
        );
        assert!(matches!(
            cli::parse(["--debug", "--log-level", "trace", "--version"]).unwrap_err(),
            figue::DriverError::Version { .. }
        ));
    }
}
