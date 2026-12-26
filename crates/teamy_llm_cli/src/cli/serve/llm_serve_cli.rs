use std::time::Instant;

use crate::cli::{model_selection::ModelSelectionArgs, prompt::generation_request};
use eyre::{Result, WrapErr, ensure};
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationToken;
use teamy_llm_service::TeamyLlmService;
/// Serve resident local models over Vox IPC.
#[derive(Debug, Facet)]
pub struct ServeCli {
    /// Local service address. This command keeps model runtimes resident.
    #[facet(args::named, default = default_local_address())]
    pub address: String,
    /// Enable OneVision sessions with this pinned cache. Requires an idle runner without prewarming.
    #[facet(args::named)]
    pub onevision_cache: Option<std::path::PathBuf>,
    /// Explicit model to prewarm before accepting requests. Omit for lazy loading.
    #[facet(flatten, default)]
    pub selection: ModelSelectionArgs,
    /// Positive total input and output capacity for the prewarmed model session.
    /// Requires --model or --model-dir; memory admission may grow request capacity.
    #[facet(args::named)]
    pub context_tokens: Option<u32>,
    /// Maximum simultaneously active Qwen requests; excess requests wait for a slot.
    #[facet(args::named, default = 2)]
    pub max_concurrent: usize,
    /// Accumulate new requests for this many milliseconds before an idle scheduling pass.
    #[facet(args::named, default = 0)]
    pub batch_wait_ms: u64,
    // Pinned Figue renders only the first doc line for an option.
    /// Prefill tokens per GPU step (1–256; default 64): larger chunks favor throughput but can use more activation/workspace memory and delay other work/cancellation. Chunk size changes floating-point scores and can change selections; configurations are not numerically identical. Use 16 for the previous qualified scoring configuration; restart the daemon to apply.
    #[facet(args::named, default = teamy_llm_service::DEFAULT_PREFILL_TOKENS)]
    pub prefill_tokens: usize,
    /// GPU headroom in MiB reserved for other applications and allocator uncertainty.
    #[facet(args::named, default = 1024)]
    pub vram_reserve_mib: u64,
    /// Reject a prewarm capacity beyond model or available memory capacity instead of warning.
    #[facet(args::named, default)]
    pub strict: bool,
}

pub fn default_local_address() -> String {
    #[cfg(windows)]
    {
        r"local://\\.\pipe\teamy-llm-service".into()
    }
    #[cfg(not(windows))]
    {
        "local://teamy-llm-service".into()
    }
}

/// This CLI deliberately exposes local IPC only, even though Vox supports TCP.
/// On Windows, remote UNC pipe servers and the invalid short pipe name are rejected.
pub(crate) fn validate_local_address(address: &str) -> Result<()> {
    let endpoint = address.strip_prefix("local://");
    ensure!(endpoint.is_some(), "service address must use local:// IPC");
    let endpoint = endpoint.expect("scheme checked above");
    ensure!(
        !endpoint.is_empty(),
        "local service address requires an endpoint"
    );
    ensure!(
        !endpoint.chars().any(char::is_control),
        "local service address contains a control character"
    );
    #[cfg(windows)]
    {
        let name = endpoint.strip_prefix(r"\\.\pipe\");
        ensure!(
            name.is_some(),
            "Windows local IPC requires local://\\\\.\\pipe\\<name>"
        );
        let name = name.expect("local named-pipe prefix checked above");
        ensure!(
            !name.is_empty(),
            "Windows local IPC requires a nonempty pipe name"
        );
        ensure!(
            !name.contains(['\\', '/']),
            "Windows pipe name must not contain path separators"
        );
    }
    Ok(())
}

impl ServeCli {
    #[tracing::instrument(name = "llm_serve", skip_all)]
    pub async fn invoke(
        self,
        service: TeamyLlmService,
        cancellation: CancellationToken,
    ) -> Result<crate::cli::cli_output::CliOutput> {
        let elapsed_duration_warn_threshold = None /* Resident daemon runs until explicitly stopped. */;
        self.run(service, cancellation).await?;
        Ok(crate::cli::cli_output::CliOutput::none(
            elapsed_duration_warn_threshold,
        ))
    }

    async fn run(self, service: TeamyLlmService, cancellation: CancellationToken) -> Result<()> {
        validate_local_address(&self.address)?;
        let prewarm = self.selection.model.is_some() || self.selection.model_dir.is_some();
        ensure!(
            !prewarm || self.onevision_cache.is_none(),
            crate::safe_failure::SafeFailure::Video(
                "[video-resident] serve --onevision-cache requires an idle runner. Omit --model and --model-dir"
            )
        );
        let service = match self.onevision_cache {
            Some(cache) => service.with_onevision(cache).wrap_err(crate::safe_failure::SafeFailure::Video(
                "[video-cache] check --onevision-cache and verify pinned assets with scripts/onevision-assets.py verify --cache PATH",
            ))?,
            None => service,
        };
        self.selection.to_selector()?;
        ensure!(
            self.context_tokens != Some(0),
            "--context-tokens must be at least 1"
        );
        ensure!(
            self.context_tokens.is_none() || prewarm,
            "serve --context-tokens requires an explicit --model or --model-dir to prewarm"
        );
        service.configure_scheduling(self.max_concurrent, self.batch_wait_ms)?;
        service.configure_prefill(self.prefill_tokens)?;
        service.configure_vram_reserve(
            self.vram_reserve_mib
                .checked_mul(1 << 20)
                .ok_or_else(|| eyre::eyre!("--vram-reserve-mib overflows byte accounting"))?,
        )?;
        crate::bail_if_cancelled(&cancellation)?;
        if prewarm {
            let mut request = generation_request(
                &service,
                &self.selection,
                None,
                false,
                Some(1),
                None,
                "Warmup.".into(),
            )?;
            request.context_tokens = self.context_tokens;
            request.strict = self.strict;
            let started = Instant::now();
            let warm_service = service.clone();
            let warm_cancellation = cancellation.clone();
            let span = tracing::info_span!(
                "llm_resident_prewarm", model = self.selection.model.as_deref().unwrap_or("explicit-directory"),
                context_tokens = ?self.context_tokens,
            );
            tokio::task::spawn_blocking(move || {
                span.in_scope(|| {
                    warm_service.generate_with_cancellation(
                        request,
                        Some(warm_cancellation),
                        &mut |_| Ok(()),
                    )
                })
            })
            .await
            .wrap_err("resident prewarm worker failed")??;
            crate::bail_if_cancelled(&cancellation)?;
            tracing::info!(
                model = self.selection.model.as_deref().unwrap_or("explicit-directory"),
                context_tokens = ?self.context_tokens,
                warmup_ms = started.elapsed().as_secs_f64() * 1000.0,
                "resident model ready; starting local IPC listener"
            );
        } else {
            tracing::info!("starting local IPC listener; models will load lazily on first request");
        }
        tracing::info!(address = %self.address, max_concurrent = self.max_concurrent, batch_wait_ms = self.batch_wait_ms, "serving Teamy LLM over Vox local IPC");
        // The service helper cancels and drains active native jobs as well as
        // stopping the listener; dropping only Vox's listener leaves its
        // spawned connection handlers alive during runtime shutdown.
        teamy_llm_service::vox_api::serve_local_with_identity(
            &self.address,
            service,
            cancellation.clone(),
            teamy_llm_service::runtime_status::ServerIdentity {
                pid: std::process::id(),
                build: crate::version(),
                endpoint: self.address.clone(),
            },
        )
        .await
        .wrap_err("local inference server stopped")?;
        if cancellation.is_cancelled() {
            tracing::info!("local inference server stopped after draining active work");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_endpoint_is_local_and_valid_for_this_platform() {
        assert!(validate_local_address(&default_local_address()).is_ok());
        #[cfg(windows)]
        assert_eq!(
            default_local_address(),
            r"local://\\.\pipe\teamy-llm-service"
        );
    }

    #[test]
    fn scheduler_flags_have_parallel_defaults_and_allow_explicit_accumulation() {
        for (arguments, max_concurrent, batch_wait_ms) in [
            (vec!["serve"], 2, 0),
            (
                vec!["serve", "--max-concurrent", "4", "--batch-wait-ms", "250"],
                4,
                250,
            ),
        ] {
            let cli = crate::cli::parse(arguments).into_result().unwrap().value;
            let crate::cli::Command::Serve(options) = cli.command else {
                panic!("serve");
            };
            assert_eq!(options.max_concurrent, max_concurrent);
            assert_eq!(options.batch_wait_ms, batch_wait_ms);
            assert_eq!(
                options.prefill_tokens,
                teamy_llm_service::DEFAULT_PREFILL_TOKENS
            );
        }
    }

    #[test]
    fn nonlocal_and_control_character_endpoints_are_rejected() {
        for address in [
            "tcp://127.0.0.1:1234",
            "http://localhost",
            "localhost:1234",
            "local://",
            "local://unsafe\npipe",
        ] {
            assert!(validate_local_address(address).is_err(), "{address:?}");
        }
    }

    #[test]
    fn explicit_prefill_chunk_and_reserve_are_parsed_without_changing_defaults() {
        let cli = crate::cli::parse(vec![
            "serve",
            "--prefill-tokens",
            "128",
            "--vram-reserve-mib",
            "2048",
        ])
        .into_result()
        .unwrap()
        .value;
        let crate::cli::Command::Serve(options) = cli.command else {
            panic!("serve")
        };
        assert_eq!(options.prefill_tokens, 128);
        assert_eq!(options.vram_reserve_mib, 2048);
    }

    #[test]
    fn previous_prefill_scoring_configuration_remains_an_explicit_override() {
        let cli = crate::cli::parse(["serve", "--prefill-tokens", "16"])
            .into_result()
            .unwrap()
            .value;
        let crate::cli::Command::Serve(options) = cli.command else {
            panic!("serve")
        };
        assert_eq!(options.prefill_tokens, 16);
        assert_eq!(options.max_concurrent, 2);
    }

    #[test]
    fn generated_help_explains_the_prefill_default_tradeoffs_and_rollback() {
        let figue::DriverError::Help { text, suggestion } =
            crate::cli::parse(["serve", "--help"]).unwrap_err()
        else {
            panic!("serve help")
        };
        assert!(suggestion.is_none());
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        for required in [
            "--prefill-tokens",
            "default 64",
            "throughput",
            "memory",
            "delay other work",
            "floating-point scores",
            "can change selections",
            "not numerically identical",
            "Use 16",
            "restart the daemon",
        ] {
            assert!(text.contains(required), "missing {required:?} in {text}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_pipe_names_cannot_select_a_remote_server_or_directory() {
        for address in [
            "local://teamy-llm-service",
            r"local://\\other-server\pipe\llm",
            r"local://\\.\pipe\",
            r"local://\\.\pipe\parent\child",
            r"local://\\.\pipe\parent/child",
        ] {
            assert!(validate_local_address(address).is_err(), "{address:?}");
        }
    }
}
