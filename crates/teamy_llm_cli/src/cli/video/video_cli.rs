use super::{input, output::Output, session};
use crate::cli::{cli_output::CliOutput, daemon_args::DaemonArgs, output::OutputFormat};
use crate::safe_failure::SafeFailure;
use eyre::{Result, WrapErr, ensure};
use facet::Facet;
use figue as args;
use std::path::PathBuf;
use teamy_cancellation::CancellationToken;
use teamy_llm_core::{ServiceError, ServiceErrorKind};
use teamy_llm_service::{
    TeamyLlmService,
    video::{VideoBackendFailure, VideoConfig, VideoRejection},
};

/// Observe a local synthetic clip or timestamped screenshots with OneVision 2.5.
/// Streaming sessions accept one Facet VideoInput per line. Close stdin to drain.
/// Use --output-format json for one typed event per line including silence.
#[derive(Debug, Facet)]
pub struct VideoCli {
    #[facet(flatten, default)]
    pub execution: DaemonArgs,
    /// Pinned offline cache for local inference. With --daemon set this on serve instead.
    #[facet(args::named)]
    pub onevision_cache: Option<PathBuf>,
    /// Local H.264 MP4 with one video stream, no audio. Requires --start-ms.
    #[facet(args::named)]
    pub clip: Option<PathBuf>,
    /// Explicit session timestamp of the first presentation in a clip.
    #[facet(args::named)]
    pub start_ms: Option<u64>,
    /// Clip sampling interval in milliseconds. Defaults to 500.
    #[facet(args::named)]
    pub every_ms: Option<u32>,
    /// First sampling target relative to the clip start. Defaults to zero.
    #[facet(args::named)]
    pub phase_ms: Option<u32>,
    /// Repeat in timestamp order, e.g. --frame 0=first.png --frame 250=next.jpg.
    #[facet(args::named, default)]
    pub frame: Vec<String>,
    /// Attach this question to the final sampled frame or screenshot.
    #[facet(args::named)]
    pub question: Option<String>,
    /// Read a live sequence of typed VideoInput JSON lines on stdin.
    #[facet(args::named, default)]
    pub stream: bool,
    /// Total context including the answer reserve. Pilot maximum is 4096.
    #[facet(args::named, default = 4096)]
    pub context_tokens: u32,
    /// Generation tokens per branch, excluding the control token.
    #[facet(args::named, default = 64)]
    pub answer_tokens: u32,
    /// Visual window. Compact to half when full. I+P needs at least four.
    #[facet(args::named, default = 8)]
    pub frames: u32,
}

impl VideoCli {
    pub(crate) fn endpoint(&self) -> Result<Option<String>> {
        self.execution.endpoint().wrap_err(SafeFailure::Video(
            "[invalid-input] video accepts a single local:// daemon or --no-daemon",
        ))
    }

    fn validate(&self, remote: bool) -> Result<VideoConfig> {
        ensure!(
            remote != self.onevision_cache.is_some(),
            SafeFailure::Video(
                "[invalid-input] set --onevision-cache on the local video command or on serve when using --daemon"
            )
        );
        ensure!(
            usize::from(self.clip.is_some())
                + usize::from(!self.frame.is_empty())
                + usize::from(self.stream)
                == 1,
            SafeFailure::Video(
                "[invalid-input] choose one of --clip, repeated --frame or --stream"
            )
        );
        ensure!(
            self.clip.is_some()
                || (self.start_ms.is_none() && self.every_ms.is_none() && self.phase_ms.is_none()),
            SafeFailure::Video(
                "[invalid-input] --start-ms, --every-ms and --phase-ms require --clip"
            )
        );
        ensure!(
            !self.stream || self.question.is_none(),
            SafeFailure::Video("[invalid-input] with --stream, supply questions in VideoInput")
        );
        ensure!(
            self.clip.is_none() || self.start_ms.is_some(),
            SafeFailure::Video(
                "[invalid-input] --clip requires --start-ms for the first presentation timestamp"
            )
        );
        ensure!(
            self.phase_ms.unwrap_or(0) < self.every_ms.unwrap_or(500),
            SafeFailure::Video(
                "[invalid-input] --phase-ms must be less than a positive --every-ms"
            )
        );
        let config = VideoConfig {
            context_tokens: self.context_tokens,
            answer_tokens: self.answer_tokens,
            frames: self.frames,
        };
        config.validate().wrap_err(SafeFailure::Video(
            "[invalid-input] video requires at least two frames, a positive answer budget and room for input and control in at most 4096 context tokens",
        ))?;
        Ok(config)
    }

    fn session_error(error: eyre::Report, cancelled: bool, remote: bool) -> eyre::Report {
        if error.downcast_ref::<SafeFailure>().is_some() {
            return error;
        }
        let message = if let Some(service) = error.downcast_ref::<ServiceError>() {
            match service.kind {
                ServiceErrorKind::Cancelled => "[cancelled] video session cancelled",
                ServiceErrorKind::InvalidRequest => [
                    VideoRejection::InvalidMedia,
                    VideoRejection::InvalidTime,
                    VideoRejection::ContextLimit,
                ]
                .into_iter()
                .map(VideoRejection::message)
                .find(|hint| *hint == service.message)
                .unwrap_or("[video-input] check timestamps, media, token budgets and video --help"),
                ServiceErrorKind::BackendUnavailable => {
                    VideoBackendFailure::safe_message(&service.message).unwrap_or(
                        "[video-backend] check --onevision-cache on the runner, pinned rootless Podman image, WSL memory and exclusive GPU access"
                    )
                }
                _ => return error,
            }
        } else if cancelled {
            "[cancelled] video session cancelled"
        } else if remote {
            "[video-daemon] check the local:// address and running serve --onevision-cache"
        } else {
            "[video-session] input or event stream interrupted. Check video --help"
        };
        error.wrap_err(SafeFailure::Video(message))
    }

    #[tracing::instrument(name = "llm_video", skip_all)]
    pub async fn invoke(
        self,
        service: TeamyLlmService,
        requested: Option<OutputFormat>,
        cancellation: CancellationToken,
    ) -> Result<CliOutput> {
        let endpoint = self.endpoint()?;
        let config = self.validate(endpoint.is_some())?;
        let output = Output::new(requested).wrap_err(SafeFailure::Video(
            "[invalid-input] video supports --output-format text or json",
        ))?;
        let service = match &self.onevision_cache {
            Some(root) => service.with_onevision(root.clone()).wrap_err(SafeFailure::Video(
                "[video-cache] check --onevision-cache and verify the pinned assets with scripts/onevision-assets.py verify --cache PATH",
            ))?,
            None => service,
        };
        let live = self.stream;
        let input = input::read(self, config).wrap_err(SafeFailure::Video(
            "[invalid-input] check local H.264 MP4 or MILLISECONDS=PATH PNG/JPEG, the optional question and 8 MiB media budget",
        ))?;
        let result = if let Some(address) = endpoint.as_deref() {
            session::remote(address, config, input, output, cancellation.child_token()).await
        } else {
            session::local(service, config, input, output, cancellation.child_token()).await
        };
        result.map_err(|error| {
            Self::session_error(error, cancellation.is_cancelled(), endpoint.is_some())
        })?;
        // Live input has no wall-clock budget. Batch startup includes loading 10 GiB.
        Ok(CliOutput::none(
            (!live).then_some(std::time::Duration::from_secs(120)),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Command, parse};

    fn options(args: &[&str]) -> Result<VideoCli> {
        let value = parse(std::iter::once("video").chain(args.iter().copied()))
            .into_result()?
            .value;
        let Command::Video(video) = value.command else {
            eyre::bail!("wrong command")
        };
        Ok(video)
    }

    #[test]
    fn cancellation_does_not_hide_a_cleanup_failure_in_the_cli() {
        let message = VideoBackendFailure::Cleanup.message();
        let typed = ServiceError::new(ServiceErrorKind::BackendUnavailable, message);
        let error = VideoCli::session_error(typed.into(), true, true);
        assert_eq!(
            error.downcast_ref::<SafeFailure>(),
            Some(&SafeFailure::Video(message))
        );
    }

    #[test]
    fn explicit_clock_and_model_owner_are_required() -> Result<()> {
        let local = options(&[
            "--onevision-cache",
            "cache",
            "--clip",
            "clip.mp4",
            "--start-ms",
            "0",
        ])?;
        assert!(local.validate(false).is_ok());
        assert!(local.validate(true).is_err());
        let missing = options(&["--onevision-cache", "cache", "--clip", "clip.mp4"])?;
        assert!(missing.validate(false).is_err());
        let unknown = options(&["--stream", "--question", "mixed"])?;
        assert!(unknown.validate(true).is_err());
        let phase = options(&["--clip", "clip.mp4", "--start-ms", "0", "--every-ms", "0"])?;
        assert!(phase.validate(true).is_err());
        let remote = options(&["--daemon", "--frame", "0=a.png", "--frame", "17=b.png"])?;
        assert_eq!(remote.frame, ["0=a.png", "17=b.png"]);
        assert!(remote.validate(true).is_ok());
        assert!(remote.execution.endpoint()?.is_some());
        assert!(
            options(&["--daemon=tcp://example.invalid", "--stream"])?
                .execution
                .endpoint()
                .is_err()
        );
        Ok(())
    }
}
