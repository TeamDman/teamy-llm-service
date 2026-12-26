//! Opt-in timestamped OneVision sessions. The server owns the local cache,
//! Podman policy and GPU lease. Clients send media bytes and typed controls.
use teamy_llm_core::{ServiceError, ServiceErrorKind};

mod frame;
pub use frame::VideoFrame;

mod clip;
pub use clip::VideoClip;

mod canvases;
pub use canvases::VideoCanvases;

mod question;
pub use question::VideoQuestion;

mod cancel_response;
pub use cancel_response::CancelResponse;

mod observation_time;
mod response_id;
mod video_backend_failure;
mod video_config;
mod video_control;
mod video_event;
mod video_input;
mod video_rejection;

pub use observation_time::ObservationTime;
pub use response_id::ResponseId;
pub use video_backend_failure::VideoBackendFailure;
pub use video_config::VideoConfig;
pub use video_control::VideoControl;
pub use video_event::VideoEvent;
pub use video_input::VideoInput;
pub use video_rejection::VideoRejection;

fn invalid(message: impl Into<String>) -> ServiceError {
    ServiceError::new(ServiceErrorKind::InvalidRequest, message)
}

mod asset;
mod gpu;
mod manifest;
mod podman;
mod sidecar;
mod video_daemon_request;
mod video_result;
mod video_sink;
mod video_source;

pub use video_daemon_request::VideoDaemonRequest;
pub use video_result::VideoResult;
pub(crate) use video_sink::VideoSink;
pub(crate) use video_source::VideoSource;

use super::TeamyLlmService;
use std::path::PathBuf;
use teamy_cancellation::CancellationToken;
use tokio::sync::mpsc;

fn unavailable(error: impl std::fmt::Display) -> ServiceError {
    ServiceError::new(ServiceErrorKind::BackendUnavailable, format!("{error:#}"))
}

impl TeamyLlmService {
    /// Enable this optional provider only on the configured service instance.
    pub fn with_onevision(mut self, cache: PathBuf) -> Result<Self, ServiceError> {
        if !cfg!(windows) {
            return Err(unavailable(
                "OneVision requires Windows and the rootless WSL GPU machine",
            ));
        }
        let cache = cache.canonicalize().map_err(|error| {
            invalid(format!(
                "cannot open OneVision cache {}: {error}",
                cache.display()
            ))
        })?;
        manifest::Manifest::pinned()
            .and_then(|lock| lock.mounts(&cache))
            .map_err(unavailable)?;
        self.onevision_cache = Some(cache);
        Ok(self)
    }

    /// Local stream entry point. Each handle carries at most its configured
    /// queue credit. Dropping the event receiver cancels the session.
    pub async fn video_session(
        &self,
        config: VideoConfig,
        input: mpsc::Receiver<VideoInput>,
        events: mpsc::Sender<VideoEvent>,
        token: CancellationToken,
    ) -> Result<VideoResult, ServiceError> {
        let service = self.clone();
        tokio::task::spawn_blocking(move || {
            service.run_video(
                config,
                VideoSource::Local(input),
                VideoSink::Local(events),
                token,
            )
        })
        .await
        .map_err(|error| unavailable(format!("video worker failed: {error}")))?
    }

    // Called on the blocking pool. The exclusive GPU lease must live through
    // container teardown, even if the initiating RPC is dropped.
    pub(crate) fn run_video(
        &self,
        config: VideoConfig,
        input: VideoSource,
        events: VideoSink,
        token: CancellationToken,
    ) -> Result<VideoResult, ServiceError> {
        config.validate()?;
        let cache = self
            .onevision_cache
            .as_deref()
            .ok_or_else(|| unavailable(VideoBackendFailure::Disabled.message()))?;
        super::check_cancelled(Some(&token))?;
        let _access = self.gpu_queue.try_write().map_err(|error| match error {
            std::sync::TryLockError::WouldBlock => unavailable(VideoBackendFailure::Busy.message()),
            std::sync::TryLockError::Poisoned(error) => super::map_poison(error),
        })?;
        if !self
            .cached_gguf_runtimes
            .lock()
            .map_err(super::map_poison)?
            .is_empty()
            || !self
                .cached_burn_runtimes
                .lock()
                .map_err(super::map_poison)?
                .is_empty()
        {
            return Err(unavailable(VideoBackendFailure::Resident.message()));
        }
        let result = tokio::runtime::Handle::current()
            .block_on(sidecar::run(cache, config, input, events, &token));
        // A typed failure (especially unconfirmed teardown) must survive a
        // concurrent cancellation. The sidecar classifies cancellation at source.
        result.map_err(|error| match error.downcast_ref::<ServiceError>() {
            Some(typed) => typed.clone(),
            None => unavailable(format!("{error:#}")),
        })
    }
}

#[cfg(test)]
mod tests;
