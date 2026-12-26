//! Continue draining events and diagnostic credit while the client uploads.
//! A terminal status alone never substitutes for a complete event stream.
use super::{input::Inputs, output::Output};
use crate::safe_failure::SafeFailure;
use eyre::{Result, WrapErr, eyre};
use std::{future::Future, time::Duration};
use teamy_cancellation::CancellationToken;
use teamy_llm_core::{ServiceError, ServiceErrorKind};
use teamy_llm_service::{
    TeamyLlmService,
    video::{
        VideoBackendFailure, VideoConfig, VideoDaemonRequest, VideoEvent, VideoInput, VideoResult,
    },
    vox_api::TeamyLlmClient,
};
use tokio::sync::mpsc;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const INPUT: SafeFailure = SafeFailure::Video(
    "[invalid-input] check VideoInput fields, observation time and inline media or the next --frame file",
);

fn after_abort(primary: eyre::Report, reply: Result<VideoResult>) -> eyre::Report {
    if let Err(worker) = reply {
        let typed = worker.downcast_ref::<ServiceError>();
        if typed.is_some_and(|e| VideoBackendFailure::Cleanup.matches(e)) {
            return worker;
        }
        if !typed.is_some_and(|e| e.kind == ServiceErrorKind::Cancelled)
            && worker
                .downcast_ref::<teamy_cancellation::CancellationError>()
                .is_none()
        {
            let kind = typed.map(|e| &e.kind);
            tracing::warn!(
                ?kind,
                "video worker also failed while aborting the client stream"
            );
        }
    }
    primary
}

async fn drive(
    reply: impl Future<Output = Result<VideoResult>>,
    upload: impl Future<Output = Result<()>>,
    download: impl Future<Output = Result<Output>>,
    token: &CancellationToken,
) -> Result<()> {
    // An upload can fail because the worker has already rejected the input.
    // Wait for worker teardown under the session cancellation token. Only
    // a reply already received starts the normal Vox terminal drain grace.
    const TERMINAL_DRAIN: Duration = Duration::from_secs(5);
    tokio::pin!(reply, upload);
    let mut download = Box::pin(download);
    let mut uploading = true;
    let mut closed = None;
    let mut output = None;
    loop {
        tokio::select! {
            result = &mut upload, if uploading => {
                uploading = false;
                let Err(error) = result else { continue };
                if error.downcast_ref::<SafeFailure>().is_some() {
                    token.request_cancel("invalid video input");
                    // Release the receiver and its credit before joining the worker.
                    drop(download);
                    return Err(after_abort(error, reply.await));
                }
                closed = Some(error);
            }
            result = &mut download, if output.is_none() => {
                match result {
                    Ok(events) => output = Some(events),
                    Err(error) => {
                        token.request_cancel("video event stream failed");
                        return Err(after_abort(error, reply.await));
                    }
                }
            }
            result = &mut reply => {
                if let Err(worker) = result {
                    // The last event can still be in transit over Vox.
                    if output.is_none() {
                        match tokio::time::timeout(TERMINAL_DRAIN, &mut download).await {
                            Ok(Ok(_)) => {}
                            Ok(Err(_)) => tracing::warn!("video event stream also failed during terminal drain"),
                            Err(_) => tracing::warn!("timed out draining the final video event"),
                        }
                    }
                    return Err(worker);
                }
                let events = match output {
                    Some(events) => events,
                    None => download.await?,
                };
                return closed.map_or_else(|| events.complete(), Err);
            }
        }
    }
}

pub(super) async fn local(
    service: TeamyLlmService,
    config: VideoConfig,
    mut inputs: Inputs,
    mut output: Output,
    token: CancellationToken,
) -> Result<()> {
    let (input_tx, input_rx) = mpsc::channel::<VideoInput>(2);
    let (event_tx, mut event_rx) = mpsc::channel::<VideoEvent>(16);
    let upload = async move {
        while let Some(item) = inputs.recv().await {
            input_tx
                .send(item.wrap_err(INPUT)?)
                .await
                .wrap_err("local video receiver closed")?;
        }
        Ok(())
    };
    let download = async move {
        while let Some(event) = event_rx.recv().await {
            output.event(event)?;
        }
        Ok(output)
    };
    let reply = async {
        Ok(service
            .video_session(config, input_rx, event_tx, token.clone())
            .await?)
    };
    drive(reply, upload, download, &token).await
}

pub(super) async fn remote(
    address: &str,
    config: VideoConfig,
    mut inputs: Inputs,
    mut output: Output,
    token: CancellationToken,
) -> Result<()> {
    crate::cli::serve::validate_local_address(address)?;
    let connection = tokio::select! {
        result = vox::connect(address).channel_capacity(2).connect_timeout(CONNECT_TIMEOUT) =>
            result.wrap_err("cannot connect to video daemon, no local fallback")?,
        _ = token.cancelled() => return Err(eyre!("video connection cancelled")),
    };
    let result = async {
        let client: TeamyLlmClient = tokio::time::timeout(CONNECT_TIMEOUT, connection.open_lane())
            .await
            .wrap_err("video lane negotiation timed out")??;
        let (input_tx, input_rx) = vox::channel::<VideoDaemonRequest>();
        let (event_tx, mut event_rx) = vox::channel::<VideoEvent>();
        let (logs_tx, logs_rx) = vox::channel::<teamy_llm_core::RemoteLogEvent>();
        let (cancel_tx, cancel_rx) = vox::channel::<()>();
        let upload = async move {
            input_tx
                .send(VideoDaemonRequest::Start {
                    config,
                    log_filter: crate::logging::effective_filter(),
                })
                .await
                .wrap_err("opening video session")?;
            while let Some(item) = inputs.recv().await {
                input_tx
                    .send(VideoDaemonRequest::Input(item.wrap_err(INPUT)?))
                    .await
                    .wrap_err("sending video observation")?;
            }
            input_tx
                .close(Default::default())
                .await
                .wrap_err("draining video observations")
        };
        let download = async move {
            while let Some(event) = event_rx.recv().await.wrap_err("receiving video events")? {
                let mut owned = None;
                drop(event.map(|event| owned = Some(event)));
                output.event(owned.ok_or_else(|| eyre!("missing video event projection"))?)?;
            }
            Ok(output)
        };
        let reply = async {
            // The shared drain prioritizes the caller's cancellation. A
            // received teardown failure must still reach the operator.
            let mut cleanup = None;
            let call = async {
                client
                    .video(input_rx, event_tx, cancel_rx, logs_tx)
                    .await
                    .map_err(|error| match error {
                        vox::VoxError::User(error) => {
                            if VideoBackendFailure::Cleanup.matches(&error) {
                                cleanup = Some((*error).clone());
                            }
                            eyre::Report::new(*error)
                        }
                        transport => eyre!("video daemon call failed: {transport}"),
                    })
            };
            let cancel = async {
                cancel_tx
                    .send(())
                    .await
                    .wrap_err("sending video cancellation")
            };
            let result = crate::cli::daemon_drain::drain_reply_and_logs(
                call,
                crate::cli::daemon_client::receive_logs(
                    logs_rx,
                    &mut crate::remote_logging::replay,
                ),
                cancel,
                &token,
            )
            .await;
            cleanup.map_or(result, |error| Err(error.into()))
        };
        drive(reply, upload, download, &token).await
    }
    .await;
    let closed = connection.shutdown();
    result?;
    closed.wrap_err("closing video daemon connection")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::pending;

    #[tokio::test]
    async fn worker_rejection_survives_closed_upload_and_late_event() {
        let token = CancellationToken::new();
        let (closed, uploaded) = tokio::sync::oneshot::channel();
        let (issued, terminal) = tokio::sync::oneshot::channel();
        let mut drained = false;
        let reply = async {
            uploaded.await?;
            let _ = issued.send(());
            Err(ServiceError::new(ServiceErrorKind::InvalidRequest, "rejected").into())
        };
        let upload = async {
            let _ = closed.send(());
            Err(eyre!("receiver closed"))
        };
        let download = async {
            terminal.await?;
            drained = true;
            Output::new(None)
        };
        let result = drive(reply, upload, download, &token).await;
        let error = result.unwrap_err();
        assert_eq!(
            error.downcast_ref::<ServiceError>().map(|e| &e.kind),
            Some(&ServiceErrorKind::InvalidRequest)
        );
        assert!(drained);
        assert!(!token.is_cancelled());
    }

    #[tokio::test]
    async fn invalid_input_releases_event_credit_and_reports_failed_shutdown() -> Result<()> {
        let token = CancellationToken::new();
        let (sender, closed) = tokio::sync::oneshot::channel::<()>();
        let download = async move {
            let _sender = sender;
            pending().await
        };
        let reply = async {
            token.cancelled().await;
            assert!(closed.await.is_err());
            Err(ServiceError::new(
                ServiceErrorKind::BackendUnavailable,
                VideoBackendFailure::Cleanup.message(),
            )
            .into())
        };
        let error = tokio::time::timeout(
            Duration::from_secs(2),
            drive(reply, async { Err(eyre!(INPUT)) }, download, &token),
        )
        .await?
        .unwrap_err();
        assert!(
            error
                .downcast_ref::<ServiceError>()
                .is_some_and(|e| VideoBackendFailure::Cleanup.matches(e))
        );
        Ok(())
    }

    #[tokio::test]
    async fn local_input_failure_cancels_the_worker_only() {
        let user = CancellationToken::new();
        let token = user.child_token();
        let reply = async {
            token.cancelled().await;
            Err(eyre!("worker stopped"))
        };
        let result = drive(reply, async { Err(eyre!(INPUT)) }, pending(), &token).await;
        assert_eq!(
            result.unwrap_err().downcast_ref::<SafeFailure>(),
            Some(&INPUT)
        );
        assert!(token.is_cancelled());
        assert!(!user.is_cancelled());
    }
}
