use super::{
    VideoConfig, VideoEvent, VideoInput, VideoResult, VideoSink, VideoSource, gpu,
    manifest::Manifest,
    podman::{self, ContainerId},
};
use eyre::{Result, WrapErr, ensure};
use std::{path::Path, process::Stdio, time::Duration};
use teamy_cancellation::CancellationToken;
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader},
    process::Child,
};

async fn write_item<T: facet::Facet<'static>>(
    pipe: &mut (impl AsyncWrite + Unpin),
    item: &T,
) -> Result<()> {
    let mut data = facet_json::to_string(item).wrap_err("serializing video item")?;
    ensure!(
        data.len() <= VideoInput::RECORD_BYTES,
        "video record exceeds Vox payload budget"
    );
    data.push('\n');
    pipe.write_all(data.as_bytes())
        .await
        .wrap_err("writing OneVision input")?;
    pipe.flush().await?;
    Ok(())
}

async fn feed(
    mut pipe: impl AsyncWrite + Unpin,
    manifest: &Manifest,
    config: VideoConfig,
    mut input: VideoSource,
) -> Result<()> {
    write_item(&mut pipe, &manifest.files).await?;
    write_item(&mut pipe, &config).await?;
    while let Some(item) = input.recv().await? {
        item.validate(config)?;
        write_item(&mut pipe, &item).await?;
    }
    pipe.shutdown().await?;
    Ok(())
}

async fn collect(
    pipe: impl AsyncRead + Unpin,
    events: &VideoSink,
) -> Result<(VideoResult, VideoEvent)> {
    let mut reader = BufReader::new(pipe);
    let mut result = VideoResult::default();
    let mut ready = false;
    let mut active = std::collections::BTreeSet::new();
    let mut last_response = 0;
    let mut end = None;
    let mut line = String::new();
    loop {
        line.clear();
        let n = (&mut reader)
            .take(VideoInput::RECORD_BYTES as u64 + 1)
            .read_line(&mut line)
            .await?;
        if n == 0 {
            break;
        }
        ensure!(
            n <= VideoInput::RECORD_BYTES && line.ends_with('\n'),
            "incomplete or oversized OneVision event"
        );
        let event =
            facet_json::from_str::<VideoEvent>(&line).wrap_err("invalid OneVision event")?;
        ensure!(end.is_none(), "unexpected event after OneVision completion");
        ensure!(
            ready || matches!(event, VideoEvent::Ready { .. } | VideoEvent::Failed { .. }),
            "expected model readiness before video events"
        );
        match event {
            VideoEvent::Ready { .. } => {
                ensure!(!ready, "duplicate OneVision readiness");
                ready = true;
            }
            VideoEvent::Observed {
                control, response, ..
            } => {
                ensure!(
                    response.is_some() == (control == super::VideoControl::Response),
                    "response ID must agree with the observation's control"
                );
                if let Some(id) = response {
                    ensure!(id.0 > last_response, "reused response ID");
                    last_response = id.0;
                    active.insert(id);
                }
                result.observations += 1;
            }
            VideoEvent::Delta { response, .. } => {
                ensure!(
                    active.contains(&response),
                    "fragment outside an active response"
                );
            }
            VideoEvent::Answer { response, .. } => {
                ensure!(
                    active.remove(&response),
                    "answer outside an active response"
                );
                result.answers += 1;
            }
            VideoEvent::Cancelled { response, .. } => {
                ensure!(active.remove(&response), "unexpected cancellation");
                result.cancelled += 1;
            }
            VideoEvent::Reset { .. } => {
                ensure!(active.is_empty(), "reset before responses drained")
            }
            VideoEvent::Failed { reason } => {
                tracing::warn!(?reason, "OneVision worker failed");
                events.send(event).await?;
                return Err(super::unavailable(reason.message()).into());
            }
            VideoEvent::Rejected { reason } => {
                tracing::debug!(?reason, "OneVision rejected an observation");
                events.send(event).await?;
                return Err(super::invalid(reason.message()).into());
            }
            VideoEvent::Finished { .. } => {
                ensure!(active.is_empty(), "completion before responses drained");
                end = Some(event);
                continue;
            }
            VideoEvent::Compacted { .. } | VideoEvent::CancelResult { .. } => {}
        }
        events
            .send(event)
            .await
            .wrap_err("video event receiver disconnected")?;
    }
    Ok((
        result,
        end.ok_or_else(|| eyre::eyre!("OneVision exited without completion"))?,
    ))
}

/// A closed stdin can race a final error on stdout. Drain the latter on
/// write errors, while keeping validation and cancellation fail-fast.
async fn transfer(
    write: impl std::future::Future<Output = Result<()>>,
    read: impl std::future::Future<Output = Result<(VideoResult, VideoEvent)>>,
) -> Result<(VideoResult, VideoEvent)> {
    tokio::pin!(read);
    tokio::select! {
        result = write => match result {
            Ok(()) => read.await,
            Err(error) => {
                if error.downcast_ref::<std::io::Error>().is_some()
                    // The enclosing exchange still monitors cancellation,
                    // consumer disconnect and GPU pressure during backpressure.
                    && let Err(terminal) = read.await
                {
                    return Err(terminal.wrap_err(format!("{error:#}")));
                }
                Err(error)
            }
        },
        result = &mut read => result,
    }
}

/// Collect a complete terminal result only after both the worker and the
/// attached Podman client have exited. Cancel on a disconnected reader even
/// if the event channel is full.
async fn exchange(
    child: &mut Child,
    id: &ContainerId,
    manifest: &Manifest,
    config: VideoConfig,
    input: VideoSource,
    events: &VideoSink,
    token: &CancellationToken,
) -> Result<(VideoResult, VideoEvent)> {
    let writer = child
        .stdin
        .take()
        .ok_or_else(|| eyre::eyre!("missing Podman stdin"))?;
    let reader = child
        .stdout
        .take()
        .ok_or_else(|| eyre::eyre!("missing Podman stdout"))?;
    let streaming = transfer(
        feed(writer, manifest, config, input),
        collect(reader, events),
    );
    tokio::select! {
        outcome = streaming => outcome,
        _ = token.cancelled() => Err(cancelled()),
        _ = events.closed() => eyre::bail!("video event receiver disconnected"),
        result = gpu::monitor(id) => {
            result.inspect_err(|error| {
                tracing::warn!("OneVision GPU reservation interrupted. Check memory headroom and other GPU sessions");
                tracing::debug!(reason = %format!("{error:#}"), "OneVision GPU monitor detail");
            })?;
            eyre::bail!("GPU monitoring stopped")
        },
    }
}

async fn reap(child: &mut Child) -> Result<std::process::ExitStatus> {
    match tokio::time::timeout(Duration::from_secs(20), child.wait()).await {
        Ok(status) => Ok(status?),
        Err(_) => {
            // This is only the local attach process. Its worker is identified
            // by a separate immutable ID, never by its name or by this PID.
            child
                .kill()
                .await
                .wrap_err("stop stalled Podman attach process")?;
            eyre::bail!("timeout reaping OneVision client")
        }
    }
}

fn cancelled() -> eyre::Report {
    super::ServiceError::new(
        super::ServiceErrorKind::Cancelled,
        "video session cancelled",
    )
    .into()
}

fn failure_after_stop(failure: eyre::Report, stopped: Result<()>) -> eyre::Report {
    match stopped {
        Ok(()) => failure,
        Err(_) => super::unavailable(super::VideoBackendFailure::Cleanup.message()).into(),
    }
}

async fn stop_failed<T>(id: &ContainerId, failure: eyre::Report) -> Result<T> {
    let stopped = podman::stop_owned(id).await.inspect_err(|cleanup| {
        let trigger = failure.downcast_ref::<super::ServiceError>().map(|error| &error.kind);
        tracing::error!(%id, ?trigger, reason = %format!("{cleanup:#}"), "OneVision worker teardown failed");
    });
    Err(failure_after_stop(failure, stopped))
}

// Poll both cancellation channels before container creation and attachment.
// Never drop an in-progress create before it has returned the worker ID.
async fn connected(token: &CancellationToken, events: &VideoSink) -> Result<()> {
    tokio::select! {
        biased;
        _ = token.cancelled() => Err(cancelled()),
        _ = events.closed() => eyre::bail!("video event receiver disconnected"),
        _ = std::future::ready(()) => Ok(()),
    }
}

pub(super) async fn run(
    cache: &Path,
    config: VideoConfig,
    input: VideoSource,
    events: VideoSink,
    token: &CancellationToken,
) -> Result<VideoResult> {
    let manifest = Manifest::pinned()?;
    // All work before create is read-only. Make it cancellable without
    // interrupting the one operation that returns our container's identity.
    let cmd = tokio::select! {
        result = podman::prepare(&manifest, cache) => result.inspect_err(|error| {
            tracing::warn!("OneVision admission failed. Check the pinned image, WSL memory, driver and GPU availability");
            tracing::debug!(reason = %format!("{error:#}"), "OneVision admission detail");
        })?,
        _ = token.cancelled() => return Err(cancelled()),
        _ = events.closed() => eyre::bail!("video event receiver disconnected"),
    };
    connected(token, &events).await?;
    let id = podman::create(cmd).await?;
    if let Err(error) = connected(token, &events).await {
        return stop_failed(&id, error).await;
    }
    tracing::debug!(%id, "starting isolated OneVision worker");
    let attached = podman::podman()
        .args(["start", "--attach", "--interactive", id.as_str()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        // Guest tracebacks can quote prompts. The worker exposes only
        // typed diagnostics on stdout. A descendant holding a diagnostic
        // pipe must never keep the GPU lease alive after attach exits.
        .stderr(Stdio::null())
        .spawn()
        .wrap_err("starting OneVision worker");
    let mut child = match attached {
        Ok(child) => child,
        Err(error) => return stop_failed(&id, error).await,
    };
    let (result, end) = match exchange(&mut child, &id, &manifest, config, input, &events, token)
        .await
    {
        Ok(receipt) => receipt,
        Err(error) => {
            let failure = stop_failed(&id, error).await;
            // Keep the primary failure. Report an attach-process failure
            // separately without stopping the same container a second time.
            if let Err(error) = reap(&mut child).await {
                tracing::error!(%id, %error, "failed to reap OneVision attach process after abort");
            }
            return failure;
        }
    };
    match reap(&mut child).await {
        Ok(status) if status.success() => {}
        Ok(status) => {
            tracing::warn!(%id, %status, "OneVision exited unsuccessfully after completion");
            return stop_failed(&id, eyre::eyre!("OneVision exited with {status}")).await;
        }
        Err(error) => {
            tracing::error!(%id, %error, "failed to reap OneVision attach process");
            return stop_failed(&id, error).await;
        }
    }
    tokio::select! {
        result = async {
            events.send(end).await.wrap_err("video completion receiver disconnected")?;
            events.finish().await
        } => result?,
        _ = token.cancelled() => return Err(cancelled()),
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::mpsc;

    #[test]
    fn shutdown_failure_overrides_rejection_and_cancellation_without_echoing_details() {
        use super::super::{ServiceError, ServiceErrorKind, VideoBackendFailure, invalid};
        for trigger in [cancelled(), invalid("rejected").into()] {
            let error = failure_after_stop(trigger, Err(eyre::eyre!("private diagnostic")));
            let typed = error.downcast_ref::<ServiceError>();
            assert_eq!(
                typed.map(|e| &e.kind),
                Some(&ServiceErrorKind::BackendUnavailable)
            );
            let message = VideoBackendFailure::Cleanup.message();
            assert_eq!(typed.map(|e| e.message.as_str()), Some(message));
            assert_eq!(VideoBackendFailure::safe_message(message), Some(message));
        }
        let error = failure_after_stop(cancelled(), Ok(()));
        assert_eq!(
            error.downcast_ref::<ServiceError>().map(|e| &e.kind),
            Some(&ServiceErrorKind::Cancelled)
        );
    }

    #[tokio::test]
    async fn disconnected_subscriber_cannot_start_a_new_worker() -> Result<()> {
        let (tx, rx) = mpsc::channel(1);
        let sink = VideoSink::Local(tx);
        let token = CancellationToken::new();
        connected(&token, &sink).await?;
        drop(rx);
        assert!(connected(&token, &sink).await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn broken_upload_retains_a_missing_worker_terminal() {
        let (tx, _rx) = mpsc::channel(1);
        let sink = VideoSink::Local(tx);
        let (stopped, wait) = tokio::sync::oneshot::channel();
        let write = async {
            let _ = stopped.send(());
            Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe))
                .wrap_err("writing OneVision input")
        };
        let read = async {
            wait.await?;
            collect(tokio::io::empty(), &sink).await
        };
        let error = transfer(write, read).await.unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("writing OneVision input"));
        assert!(message.contains("exited without completion"));
    }

    #[tokio::test]
    async fn a_broken_write_still_delivers_the_pending_rejection() -> Result<()> {
        use super::super::{ServiceError, VideoRejection};
        let data = concat!(
            "{\"ready\":{\"load_us\":1,\"stage_us\":1,\"allocated_mib\":2}}\n",
            "{\"rejected\":{\"reason\":\"invalid-media\"}}\n",
        );
        let (tx, mut rx) = mpsc::channel(2);
        let sink = VideoSink::Local(tx);
        let (stopped, wait) = tokio::sync::oneshot::channel();
        let write = async {
            let _ = stopped.send(());
            Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe))
                .wrap_err("writing OneVision input")
        };
        let read = async {
            wait.await?;
            collect(data.as_bytes(), &sink).await
        };
        let error = transfer(write, read).await.unwrap_err();
        assert_eq!(
            error
                .downcast_ref::<ServiceError>()
                .map(|e| e.message.as_str()),
            Some(VideoRejection::InvalidMedia.message())
        );
        assert!(matches!(rx.try_recv()?, VideoEvent::Ready { .. }));
        assert!(matches!(
            rx.try_recv()?,
            VideoEvent::Rejected {
                reason: VideoRejection::InvalidMedia
            }
        ));
        Ok(())
    }

    #[tokio::test]
    async fn startup_errors_are_typed_and_never_echo_guest_text() -> Result<()> {
        use super::super::{ServiceError, VideoBackendFailure};
        let (tx, mut rx) = mpsc::channel(1);
        let sink = VideoSink::Local(tx);
        let error = collect(b"{\"failed\":{\"reason\":\"assets\"}}\n".as_slice(), &sink)
            .await
            .unwrap_err();
        let message = error
            .downcast_ref::<ServiceError>()
            .map(|e| e.message.as_str());
        assert_eq!(message, Some(VideoBackendFailure::Assets.message()));
        assert!(matches!(
            rx.try_recv()?,
            VideoEvent::Failed {
                reason: VideoBackendFailure::Assets
            }
        ));
        assert!(
            VideoBackendFailure::safe_message("[video-model] synthetic untrusted text").is_none()
        );
        assert!(
            collect(
                b"{\"failed\":{\"reason\":\"untrusted\"}}\n".as_slice(),
                &sink
            )
            .await
            .is_err()
        );
        assert!(rx.try_recv().is_err());
        Ok(())
    }

    #[tokio::test]
    async fn missing_duplicate_and_trailing_terminals_fail_closed() {
        let ready = "{\"ready\":{\"load_us\":19,\"stage_us\":12,\"allocated_mib\":10019}}\n";
        let end = "{\"finished\":{\"peak_mib\":10120,\"reserved_mib\":10240}}\n";
        let observed = "{\"observed\":{\"at_ms\":1,\"control\":\"response\",\"response\":1,\"source_tokens\":245,\"visual_tokens\":84,\"elapsed_us\":35}}\n";
        let delta = "{\"delta\":{\"response\":1,\"text\":\"a\"}}\n";
        let cancel = "{\"cancelled\":{\"response\":1,\"reason\":\"client\"}}\n";
        for body in [
            format!("{ready}{observed}{end}"),
            format!("{ready}{delta}{end}"),
            format!("{ready}{observed}{cancel}{delta}{end}"),
            format!("{ready}{observed}{cancel}{cancel}{end}"),
            ready.to_owned(),
            end.to_owned(),
            format!("{ready}{end}{end}"),
            format!("{ready}{ready}{end}"),
            format!("{ready}{{broken"),
        ] {
            let (tx, _rx) = mpsc::channel(8);
            assert!(
                collect(body.as_bytes(), &VideoSink::Local(tx))
                    .await
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn a_single_credit_drains_in_order_without_a_lifetime_limit() -> Result<()> {
        let mut body =
            String::from("{\"ready\":{\"load_us\":1,\"stage_us\":1,\"allocated_mib\":2}}\n");
        body.push_str("{\"observed\":{\"at_ms\":1,\"control\":\"response\",\"response\":1,\"source_tokens\":245,\"visual_tokens\":84,\"elapsed_us\":35}}\n");
        for i in 0..64 {
            body.push_str(&format!(
                "{{\"delta\":{{\"response\":1,\"text\":\"{i}\"}}}}\n"
            ));
        }
        body.push_str("{\"cancelled\":{\"response\":1,\"reason\":\"client\"}}\n");
        body.push_str("{\"finished\":{\"peak_mib\":3,\"reserved_mib\":4}}\n");
        let (tx, mut rx) = mpsc::channel(1);
        let sink = VideoSink::Local(tx);
        let events = async {
            ensure!(
                matches!(rx.recv().await, Some(VideoEvent::Ready { .. })),
                "missing readiness"
            );
            ensure!(
                matches!(rx.recv().await, Some(VideoEvent::Observed { .. })),
                "missing observation"
            );
            for i in 0..64 {
                ensure!(
                    matches!(rx.recv().await, Some(VideoEvent::Delta { text, .. }) if text == i.to_string()),
                    "event order"
                );
            }
            ensure!(
                matches!(rx.recv().await, Some(VideoEvent::Cancelled { .. })),
                "missing cancellation"
            );
            Ok::<(), eyre::Report>(())
        };
        let (receipt, drained) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(collect(body.as_bytes(), &sink), events)
        })
        .await?;
        drained?;
        assert!(matches!(receipt?.1, VideoEvent::Finished { .. }));
        Ok(())
    }
}
