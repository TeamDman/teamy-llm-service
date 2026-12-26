//! Resident RPC generation with bounded streaming and per-call cancellation.
//!
//! Native inference is synchronous. It must run off the Vox driver task so
//! that channel credits, client cancellation and unrelated calls can progress.
use std::future::Future;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

use super::video::{
    VideoBackendFailure, VideoDaemonRequest, VideoEvent, VideoResult, VideoSink, VideoSource,
};
use super::{
    ModelDefaultInfo, ResidentMemoryReport,
    decision::{DecideOutput, DecisionConfig},
    request_logs::RequestLogCapture,
};
use teamy_cancellation::CancellationToken;
use teamy_llm_core::RemoteLogEvent;
use tokio::sync::{Notify, mpsc, oneshot};
use tracing::Instrument;

use super::{
    GenerateEvent, GenerateRequest, GenerateResult, ModelReport, ModelSelector, ModelStatus,
    PrepareEvent, PrepareModelRequest, PrepareModelResult, ServiceError, ServiceErrorKind,
    ServiceHealth, TeamyLlmService,
};

const EVENT_BRIDGE_CAPACITY: usize = 16;

/// Owned request and logging policy keep RPC argument tuples within the pinned schema support.
#[derive(facet::Facet)]
pub struct GenerateDaemonRequest {
    pub request: GenerateRequest,
    pub log_filter: String,
}
#[derive(facet::Facet)]
pub struct DecideDaemonRequest {
    pub config: DecisionConfig,
    pub request_json: String,
    pub log_filter: String,
}

#[vox::service]
pub trait TeamyLlm {
    /// Explicit capability admission; older daemons cannot silently discard chat history.
    async fn conversation_version(&self) -> u32;
    async fn health(&self) -> ServiceHealth;
    async fn status(&self) -> Result<super::runtime_status::RuntimeStatus, ServiceError>;
    /// Cancel/drain inference; close the listener after the client acknowledges the reply.
    async fn stop(
        &self,
        acknowledgement: vox::Rx<()>,
    ) -> Result<super::runtime_status::StopReport, ServiceError>;
    async fn list_models(&self) -> Result<Vec<ModelStatus>, ServiceError>;
    async fn default_model(&self) -> Result<ModelDefaultInfo, ServiceError>;
    /// Report current Qwen allocations and driver memory without loading weights.
    async fn memory(&self) -> Result<ResidentMemoryReport, ServiceError>;
    async fn inspect_model(&self, selector: ModelSelector) -> Result<ModelReport, ServiceError>;
    async fn prepare_model(
        &self,
        request: PrepareModelRequest,
        events: vox::Tx<PrepareEvent>,
    ) -> Result<PrepareModelResult, ServiceError>;
    /// Legacy generation signature. Event delivery failure and RPC teardown
    /// still cancel its inference; explicit control uses generate_cancellable.
    async fn generate(
        &self,
        request: GenerateRequest,
        events: vox::Tx<GenerateEvent>,
    ) -> Result<GenerateResult, ServiceError>;
    /// Keep the paired cancellation Tx alive for the entire call. Sending ()
    /// or closing that channel requests cancellation of this call only.
    async fn generate_cancellable(
        &self,
        request: GenerateRequest,
        events: vox::Tx<GenerateEvent>,
        cancellation: vox::Rx<()>,
    ) -> Result<GenerateResult, ServiceError>;
    /// Version-matched client call with bounded request-specific diagnostics.
    async fn generate_logged(
        &self,
        call: GenerateDaemonRequest,
        events: vox::Tx<GenerateEvent>,
        cancellation: vox::Rx<()>,
        logs: vox::Tx<RemoteLogEvent>,
    ) -> Result<GenerateResult, ServiceError>;
    /// An opt-in, bounded duplex observation session on the local GPU.
    async fn video(
        &self,
        inputs: vox::Rx<VideoDaemonRequest>,
        events: vox::Tx<VideoEvent>,
        cancellation: vox::Rx<()>,
        logs: vox::Tx<RemoteLogEvent>,
    ) -> Result<VideoResult, ServiceError>;
    /// Julia uses its numerical owner; Qwen shares the generation scheduler and weights.
    async fn decide(
        &self,
        call: DecideDaemonRequest,
        cancellation: vox::Rx<()>,
        logs: vox::Tx<RemoteLogEvent>,
    ) -> Result<DecideOutput, ServiceError>;
}

impl TeamyLlm for TeamyLlmService {
    async fn video(
        &self,
        inputs: vox::Rx<VideoDaemonRequest>,
        events: vox::Tx<VideoEvent>,
        cancellation: vox::Rx<()>,
        logs: vox::Tx<RemoteLogEvent>,
    ) -> Result<VideoResult, ServiceError> {
        video_over_vox(self.clone(), inputs, events, cancellation, logs, None, None).await
    }
    async fn conversation_version(&self) -> u32 {
        1
    }
    async fn status(&self) -> Result<super::runtime_status::RuntimeStatus, ServiceError> {
        self.runtime_status(
            super::runtime_status::ServerIdentity {
                pid: std::process::id(),
                build: env!("CARGO_PKG_VERSION").into(),
                endpoint: "in-process".into(),
            },
            true,
            0,
        )
        .await
    }
    async fn stop(
        &self,
        _acknowledgement: vox::Rx<()>,
    ) -> Result<super::runtime_status::StopReport, ServiceError> {
        Err(ServiceError::new(
            ServiceErrorKind::InvalidRequest,
            "stop requires a running serve endpoint",
        ))
    }
    async fn memory(&self) -> Result<ResidentMemoryReport, ServiceError> {
        TeamyLlmService::memory_report(self).await
    }
    async fn health(&self) -> ServiceHealth {
        TeamyLlmService::health(self)
    }

    async fn list_models(&self) -> Result<Vec<ModelStatus>, ServiceError> {
        TeamyLlmService::list_models(self)
    }

    async fn default_model(&self) -> Result<ModelDefaultInfo, ServiceError> {
        TeamyLlmService::default_model(self)
    }
    async fn inspect_model(&self, selector: ModelSelector) -> Result<ModelReport, ServiceError> {
        TeamyLlmService::inspect_model(self, selector)
    }

    async fn prepare_model(
        &self,
        request: PrepareModelRequest,
        events: vox::Tx<PrepareEvent>,
    ) -> Result<PrepareModelResult, ServiceError> {
        TeamyLlmService::prepare_model(self, request, |event| {
            events.try_send(event).map_err(event_delivery_error)
        })
        .await
    }

    async fn generate(
        &self,
        request: GenerateRequest,
        events: vox::Tx<GenerateEvent>,
    ) -> Result<GenerateResult, ServiceError> {
        generate_over_vox(self.clone(), request, events, None, None, None).await
    }

    async fn generate_cancellable(
        &self,
        request: GenerateRequest,
        events: vox::Tx<GenerateEvent>,
        cancellation: vox::Rx<()>,
    ) -> Result<GenerateResult, ServiceError> {
        generate_over_vox(
            self.clone(),
            request,
            events,
            Some(cancellation),
            None,
            None,
        )
        .await
    }
    async fn generate_logged(
        &self,
        call: GenerateDaemonRequest,
        events: vox::Tx<GenerateEvent>,
        cancellation: vox::Rx<()>,
        logs: vox::Tx<RemoteLogEvent>,
    ) -> Result<GenerateResult, ServiceError> {
        let GenerateDaemonRequest {
            request,
            log_filter,
        } = call;
        with_request_logs(log_filter, logs, |span| {
            generate_over_vox(
                self.clone(),
                request,
                events,
                Some(cancellation),
                None,
                None,
            )
            .instrument(span)
        })
        .await
    }
    async fn decide(
        &self,
        call: DecideDaemonRequest,
        cancellation: vox::Rx<()>,
        logs: vox::Tx<RemoteLogEvent>,
    ) -> Result<DecideOutput, ServiceError> {
        let DecideDaemonRequest {
            config,
            request_json,
            log_filter,
        } = call;
        with_request_logs(log_filter, logs, |span| {
            decide_over_vox(self.clone(), config, request_json, cancellation, None, None)
                .instrument(span)
        })
        .await
    }
}

pub async fn serve_local(address: &str, service: TeamyLlmService) -> Result<(), vox::ServeError> {
    serve_local_with_cancellation(address, service, CancellationToken::new()).await
}

/// Stop accepting connections and cancel/drain active generation when requested.
/// Vox's high-level listener detaches accepted connections; dropping only that
/// listener does not stop their handlers. This dispatcher carries the server's
/// lifetime token across those connections and rejects generation after shutdown.
pub async fn serve_local_with_cancellation(
    address: &str,
    service: TeamyLlmService,
    shutdown: CancellationToken,
) -> Result<(), vox::ServeError> {
    serve_local_with_identity(
        address,
        service,
        shutdown,
        super::runtime_status::ServerIdentity {
            pid: std::process::id(),
            build: env!("CARGO_PKG_VERSION").into(),
            endpoint: address.into(),
        },
    )
    .await
}

pub async fn serve_local_with_identity(
    address: &str,
    service: TeamyLlmService,
    shutdown: CancellationToken,
    identity: super::runtime_status::ServerIdentity,
) -> Result<(), vox::ServeError> {
    let active = Arc::new(ActiveGenerations::default());
    let work_shutdown = CancellationToken::new();
    let listener_shutdown = CancellationToken::new();
    let _shutdown_on_drop = ServerShutdownOnDrop(work_shutdown.clone());
    if shutdown.is_cancelled() {
        return Ok(());
    }
    let dispatcher = TeamyLlmDispatcher::new(ServingTeamyLlm {
        service,
        shutdown: work_shutdown.clone(),
        listener_shutdown: listener_shutdown.clone(),
        identity,
        active: active.clone(),
    });
    let result = tokio::select! {
        result = vox::serve(address, dispatcher).run() => result,
        _ = wait_shutdown(&shutdown) => Ok(()),
        _ = wait_shutdown(&listener_shutdown) => Ok(()),
    };
    work_shutdown.request_cancel("local inference server stopped");
    active.drain().await;
    result
}

#[derive(Clone)]
struct ServingTeamyLlm {
    service: TeamyLlmService,
    identity: super::runtime_status::ServerIdentity,
    listener_shutdown: CancellationToken,
    shutdown: CancellationToken,
    active: Arc<ActiveGenerations>,
}

impl TeamyLlm for ServingTeamyLlm {
    async fn video(
        &self,
        inputs: vox::Rx<VideoDaemonRequest>,
        events: vox::Tx<VideoEvent>,
        cancellation: vox::Rx<()>,
        logs: vox::Tx<RemoteLogEvent>,
    ) -> Result<VideoResult, ServiceError> {
        let active = self.active.begin(&self.shutdown)?;
        video_over_vox(
            self.service.clone(),
            inputs,
            events,
            cancellation,
            logs,
            Some(self.shutdown.clone()),
            Some(active),
        )
        .await
    }
    async fn conversation_version(&self) -> u32 {
        1
    }
    async fn status(&self) -> Result<super::runtime_status::RuntimeStatus, ServiceError> {
        self.service
            .runtime_status(
                self.identity.clone(),
                !self.shutdown.is_cancelled(),
                self.active.count.load(Ordering::SeqCst),
            )
            .await
    }
    async fn stop(
        &self,
        mut acknowledgement: vox::Rx<()>,
    ) -> Result<super::runtime_status::StopReport, ServiceError> {
        let outstanding_calls_on_request = self.active.count.load(Ordering::SeqCst);
        self.shutdown
            .request_cancel("stop requested over local IPC");
        let mut shutdown_on_abort = StopListenerOnDrop(Some(self.listener_shutdown.clone()));
        self.active.drain().await;
        let listener = self.listener_shutdown.clone();
        tokio::spawn(async move {
            let _ = tokio::time::timeout(Duration::from_secs(2), acknowledgement.recv()).await;
            listener.request_cancel("acknowledged graceful stop");
        });
        shutdown_on_abort.0.take();
        Ok(super::runtime_status::StopReport {
            pid: self.identity.pid,
            outstanding_calls_on_request,
            drained: true,
            shutdown_requested: true,
        })
    }
    async fn memory(&self) -> Result<ResidentMemoryReport, ServiceError> {
        self.service.memory_report().await
    }
    async fn health(&self) -> ServiceHealth {
        let mut health = self.service.health();
        health.ready &= !self.shutdown.is_cancelled();
        health
    }

    async fn list_models(&self) -> Result<Vec<ModelStatus>, ServiceError> {
        self.service.list_models()
    }

    async fn default_model(&self) -> Result<ModelDefaultInfo, ServiceError> {
        self.service.default_model()
    }
    async fn inspect_model(&self, selector: ModelSelector) -> Result<ModelReport, ServiceError> {
        self.service.inspect_model(selector)
    }

    async fn prepare_model(
        &self,
        request: PrepareModelRequest,
        events: vox::Tx<PrepareEvent>,
    ) -> Result<PrepareModelResult, ServiceError> {
        let _active = self.active.begin(&self.shutdown)?;
        TeamyLlm::prepare_model(&self.service, request, events).await
    }

    async fn generate(
        &self,
        request: GenerateRequest,
        events: vox::Tx<GenerateEvent>,
    ) -> Result<GenerateResult, ServiceError> {
        let active = self.active.begin(&self.shutdown)?;
        generate_over_vox(
            self.service.clone(),
            request,
            events,
            None,
            Some(self.shutdown.clone()),
            Some(active),
        )
        .await
    }

    async fn generate_cancellable(
        &self,
        request: GenerateRequest,
        events: vox::Tx<GenerateEvent>,
        cancellation: vox::Rx<()>,
    ) -> Result<GenerateResult, ServiceError> {
        let active = self.active.begin(&self.shutdown)?;
        generate_over_vox(
            self.service.clone(),
            request,
            events,
            Some(cancellation),
            Some(self.shutdown.clone()),
            Some(active),
        )
        .await
    }
    async fn generate_logged(
        &self,
        call: GenerateDaemonRequest,
        events: vox::Tx<GenerateEvent>,
        cancellation: vox::Rx<()>,
        logs: vox::Tx<RemoteLogEvent>,
    ) -> Result<GenerateResult, ServiceError> {
        let GenerateDaemonRequest {
            request,
            log_filter,
        } = call;
        let active = self.active.begin(&self.shutdown)?;
        with_request_logs(log_filter, logs, |span| {
            generate_over_vox(
                self.service.clone(),
                request,
                events,
                Some(cancellation),
                Some(self.shutdown.clone()),
                Some(active),
            )
            .instrument(span)
        })
        .await
    }
    async fn decide(
        &self,
        call: DecideDaemonRequest,
        cancellation: vox::Rx<()>,
        logs: vox::Tx<RemoteLogEvent>,
    ) -> Result<DecideOutput, ServiceError> {
        let DecideDaemonRequest {
            config,
            request_json,
            log_filter,
        } = call;
        let active = self.active.begin(&self.shutdown)?;
        with_request_logs(log_filter, logs, |span| {
            decide_over_vox(
                self.service.clone(),
                config,
                request_json,
                cancellation,
                Some(self.shutdown.clone()),
                Some(active),
            )
            .instrument(span)
        })
        .await
    }
}

#[derive(Default)]
struct ActiveGenerations {
    count: AtomicUsize,
    changed: Notify,
}

impl ActiveGenerations {
    fn begin(
        self: &Arc<Self>,
        shutdown: &CancellationToken,
    ) -> Result<ActiveGeneration, ServiceError> {
        server_accepts_work(shutdown)?;
        self.count.fetch_add(1, Ordering::SeqCst);
        let active = ActiveGeneration(self.clone());
        // If shutdown raced registration, release the count and refuse the job.
        server_accepts_work(shutdown)?;
        Ok(active)
    }

    async fn drain(&self) {
        loop {
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.count.load(Ordering::SeqCst) == 0 {
                return;
            }
            notified.await;
        }
    }
}

struct ActiveGeneration(Arc<ActiveGenerations>);

impl Drop for ActiveGeneration {
    fn drop(&mut self) {
        self.0.count.fetch_sub(1, Ordering::SeqCst);
        self.0.changed.notify_waiters();
    }
}

struct StopListenerOnDrop(Option<CancellationToken>);
impl Drop for StopListenerOnDrop {
    fn drop(&mut self) {
        if let Some(token) = &self.0 {
            token.request_cancel("stop client disconnected while draining");
        }
    }
}

struct ServerShutdownOnDrop(CancellationToken);

impl Drop for ServerShutdownOnDrop {
    fn drop(&mut self) {
        self.0
            .request_cancel("local inference server future dropped");
    }
}

fn server_accepts_work(shutdown: &CancellationToken) -> Result<(), ServiceError> {
    if shutdown.is_cancelled() {
        return Err(ServiceError::new(
            ServiceErrorKind::Cancelled,
            "local inference server is shutting down",
        ));
    }
    Ok(())
}

async fn wait_shutdown(shutdown: &CancellationToken) {
    while !shutdown.is_cancelled() {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

async fn generate_over_vox(
    service: TeamyLlmService,
    request: GenerateRequest,
    events: vox::Tx<GenerateEvent>,
    cancellation: Option<vox::Rx<()>>,
    shutdown: Option<CancellationToken>,
    active: Option<ActiveGeneration>,
) -> Result<GenerateResult, ServiceError> {
    let result = run_generation_job(
        move |token, sender| {
            // The count follows the blocking job, including when Vox aborts the
            // async handler and the blocking job has to finish cooperatively.
            let _active = active;
            service.generate_with_cancellation(request, Some(token), &mut |event| {
                sender.blocking_send(event).map_err(event_delivery_error)
            })
        },
        |event| events.send(event),
        cancelled_for_call(cancellation, shutdown),
    )
    .await;
    // All event sends finish before this close, which precedes the RPC result.
    // A client must still drain its receiver: delivery into Vox is not receipt
    // by the client, and channel/result messages may arrive in either poll order.
    if let Err(error) = events.close(Default::default()).await
        && result.is_ok()
    {
        return Err(event_delivery_error(error));
    }
    result
}

async fn cancelled_for_call(
    mut cancellation: Option<vox::Rx<()>>,
    shutdown: Option<CancellationToken>,
) -> String {
    let client_cancelled = async {
        let Some(receiver) = cancellation.as_mut() else {
            return std::future::pending::<String>().await;
        };
        match receiver.recv().await {
            Ok(Some(_)) => "client requested generation cancellation".into(),
            Ok(None) => "client closed the generation cancellation channel".into(),
            Err(error) => format!("generation cancellation channel disconnected: {error}"),
        }
    };
    let server_shutdown = async {
        let Some(shutdown) = shutdown.as_ref() else {
            return std::future::pending::<String>().await;
        };
        wait_shutdown(shutdown).await;
        "local inference server is shutting down".into()
    };
    tokio::select! {
        reason = client_cancelled => reason,
        reason = server_shutdown => reason,
    }
}

/// Bridge a finite blocking generation job to an async, credit-aware consumer.
/// The injectable boundaries keep cancellation/backpressure tests model-free.
async fn run_generation_job<Generate, SendEvent, SendFuture, Cancelled>(
    generate: Generate,
    mut send_event: SendEvent,
    cancelled: Cancelled,
) -> Result<GenerateResult, ServiceError>
where
    Generate: FnOnce(
            CancellationToken,
            mpsc::Sender<GenerateEvent>,
        ) -> Result<GenerateResult, ServiceError>
        + Send
        + 'static,
    SendEvent: FnMut(GenerateEvent) -> SendFuture,
    SendFuture: Future<Output = Result<(), vox::TxError>>,
    Cancelled: Future<Output = String>,
{
    let token = CancellationToken::new();
    let mut guard = CancelOnDrop {
        token: token.clone(),
        armed: true,
    };
    let (sender, mut receiver) = mpsc::channel(EVENT_BRIDGE_CAPACITY);
    let job_token = token.clone();
    let dispatch = tracing::dispatcher::get_default(Clone::clone);
    let span = tracing::Span::current();
    let job = tokio::task::spawn_blocking(move || {
        tracing::dispatcher::with_default(&dispatch, || {
            span.in_scope(|| generate(job_token, sender))
        })
    });
    let delivery = async {
        while let Some(event) = receiver.recv().await {
            send_event(event).await.map_err(event_delivery_error)?;
        }
        Ok::<(), ServiceError>(())
    };
    let delivery_result = tokio::select! {
        reason = cancelled => {
            token.request_cancel(&reason);
            Err(ServiceError::new(ServiceErrorKind::Cancelled, reason))
        }
        result = delivery => result,
    };
    if delivery_result.is_err() {
        token.request_cancel("generation event consumer stopped");
        // Release a producer waiting in blocking_send; cancellation must not
        // depend on a full event queue or additional channel credit.
        receiver.close();
    }
    // A running native kernel is cooperative, not preemptible. Await this job
    // before acknowledging an explicitly cancelled call. If Vox aborts the
    // whole handler, the guard and receiver drop still signal/unstick the job.
    let result = job.await.map_err(|error| {
        ServiceError::new(
            ServiceErrorKind::Internal,
            format!("resident generation job failed: {error}"),
        )
    })?;
    guard.armed = false;
    delivery_result?;
    result
}

/// No diagnostic send can stall native work. Work closes capture before the
/// receiver drains, and delivery/close each have a finite credit timeout.
async fn with_request_logs<T, Work, WorkFuture>(
    filter: String,
    logs: vox::Tx<RemoteLogEvent>,
    work: Work,
) -> Result<T, ServiceError>
where
    Work: FnOnce(tracing::Span) -> WorkFuture,
    WorkFuture: Future<Output = Result<T, ServiceError>>,
{
    let (capture, mut receiver) = RequestLogCapture::start_server(&filter).map_err(|error| {
        ServiceError::new(
            ServiceErrorKind::InvalidRequest,
            format!("invalid daemon log filter: {error}"),
        )
    })?;
    let (summary_tx, summary_rx) = oneshot::channel();
    let span = capture.span();
    let work = async move {
        let result = work(span).await;
        let _sent = summary_tx.send(capture.finish());
        result
    };
    let forward = async {
        while let Some(event) = receiver.recv().await {
            tokio::time::timeout(Duration::from_secs(2), logs.send(event))
                .await
                .map_err(|_| "daemon diagnostic delivery credit timed out".to_owned())?
                .map_err(|error| error.to_string())?;
        }
        if let Ok(Some(summary)) = summary_rx.await {
            tokio::time::timeout(Duration::from_secs(2), logs.send(summary))
                .await
                .map_err(|_| "daemon diagnostic summary credit timed out".to_owned())?
                .map_err(|error| error.to_string())?;
        }
        Ok::<(), String>(())
    };
    let (result, forwarded) = tokio::join!(work, forward);
    if let Err(error) = forwarded {
        tracing::debug!(%error, "daemon diagnostics stopped; numerical completion preserved");
    }
    let _closed =
        tokio::time::timeout(Duration::from_secs(2), logs.close(Default::default())).await;
    result
}

// Facet's pinned argument tuple supports four entries. Keep independent
// control and log channels, carrying Start before observations on the input.
async fn video_over_vox(
    service: TeamyLlmService,
    mut inputs: vox::Rx<VideoDaemonRequest>,
    events: vox::Tx<VideoEvent>,
    cancellation: vox::Rx<()>,
    logs: vox::Tx<RemoteLogEvent>,
    shutdown: Option<CancellationToken>,
    active: Option<ActiveGeneration>,
) -> Result<VideoResult, ServiceError> {
    let cancelled = cancelled_for_call(Some(cancellation), shutdown);
    tokio::pin!(cancelled);
    let first = tokio::select! {
        value = VideoDaemonRequest::receive(&mut inputs) => value?,
        reason = &mut cancelled => return Err(ServiceError::new(ServiceErrorKind::Cancelled, reason)),
    };
    let Some(VideoDaemonRequest::Start { config, log_filter }) = first else {
        return Err(ServiceError::new(
            ServiceErrorKind::InvalidRequest,
            "video session requires Start before observations",
        ));
    };
    with_request_logs(log_filter, logs, |span| {
        run_cancellable_job(
            move |token| {
                service.run_video(
                    config,
                    VideoSource::Daemon(inputs),
                    VideoSink::Daemon(events),
                    token,
                )
            },
            cancelled,
            active,
        )
        .instrument(span)
    })
    .await
}

async fn decide_over_vox(
    service: TeamyLlmService,
    config: DecisionConfig,
    request: String,
    cancellation: vox::Rx<()>,
    shutdown: Option<CancellationToken>,
    active: Option<ActiveGeneration>,
) -> Result<DecideOutput, ServiceError> {
    let runtime = tokio::runtime::Handle::current();
    run_cancellable_job(
        move |token| runtime.block_on(service.decide_json(config, request, token)),
        cancelled_for_call(Some(cancellation), shutdown),
        active,
    )
    .await
}

/// Retain a completion lease until a cooperative daemon job finishes,
/// including when its async RPC handler has been aborted or disconnected.
async fn run_cancellable_job<T, Work, Cancelled>(
    work: Work,
    cancelled: Cancelled,
    active: Option<ActiveGeneration>,
) -> Result<T, ServiceError>
where
    T: Send + 'static,
    Work: FnOnce(CancellationToken) -> Result<T, ServiceError> + Send + 'static,
    Cancelled: Future<Output = String>,
{
    let token = CancellationToken::new();
    let mut guard = CancelOnDrop {
        token: token.clone(),
        armed: true,
    };
    let job_token = token.clone();
    let dispatch = tracing::dispatcher::get_default(Clone::clone);
    let span = tracing::Span::current();
    let mut job = tokio::task::spawn_blocking(move || {
        let _active = active;
        tracing::dispatcher::with_default(&dispatch, || span.in_scope(|| work(job_token)))
    });
    let reply = tokio::select! {
        result = &mut job => result,
        reason = cancelled => {
            token.request_cancel(&reason);
            let finished = job.await;
            guard.armed = false;
            // Cancellation can still leave an owned video worker on the GPU.
            // Preserve this operator action even when the cancel signal won.
            match finished {
                Ok(Err(error)) if VideoBackendFailure::Cleanup.matches(&error) => return Err(error),
                Err(error) => tracing::error!(%error, "daemon job failed during cancellation"),
                _ => {}
            }
            return Err(ServiceError::new(ServiceErrorKind::Cancelled, reason));
        }
    };
    guard.armed = false;
    reply.map_err(|error| {
        ServiceError::new(
            ServiceErrorKind::Internal,
            format!("daemon worker failed: {error}"),
        )
    })?
}

struct CancelOnDrop {
    token: CancellationToken,
    armed: bool,
}
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.token
                .request_cancel("generation RPC handler disconnected");
        }
    }
}

fn event_delivery_error(error: impl std::fmt::Display) -> ServiceError {
    ServiceError::new(
        ServiceErrorKind::Cancelled,
        format!("generation event delivery stopped: {error}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::time::Duration;

    fn result() -> GenerateResult {
        GenerateResult {
            rendered_prompt: "fixture".into(),
            generated_token_ids: Vec::new(),
            generated_text: "fixture answer".into(),
        }
    }
    fn event(token_id: usize) -> GenerateEvent {
        GenerateEvent::Token {
            token_id,
            text: "fixture".into(),
        }
    }
    fn cancelled(token: &CancellationToken) -> Result<(), ServiceError> {
        crate::bail_if_cancelled(token).map_err(event_delivery_error)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn more_than_initial_vox_credit_streams_in_order_without_blocking_driver() {
        let observed = Arc::new(Mutex::new(Vec::new()));
        let capture = observed.clone();
        let returned = tokio::time::timeout(
            Duration::from_secs(2),
            run_generation_job(
                |_, sender| {
                    for token_id in 0..64 {
                        sender
                            .blocking_send(event(token_id))
                            .map_err(event_delivery_error)?;
                    }
                    Ok(result())
                },
                move |event| {
                    let capture = capture.clone();
                    async move {
                        tokio::task::yield_now().await;
                        let GenerateEvent::Token { token_id, .. } = event else {
                            panic!("fixture token")
                        };
                        capture.lock().unwrap().push(token_id);
                        Ok(())
                    }
                },
                std::future::pending(),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(returned, result());
        assert_eq!(*observed.lock().unwrap(), (0..64).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn cancellation_releases_a_producer_behind_a_full_event_queue() {
        let produced = Arc::new(AtomicUsize::new(0));
        let producer = produced.clone();
        let error = tokio::time::timeout(
            Duration::from_secs(2),
            run_generation_job(
                move |token, sender| {
                    for token_id in 0..1000 {
                        cancelled(&token)?;
                        sender
                            .blocking_send(event(token_id))
                            .map_err(event_delivery_error)?;
                        producer.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(result())
                },
                |_| std::future::pending::<Result<(), vox::TxError>>(),
                async {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    "fixture cancellation".into()
                },
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert_eq!(error.kind, ServiceErrorKind::Cancelled);
        assert!(produced.load(Ordering::SeqCst) <= EVENT_BRIDGE_CAPACITY + 1);
    }

    #[tokio::test]
    async fn event_delivery_failure_cancels_and_joins_the_job() {
        let finished = Arc::new(AtomicBool::new(false));
        let job_finished = finished.clone();
        let error = tokio::time::timeout(
            Duration::from_secs(2),
            run_generation_job(
                move |token, sender| {
                    sender
                        .blocking_send(event(0))
                        .map_err(event_delivery_error)?;
                    while !token.is_cancelled() {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    job_finished.store(true, Ordering::SeqCst);
                    cancelled(&token)?;
                    Ok(result())
                },
                |_| std::future::ready(Err(vox::TxError::Unbound)),
                std::future::pending(),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert_eq!(error.kind, ServiceErrorKind::Cancelled);
        assert!(finished.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn dropping_the_rpc_handler_cancels_its_detached_blocking_job() {
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (finished_tx, finished_rx) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(run_generation_job(
            move |token, _sender| {
                started_tx.send(()).unwrap();
                while !token.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                finished_tx.send(()).unwrap();
                cancelled(&token)?;
                Ok(result())
            },
            |_| std::future::ready(Ok(())),
            std::future::pending(),
        ));
        tokio::time::timeout(Duration::from_secs(2), started_rx)
            .await
            .unwrap()
            .unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        tokio::time::timeout(Duration::from_secs(2), finished_rx)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn backend_failure_keeps_its_domain_error_kind() {
        let error = run_generation_job(
            |_, _| {
                Err(ServiceError::new(
                    ServiceErrorKind::InvalidRequest,
                    "fixture invalid prompt",
                ))
            },
            |_| std::future::ready(Ok(())),
            std::future::pending(),
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind, ServiceErrorKind::InvalidRequest);
        assert_eq!(error.message, "fixture invalid prompt");
    }

    #[tokio::test]
    async fn server_shutdown_cancels_a_job_without_client_cancellation() {
        let shutdown = CancellationToken::new();
        let signal = shutdown.clone();
        let error = tokio::time::timeout(Duration::from_secs(2), async move {
            tokio::join!(
                run_generation_job(
                    |token, _sender| {
                        while !token.is_cancelled() {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        cancelled(&token)?;
                        Ok(result())
                    },
                    |_| std::future::ready(Ok(())),
                    cancelled_for_call(None, Some(shutdown)),
                ),
                async move {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    signal.request_cancel("fixture server stopped");
                }
            )
            .0
        })
        .await
        .unwrap()
        .unwrap_err();
        assert_eq!(error.kind, ServiceErrorKind::Cancelled);
        assert_eq!(error.message, "local inference server is shutting down");
    }

    #[tokio::test]
    async fn shutdown_drain_follows_blocking_job_after_handler_abort() {
        let active = Arc::new(ActiveGenerations::default());
        let registration = active.begin(&CancellationToken::new()).unwrap();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (permit_tx, permit_rx) = std::sync::mpsc::channel();
        let task = tokio::spawn(run_generation_job(
            move |token, _sender| {
                let _registration = registration;
                started_tx.send(()).unwrap();
                while !token.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                // Represent a kernel completing after cooperative cancellation.
                permit_rx.recv().unwrap();
                cancelled(&token)?;
                Ok(result())
            },
            |_| std::future::ready(Ok(())),
            std::future::pending(),
        ));
        tokio::time::timeout(Duration::from_secs(2), started_rx)
            .await
            .unwrap()
            .unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        let premature = tokio::time::timeout(Duration::from_millis(20), active.drain()).await;
        // Always release the blocking fixture, including on a failed assertion.
        permit_tx.send(()).unwrap();
        assert!(
            premature.is_err(),
            "shutdown returned before the native job finished"
        );
        tokio::time::timeout(Duration::from_secs(2), active.drain())
            .await
            .unwrap();
        assert_eq!(active.count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn decision_handler_abort_cancels_but_shutdown_waits_for_the_kernel() {
        let active = Arc::new(ActiveGenerations::default());
        let registration = active.begin(&CancellationToken::new()).unwrap();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (cancelled_tx, cancelled_rx) = tokio::sync::oneshot::channel();
        let (permit_tx, permit_rx) = std::sync::mpsc::channel();
        let task = tokio::spawn(run_cancellable_job(
            move |token| {
                started_tx.send(token.clone()).unwrap();
                while !token.is_cancelled() {
                    std::thread::sleep(Duration::from_millis(1));
                }
                let _observed = cancelled_tx.send(());
                // A running kernel cannot be preempted. Cancellation reaches
                // this worker, but its completion lease must survive the RPC.
                permit_rx.recv().unwrap();
                cancelled(&token)?;
                Ok(7_usize)
            },
            std::future::pending(),
            Some(registration),
        ));
        let cleanup_token = tokio::time::timeout(Duration::from_secs(2), started_rx)
            .await
            .unwrap()
            .unwrap();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        let cancellation_observed =
            tokio::time::timeout(Duration::from_secs(2), cancelled_rx).await;
        let premature = tokio::time::timeout(Duration::from_millis(20), active.drain()).await;
        // Release the simulated kernel before assertions, even on a regression.
        cleanup_token.request_cancel("decision fixture cleanup");
        permit_tx.send(()).unwrap();
        cancellation_observed.unwrap().unwrap();
        assert!(
            premature.is_err(),
            "shutdown returned before the decision kernel finished"
        );
        tokio::time::timeout(Duration::from_secs(2), active.drain())
            .await
            .unwrap();
        assert_eq!(active.count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn failed_video_teardown_survives_explicit_daemon_cancellation() {
        let outcome = run_cancellable_job(
            |token| {
                tokio::runtime::Handle::current().block_on(token.cancelled());
                Err::<VideoResult, _>(ServiceError::new(
                    ServiceErrorKind::BackendUnavailable,
                    VideoBackendFailure::Cleanup.message(),
                ))
            },
            std::future::ready("cancelled by test".to_string()),
            None,
        )
        .await;
        assert!(outcome.is_err_and(|e| VideoBackendFailure::Cleanup.matches(&e)));
    }

    #[tokio::test]
    async fn decision_explicit_cancellation_waits_for_numerical_completion() {
        let completed = Arc::new(AtomicBool::new(false));
        let observed = completed.clone();
        let error = run_cancellable_job(
            move |token| {
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while !token.is_cancelled() && std::time::Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(1));
                }
                // Model cooperative completion after an already running kernel.
                std::thread::sleep(Duration::from_millis(10));
                observed.store(true, Ordering::SeqCst);
                cancelled(&token)?;
                Ok(7_usize)
            },
            async {
                tokio::time::sleep(Duration::from_millis(10)).await;
                "decision fixture cancelled".into()
            },
            None,
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind, ServiceErrorKind::Cancelled);
        assert_eq!(error.message, "decision fixture cancelled");
        assert!(completed.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn decision_failure_preserves_its_domain_error_kind() {
        let error = run_cancellable_job::<usize, _, _>(
            |_| {
                Err(ServiceError::new(
                    ServiceErrorKind::InvalidRequest,
                    "invalid decision fixture",
                ))
            },
            std::future::pending(),
            None,
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind, ServiceErrorKind::InvalidRequest);
        assert_eq!(error.message, "invalid decision fixture");
    }

    #[test]
    fn shutdown_rejects_new_generation_without_registering_work() {
        let active = Arc::new(ActiveGenerations::default());
        let shutdown = CancellationToken::new();
        shutdown.request_cancel("fixture stopped");
        let error = active.begin(&shutdown).err().unwrap();
        assert_eq!(error.kind, ServiceErrorKind::Cancelled);
        assert_eq!(active.count.load(Ordering::SeqCst), 0);
    }
}

#[cfg(test)]
mod stop_tests {
    use super::*;
    use teamy_llm_burn_qwen35::paths::{AppHome, CacheHome};
    fn server() -> ServingTeamyLlm {
        ServingTeamyLlm {
            service: TeamyLlmService::new(AppHome("unused".into()), CacheHome("unused".into())),
            shutdown: CancellationToken::new(),
            listener_shutdown: CancellationToken::new(),
            active: Arc::new(ActiveGenerations::default()),
            identity: super::super::runtime_status::ServerIdentity {
                pid: 42,
                build: "fixture".into(),
                endpoint: "fixture".into(),
            },
        }
    }
    #[tokio::test]
    async fn stop_refuses_new_work_and_waits_for_active_owner() {
        let server = server();
        let owner = server.active.begin(&server.shutdown).unwrap();
        let (_, rx) = vox::channel::<()>();
        let task_server = server.clone();
        let stop = tokio::spawn(async move { task_server.stop(rx).await });
        tokio::task::yield_now().await;
        assert!(server.shutdown.is_cancelled());
        assert!(server.active.begin(&server.shutdown).is_err());
        assert!(!stop.is_finished());
        drop(owner);
        let report = tokio::time::timeout(Duration::from_secs(2), stop)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(report.outstanding_calls_on_request, 1);
        assert_eq!(report.pid, 42);
        assert!(report.drained);
    }
    #[tokio::test]
    async fn disconnected_stop_client_still_closes_listener_after_owner_drains() {
        let server = server();
        let owner = server.active.begin(&server.shutdown).unwrap();
        let (_, rx) = vox::channel::<()>();
        let task_server = server.clone();
        let stop = tokio::spawn(async move { task_server.stop(rx).await });
        tokio::task::yield_now().await;
        stop.abort();
        let _ = stop.await;
        assert!(server.listener_shutdown.is_cancelled());
        drop(owner);
        server.active.drain().await;
    }
}
