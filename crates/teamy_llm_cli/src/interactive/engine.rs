//! Parent transport: bounded frames, one active request, captured child stderr.
use super::protocol::{MAX_FRAME_BYTES, WorkerAction, WorkerCommand, WorkerEvent, WorkerReply};
use eyre::{Result, WrapErr, bail, ensure};
use std::{process::Stdio, time::Duration};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, Command},
    sync::mpsc,
    task::JoinHandle,
};

pub(super) struct InteractiveEngine {
    child: Child,
    stdin: Option<ChildStdin>,
    replies: mpsc::Receiver<Result<WorkerReply>>,
    readers: Vec<JoinHandle<()>>,
    next_id: u64,
    active_id: Option<u64>,
    residency: WorkerResidency,
    daemon_address: Option<String>,
    cancellation: teamy_cancellation::CancellationToken,
}

/// Read one frame without allowing an unterminated line to grow indefinitely.
async fn bounded_line<R: AsyncRead + Unpin>(
    reader: &mut R,
    limit: usize,
) -> Result<Option<Vec<u8>>> {
    let mut bytes = Vec::with_capacity(1024);
    loop {
        let byte = reader.read_u8().await;
        match byte {
            Ok(b'\n') => return Ok(Some(bytes)),
            Ok(byte) => {
                ensure!(bytes.len() < limit, "worker frame exceeds {limit} bytes");
                bytes.push(byte);
            }
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                ensure!(bytes.is_empty(), "worker stream ended inside a frame");
                return Ok(None);
            }
            Err(error) => return Err(error.into()),
        }
    }
}

async fn read_worker_replies<R: AsyncRead + Unpin>(
    mut reader: R,
    sender: mpsc::Sender<Result<WorkerReply>>,
) {
    loop {
        let result = match bounded_line(&mut reader, MAX_FRAME_BYTES).await {
            Ok(Some(bytes)) => super::protocol::parse_reply(&bytes),
            // A complete stdout EOF closes this channel. During inference the
            // caller reports a missing reply; shutdown waits for the exit code.
            Ok(None) => break,
            Err(error) => Err(error),
        };
        let failed = result.is_err();
        if sender.send(result).await.is_err() || failed {
            break;
        }
    }
}

async fn wait_worker_exit<F>(
    exit: F,
    replies: &mut mpsc::Receiver<Result<WorkerReply>>,
    active_id: &mut Option<u64>,
) -> Result<std::process::ExitStatus>
where
    F: std::future::Future<Output = std::io::Result<std::process::ExitStatus>>,
{
    tokio::pin!(exit);
    let mut replies_open = true;
    loop {
        tokio::select! {
            status = &mut exit => return status.map_err(eyre::Report::from),
            received = replies.recv(), if replies_open => {
                match received {
                    Some(reply) => {
                        // Preserve source diagnostics queued before a cancelled
                        // terminal reply. Malformed frames still fail shutdown.
                        let _ = route_worker_reply(active_id, reply?)?;
                    }
                    None => replies_open = false,
                }
            }
        }
    }
}

impl InteractiveEngine {
    pub(super) async fn spawn(
        cancellation: teamy_cancellation::CancellationToken,
        daemon_address: Option<String>,
    ) -> Result<Self> {
        crate::bail_if_cancelled(&cancellation)?;
        let mut command = Command::new(std::env::current_exe()?);
        command
            .arg("--internal-interactive-worker")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        command.env_remove("TEAMY_LLM_WORKER_LOG_FILE");
        command.env_remove("TEAMY_LLM_WORKER_STOP_AFTER");
        command.env_remove("TEAMY_LLM_WORKER_DAEMON_ADDRESS");
        command.env(
            "TEAMY_LLM_WORKER_DAEMON_LOG_FILTER",
            crate::logging::effective_filter(),
        );
        if let Some(address) = daemon_address.as_deref() {
            crate::cli::serve::validate_local_address(address)?;
            command.env("TEAMY_LLM_WORKER_DAEMON_ADDRESS", address);
        }
        if let Some(filter) = crate::logging::worker_filter() {
            command.env("RUST_LOG", filter);
        }
        if let Some(spec) = crate::logging::worker_stop_after() {
            command.env("TEAMY_LLM_WORKER_STOP_AFTER", spec);
        }
        let mut child = command
            .spawn()
            .wrap_err("cannot start the resident inference worker")?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| eyre::eyre!("worker stdin unavailable"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| eyre::eyre!("worker stdout unavailable"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| eyre::eyre!("worker stderr unavailable"))?;
        let (sender, replies) = mpsc::channel(32);
        let reply_task = tokio::spawn(read_worker_replies(BufReader::new(stdout), sender));
        let log_task = tokio::spawn(async move {
            // Chunk long native lines instead of stopping the pipe drain. Model
            // output is protocol data; this pipe contains diagnostics only.
            let mut reader = BufReader::new(stderr);
            let mut buffer = Vec::with_capacity(16 * 1024);
            let mut chunk = [0_u8; 4096];
            let mut line_source = None;
            loop {
                match reader.read(&mut chunk).await {
                    Ok(0) => break,
                    Ok(count) => {
                        for byte in &chunk[..count] {
                            if (*byte == b'\n' || buffer.len() == 16 * 1024) && !buffer.is_empty() {
                                let line = String::from_utf8_lossy(&buffer);
                                let source = line_source
                                    .get_or_insert_with(|| worker_diagnostic_source(&line));
                                emit_worker_diagnostic(&line, source);
                                buffer.clear();
                            }
                            if *byte == b'\n' {
                                line_source = None;
                            } else {
                                buffer.push(*byte);
                            }
                        }
                    }
                    Err(error) => {
                        tracing::error!(%error, "cannot drain worker diagnostics");
                        break;
                    }
                }
            }
            if !buffer.is_empty() {
                let line = String::from_utf8_lossy(&buffer);
                let source = line_source.unwrap_or_else(|| worker_diagnostic_source(&line));
                emit_worker_diagnostic(&line, &source);
            }
        });
        let mut engine = Self {
            child,
            stdin: Some(stdin),
            replies,
            readers: vec![reply_task, log_task],
            next_id: 1,
            active_id: None,
            residency: WorkerResidency::default(),
            daemon_address,
            cancellation: cancellation.clone(),
        };
        let ready = tokio::select! {
            _ = super::wait_cancelled(&cancellation) => { crate::bail_if_cancelled(&cancellation)?; unreachable!("cancelled token") },
            ready = tokio::time::timeout(Duration::from_secs(30), engine.next_event()) => ready.wrap_err("worker startup timed out")??,
        };
        if ready.id == 0
            && let WorkerEvent::StartupFailed { kind } = ready.event
        {
            return Err(kind.into());
        }
        ensure!(
            ready.id == 0 && matches!(ready.event, WorkerEvent::Ready),
            "worker did not send its ready handshake"
        );
        Ok(engine)
    }

    async fn send(&mut self, command: WorkerCommand) -> Result<()> {
        let frame = super::protocol::encode_command(&command)?;
        let inference = matches!(
            command.command,
            WorkerAction::Prompt { .. } | WorkerAction::Decide { .. }
        );
        let cancellation = self.cancellation.clone();
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| eyre::eyre!("worker is shut down"))?;
        let write = async {
            stdin.write_all(&frame).await?;
            stdin.flush().await?;
            Ok::<(), eyre::Report>(())
        };
        tokio::select! {
            _ = super::wait_cancelled(&cancellation), if inference => { crate::bail_if_cancelled(&cancellation)?; unreachable!("cancelled token") },
            result = tokio::time::timeout(Duration::from_secs(5), write) => result.wrap_err("worker input write timed out")?,
        }
    }

    pub(super) async fn submit(&mut self, command: WorkerAction) -> Result<u64> {
        crate::bail_if_cancelled(&self.cancellation)?;
        ensure!(
            self.active_id.is_none(),
            "an inference request is already active"
        );
        ensure!(
            matches!(
                command,
                WorkerAction::Prompt { .. } | WorkerAction::Decide { .. }
            ),
            "submit expects a prompt or decision"
        );
        let mode = if matches!(command, WorkerAction::Prompt { .. }) {
            "prompt"
        } else {
            "decide"
        };
        let managed_qwen = uses_managed_qwen(&command);
        if self
            .residency
            .should_restart(self.daemon_address.as_deref(), mode, managed_qwen)
        {
            // Burn/CubeCL's device registry can retain allocator pools after
            // tensors drop; memory_cleanup explicitly gives no release guarantee.
            // Exit before changing backends. Explicit managed Qwen requests share
            // one language service, so their mode changes can keep its weights.
            let next_id = self.next_id;
            self.shutdown().await?;
            let mut replacement = Self::spawn(self.cancellation.clone(), None).await?;
            replacement.next_id = next_id;
            *self = replacement;
            tracing::debug!(mode, "restarted inference worker after mode change");
        }
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| eyre::eyre!("request IDs exhausted"))?;
        self.send(WorkerCommand {
            version: 1,
            id,
            command,
        })
        .await?;
        self.active_id = Some(id);
        self.residency.record_submission(mode, managed_qwen);
        Ok(id)
    }

    pub(super) async fn cancel(&mut self, request_id: u64) -> Result<()> {
        ensure!(
            self.active_id == Some(request_id),
            "cancellation does not match the active request"
        );
        self.send(WorkerCommand {
            version: 1,
            id: 0,
            command: WorkerAction::Cancel { request_id },
        })
        .await
    }

    pub(super) async fn next_event(&mut self) -> Result<WorkerReply> {
        loop {
            let reply = self
                .replies
                .recv()
                .await
                .ok_or_else(|| eyre::eyre!("worker reply channel closed"))??;
            if let Some(reply) = route_worker_reply(&mut self.active_id, reply)? {
                return Ok(reply);
            }
        }
    }

    pub(super) async fn shutdown(&mut self) -> Result<()> {
        if self.stdin.is_none() {
            return Ok(());
        }
        let send_result = self
            .send(WorkerCommand {
                version: 1,
                id: 0,
                command: WorkerAction::Shutdown,
            })
            .await;
        self.stdin.take();
        // Continue draining replies while waiting: the bounded token channel
        // must not hold the child alive during cooperative shutdown.
        let wait_result = tokio::time::timeout(
            Duration::from_secs(15),
            wait_worker_exit(self.child.wait(), &mut self.replies, &mut self.active_id),
        )
        .await;
        let outcome = match wait_result {
            Ok(Ok(status)) if status.success() => send_result,
            Ok(Ok(status)) => Err(eyre::eyre!("worker exited with {status}")),
            Ok(Err(error)) => Err(error),
            Err(_) => {
                self.child.kill().await?;
                bail!(
                    "worker did not finish cooperative shutdown within 15 seconds; terminated the owned child"
                );
            }
        };
        // Child exit can win the select while the bounded reply queue remains
        // full. Close its receiver before joining the producer, so a pending
        // send cannot deadlock cleanup after the timeout has ended.
        let reader_error = join_output_readers(&mut self.replies, &mut self.readers)
            .await
            .err();
        match (outcome, reader_error) {
            (Err(error), Some(cleanup)) => {
                Err(error.wrap_err(format!("worker reader cleanup also failed: {cleanup:#}")))
            }
            (Err(error), None) => Err(error),
            (Ok(()), Some(error)) => Err(error),
            (Ok(()), None) => Ok(()),
        }
    }
}

/// Consume typed source diagnostics before they reach either interactive view.
/// The worker action ID gates delivery; the daemon's own ID remains untouched.
fn route_worker_reply(
    active_id: &mut Option<u64>,
    reply: WorkerReply,
) -> Result<Option<WorkerReply>> {
    ensure!(
        reply.version == 1,
        "unsupported worker reply version {}",
        reply.version
    );
    if matches!(
        reply.event,
        WorkerEvent::Ready | WorkerEvent::StartupFailed { .. }
    ) {
        ensure!(reply.id == 0, "invalid worker handshake ID");
    } else {
        ensure!(
            *active_id == Some(reply.id),
            "unexpected worker reply ID {}",
            reply.id
        );
        if let WorkerEvent::DaemonLog { event } = &reply.event {
            crate::remote_logging::replay(event)?;
            return Ok(None);
        }
        if matches!(
            reply.event,
            WorkerEvent::Completed { .. } | WorkerEvent::Failed { .. }
        ) {
            *active_id = None;
        }
    }
    Ok(Some(reply))
}

struct WorkerResidency {
    mode: Option<&'static str>,
    managed_qwen_only: bool,
}

impl Default for WorkerResidency {
    fn default() -> Self {
        Self {
            mode: None,
            managed_qwen_only: true,
        }
    }
}

impl WorkerResidency {
    fn should_restart(&self, daemon_address: Option<&str>, mode: &str, managed_qwen: bool) -> bool {
        daemon_address.is_none()
            && self.mode.is_some_and(|previous| previous != mode)
            && !(self.managed_qwen_only && managed_qwen)
    }

    fn record_submission(&mut self, mode: &'static str, managed_qwen: bool) {
        self.mode = Some(mode);
        // An earlier request in the same mode may have cached another backend.
        // Only a fresh owned process restores the managed-Qwen-only guarantee.
        self.managed_qwen_only &= managed_qwen;
    }
}

fn uses_managed_qwen(action: &WorkerAction) -> bool {
    let (model, model_dir) = match action {
        WorkerAction::Prompt { request } => (
            request.selector.model.as_deref(),
            request.selector.model_dir.as_deref(),
        ),
        WorkerAction::Decide { config, .. }
            if config.provider != crate::cli::decide::DecisionProvider::Onnx =>
        {
            (config.model.as_deref(), config.model_dir.as_deref())
        }
        _ => return false,
    };
    model_dir.is_none()
        && model.is_some_and(|model| {
            model
                .trim()
                .eq_ignore_ascii_case(teamy_llm_service::ORCA_MODEL_NAME)
        })
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum WorkerDiagnosticSource {
    Tracing {
        level: tracing::Level,
        span_close: bool,
        target: Option<String>,
    },
    Native,
}

fn worker_diagnostic_source(line: &str) -> WorkerDiagnosticSource {
    // The owned child's ANSI-free tracing formatter emits RFC3339 then level.
    // Only that shape bypasses filtering again at a different parent target.
    // Arbitrary native/bootstrap stderr still uses the ordinary output filter.
    let (line, span_close) = line
        .strip_prefix(crate::logging::WORKER_SPAN_CLOSE_PREFIX)
        .map_or((line, false), |line| (line, true));
    let (line, declared_target) =
        if let Some(declared) = line.strip_prefix(crate::logging::WORKER_TARGET_PREFIX) {
            let Some((target, line)) = declared.split_once(' ') else {
                return WorkerDiagnosticSource::Native;
            };
            if !valid_worker_target(target) {
                return WorkerDiagnosticSource::Native;
            }
            (line, Some(target.to_owned()))
        } else {
            (line, None)
        };
    let mut words = line.split_whitespace();
    let Some(timestamp) = words.next() else {
        return WorkerDiagnosticSource::Native;
    };
    if humantime::parse_rfc3339(timestamp).is_err() {
        return WorkerDiagnosticSource::Native;
    }
    let level = match words.next() {
        Some("TRACE") => tracing::Level::TRACE,
        Some("DEBUG") => tracing::Level::DEBUG,
        Some("INFO") => tracing::Level::INFO,
        Some("WARN") => tracing::Level::WARN,
        Some("ERROR") => tracing::Level::ERROR,
        _ => return WorkerDiagnosticSource::Native,
    };
    let target = declared_target.or_else(|| {
        let token = words.next()?.strip_suffix(':')?;
        // Preserve older simple records, but do not guess at Full's scoped
        // form: its next target-looking token belongs to source metadata.
        if words.next().is_some_and(|next| next.ends_with(':')) {
            return None;
        }
        valid_worker_target(token).then(|| token.to_owned())
    });
    WorkerDiagnosticSource::Tracing {
        level,
        span_close,
        target,
    }
}

fn valid_worker_target(target: &str) -> bool {
    !target.is_empty()
        && target.len() <= 512
        && target
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == ':')
}

fn emit_worker_diagnostic(line: &str, source: &WorkerDiagnosticSource) {
    let WorkerDiagnosticSource::Tracing {
        level,
        span_close,
        target,
    } = source
    else {
        tracing::info!(target: "teamy_llm::worker", worker_log = line, "worker diagnostic");
        return;
    };
    let line = if *span_close {
        line.strip_prefix(crate::logging::WORKER_SPAN_CLOSE_PREFIX)
            .unwrap_or(line)
    } else {
        line
    };
    let line = if let Some(declared) = line.strip_prefix(crate::logging::WORKER_TARGET_PREFIX) {
        declared.split_once(' ').map_or(line, |(_, line)| line)
    } else {
        line
    };
    let worker_target = target.as_deref();
    match *level {
        tracing::Level::TRACE => {
            tracing::trace!(target: crate::logging::SOURCE_FILTERED_WORKER_TARGET, worker_log = line, worker_span_close = *span_close, worker_target, "worker diagnostic")
        }
        tracing::Level::DEBUG => {
            tracing::debug!(target: crate::logging::SOURCE_FILTERED_WORKER_TARGET, worker_log = line, worker_span_close = *span_close, worker_target, "worker diagnostic")
        }
        tracing::Level::INFO => {
            tracing::info!(target: crate::logging::SOURCE_FILTERED_WORKER_TARGET, worker_log = line, worker_span_close = *span_close, worker_target, "worker diagnostic")
        }
        tracing::Level::WARN => {
            tracing::warn!(target: crate::logging::SOURCE_FILTERED_WORKER_TARGET, worker_log = line, worker_span_close = *span_close, worker_target, "worker diagnostic")
        }
        tracing::Level::ERROR => {
            tracing::error!(target: crate::logging::SOURCE_FILTERED_WORKER_TARGET, worker_log = line, worker_span_close = *span_close, worker_target, "worker diagnostic")
        }
    }
}

async fn join_output_readers(
    replies: &mut mpsc::Receiver<Result<WorkerReply>>,
    readers: &mut Vec<JoinHandle<()>>,
) -> Result<()> {
    replies.close();
    let mut failure = None;
    for mut reader in readers.drain(..) {
        match tokio::time::timeout(Duration::from_secs(2), &mut reader).await {
            Ok(Err(error)) => {
                failure.get_or_insert_with(|| eyre::eyre!(error));
            }
            Ok(Ok(())) => {}
            Err(_) => {
                reader.abort();
                failure.get_or_insert_with(|| {
                    eyre::eyre!("worker output reader did not finish after process exit")
                });
            }
        }
    }
    failure.map_or(Ok(()), Err)
}

impl Drop for InteractiveEngine {
    fn drop(&mut self) {
        // kill_on_drop owns only this child; cancel reader tasks on exceptional
        // parent exit so no channel or stderr task outlives the session.
        for reader in &self.readers {
            reader.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_daemon_logs_preserve_source_identity_and_cannot_cross_worker_actions() {
        use std::sync::{Arc, Mutex};
        use teamy_llm_core::{RemoteLogEvent, RemoteLogKind, RemoteLogLevel};
        use tracing::field::{Field, Visit};
        use tracing_subscriber::{filter::FilterExt, prelude::*};

        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        struct Observed {
            source_target: String,
            daemon_request_id: u64,
        }
        impl Visit for Observed {
            fn record_str(&mut self, field: &Field, value: &str) {
                if field.name() == "daemon_target" {
                    self.source_target = value.into();
                }
            }
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                self.record_str(field, &format!("{value:?}"));
            }
            fn record_u64(&mut self, field: &Field, value: u64) {
                if field.name() == "daemon_request_id" {
                    self.daemon_request_id = value;
                }
            }
        }
        #[derive(Clone)]
        struct Capture(Arc<Mutex<Vec<Observed>>>);
        impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {
            fn on_event(
                &self,
                event: &tracing::Event<'_>,
                _: tracing_subscriber::layer::Context<'_, S>,
            ) {
                assert_eq!(
                    event.metadata().target(),
                    crate::remote_logging::REMOTE_LOG_TARGET
                );
                assert_eq!(*event.metadata().level(), tracing::Level::DEBUG);
                let mut observed = Observed::default();
                event.record(&mut observed);
                self.0.lock().unwrap().push(observed);
            }
        }
        let log_reply = WorkerReply {
            version: 1,
            id: 7,
            event: WorkerEvent::DaemonLog {
                event: RemoteLogEvent {
                    version: 1,
                    request_id: 93,
                    timestamp_unix_ms: 42,
                    level: RemoteLogLevel::Debug,
                    kind: RemoteLogKind::Event,
                    target: "teamy_llm_service::fixture".into(),
                    file: Some("source.rs".into()),
                    line: Some(12),
                    message: "source diagnostic".into(),
                    fields: Vec::new(),
                    spans: Vec::new(),
                    busy_ns: None,
                    idle_ns: None,
                    truncated: false,
                    dropped_events: 0,
                },
            },
        };
        let records = Arc::new(Mutex::new(Vec::new()));
        let filter = tracing_subscriber::EnvFilter::new("off,teamy_llm_service=debug").or(
            tracing_subscriber::filter::filter_fn(crate::logging::source_authorized_replay),
        );
        let subscriber =
            tracing_subscriber::registry().with(Capture(records.clone()).with_filter(filter));
        tracing::subscriber::with_default(subscriber, || {
            let mut active_id = Some(7);
            let wire = super::super::protocol::encode_reply(&log_reply).unwrap();
            let parsed = super::super::protocol::parse_reply(&wire).unwrap();
            assert!(
                route_worker_reply(&mut active_id, parsed)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(active_id, Some(7));

            let mut stale = log_reply.clone();
            stale.id = 8;
            assert!(route_worker_reply(&mut active_id, stale).is_err());
            assert_eq!(active_id, Some(7));

            let completed = WorkerReply {
                version: 1,
                id: 7,
                event: WorkerEvent::Completed {
                    result_json: "{}".into(),
                    elapsed_ms: 1.0,
                },
            };
            assert!(
                route_worker_reply(&mut active_id, completed)
                    .unwrap()
                    .is_some()
            );
            assert_eq!(active_id, None);
            assert!(route_worker_reply(&mut active_id, log_reply).is_err());
        });
        assert_eq!(
            *records.lock().unwrap(),
            [Observed {
                source_target: "teamy_llm_service::fixture".into(),
                daemon_request_id: 93,
            }]
        );
    }
    use teamy_llm_core::{GenerateRequest, ModelSelector, ThinkingMode};

    fn prompt(selector: ModelSelector) -> WorkerAction {
        WorkerAction::Prompt {
            request: GenerateRequest {
                conversation: None,
                selector,
                system_prompt: None,
                user_prompt: "fixture".into(),
                user_content: None,
                thinking_mode: ThinkingMode::Direct,
                max_new_tokens: None,
                timeout_ms: None,
                context_tokens: None,
                strict: false,
            },
        }
    }

    fn qwen_decision() -> WorkerAction {
        let parsed = crate::cli::parse([
            "decide",
            "--provider",
            "qwen",
            "--model",
            teamy_llm_service::ORCA_MODEL_NAME,
        ])
        .into_result()
        .unwrap();
        let crate::cli::Command::Decide(options) = parsed.value.command else {
            panic!("decide");
        };
        WorkerAction::Decide {
            config: super::super::protocol::DecisionConfig::try_from(&options).unwrap(),
            request_json: "{\"version\":1}".into(),
        }
    }

    fn round_trip(action: WorkerAction) -> WorkerAction {
        let command = WorkerCommand {
            version: super::super::protocol::PROTOCOL_VERSION,
            id: 1,
            command: action,
        };
        super::super::protocol::parse_command(
            &super::super::protocol::encode_command(&command).unwrap(),
        )
        .unwrap()
        .command
    }

    #[test]
    fn daemon_relays_do_not_restart_between_prompt_and_decide() {
        for (previous, next) in [("prompt", "decide"), ("decide", "prompt")] {
            let mut residency = WorkerResidency::default();
            assert!(!residency.should_restart(None, previous, false));
            residency.record_submission(previous, false);
            assert!(!residency.should_restart(None, previous, false));
            assert!(residency.should_restart(None, next, false));
            assert!(!residency.should_restart(Some("local://relay"), next, false));
        }
    }

    #[test]
    fn managed_qwen_reuses_both_modes_with_unlimited_and_strict_generation() {
        for thinking in [ThinkingMode::Direct, ThinkingMode::Thinking] {
            for max_new_tokens in [None, Some(300000)] {
                for strict in [false, true] {
                    let mut action =
                        prompt(ModelSelector::managed(teamy_llm_service::ORCA_MODEL_NAME));
                    let WorkerAction::Prompt { request } = &mut action else {
                        unreachable!();
                    };
                    request.thinking_mode = thinking;
                    request.max_new_tokens = max_new_tokens;
                    request.context_tokens = strict.then_some(300000);
                    request.strict = strict;
                    let action = round_trip(action);
                    assert!(uses_managed_qwen(&action));
                    let mut decision = qwen_decision();
                    let WorkerAction::Decide { config, .. } = &mut decision else {
                        unreachable!();
                    };
                    config.context_tokens = strict.then_some(300000);
                    config.strict = strict;
                    let decision = round_trip(decision);
                    assert!(uses_managed_qwen(&decision));
                    let mut residency = WorkerResidency::default();
                    residency.record_submission("prompt", uses_managed_qwen(&action));
                    assert!(!residency.should_restart(
                        None,
                        "decide",
                        uses_managed_qwen(&decision)
                    ));
                    residency.record_submission("decide", uses_managed_qwen(&decision));
                    assert!(!residency.should_restart(None, "prompt", uses_managed_qwen(&action)));
                }
            }
        }
    }

    #[test]
    fn defaults_directories_and_julia_routes_keep_mode_switch_restarts() {
        let mut actions: Vec<_> = [
            ModelSelector::default(),
            ModelSelector::explicit_dir("fixtures/model"),
            ModelSelector::managed(teamy_llm_burn_qwen35::model::DEFAULT_LLM_MODEL_NAME),
            ModelSelector {
                model: Some(teamy_llm_service::ORCA_MODEL_NAME.into()),
                model_dir: Some("fixtures/model".into()),
            },
        ]
        .into_iter()
        .map(prompt)
        .collect();
        for provider in [
            crate::cli::decide::DecisionProvider::Native,
            crate::cli::decide::DecisionProvider::Onnx,
        ] {
            let mut action = qwen_decision();
            let WorkerAction::Decide { config, .. } = &mut action else {
                unreachable!();
            };
            config.provider = provider;
            config.model = Some("julia-1".into());
            config.model_dir = Some("fixtures/Julia".into());
            actions.push(action);
        }
        let mut implicit_qwen = qwen_decision();
        let WorkerAction::Decide { config, .. } = &mut implicit_qwen else {
            unreachable!();
        };
        config.model = None;
        actions.push(implicit_qwen);
        let mut onnx_named_qwen = qwen_decision();
        let WorkerAction::Decide { config, .. } = &mut onnx_named_qwen else {
            unreachable!();
        };
        config.provider = crate::cli::decide::DecisionProvider::Onnx;
        actions.push(onnx_named_qwen);
        for action in actions {
            let action = round_trip(action);
            assert!(!uses_managed_qwen(&action));
            let (mode, opposite) = if matches!(action, WorkerAction::Prompt { .. }) {
                ("prompt", "decide")
            } else {
                ("decide", "prompt")
            };
            let mut residency = WorkerResidency::default();
            residency.record_submission(mode, uses_managed_qwen(&action));
            assert!(residency.should_restart(None, opposite, true));
            let mut residency = WorkerResidency::default();
            residency.record_submission(opposite, true);
            assert!(residency.should_restart(None, mode, uses_managed_qwen(&action)));
        }
    }

    #[test]
    fn named_native_qwen_routes_share_the_language_service() {
        let normalized_name = format!(" {} ", teamy_llm_service::ORCA_MODEL_NAME.to_uppercase());
        assert!(uses_managed_qwen(&prompt(ModelSelector::managed(
            &normalized_name
        ))));
        let mut action = qwen_decision();
        let WorkerAction::Decide { config, .. } = &mut action else {
            unreachable!();
        };
        config.provider = crate::cli::decide::DecisionProvider::Native;
        config.model = Some(normalized_name);
        assert!(uses_managed_qwen(&round_trip(action)));
    }

    #[test]
    fn earlier_same_mode_backends_prevent_qwen_reuse_until_process_restart() {
        let mut residency = WorkerResidency::default();
        residency.record_submission("prompt", false);
        assert!(!residency.should_restart(None, "prompt", true));
        residency.record_submission("prompt", true);
        assert!(residency.should_restart(None, "decide", true));
        let mut replacement = WorkerResidency::default();
        replacement.record_submission("decide", true);
        assert!(!replacement.should_restart(None, "prompt", true));
    }

    #[test]
    fn captured_worker_diagnostics_preserve_error_and_debug_severity() {
        assert_eq!(
            worker_diagnostic_source("2026-01-01T00:00:00Z  WARN daemon: fixture"),
            WorkerDiagnosticSource::Tracing {
                level: tracing::Level::WARN,
                span_close: false,
                target: Some("daemon".into()),
            }
        );
        assert_eq!(
            worker_diagnostic_source("2026-01-01T00:00:00Z ERROR daemon: fixture"),
            WorkerDiagnosticSource::Tracing {
                level: tracing::Level::ERROR,
                span_close: false,
                target: Some("daemon".into()),
            }
        );
        assert_eq!(
            worker_diagnostic_source("2026-01-01T00:00:00Z DEBUG daemon: fixture"),
            WorkerDiagnosticSource::Tracing {
                level: tracing::Level::DEBUG,
                span_close: false,
                target: Some("daemon".into()),
            }
        );
        assert_eq!(
            worker_diagnostic_source("native output mentions ERROR later"),
            WorkerDiagnosticSource::Native
        );
        assert_eq!(
            worker_diagnostic_source("2026-01-01T00:00:00Z DEBUG untrusted/target: fixture"),
            WorkerDiagnosticSource::Tracing {
                level: tracing::Level::DEBUG,
                span_close: false,
                target: None,
            }
        );
        assert_eq!(
            worker_diagnostic_source(
                "2026-01-01T00:00:00Z DEBUG scoped_span: actual::source: fixture"
            ),
            WorkerDiagnosticSource::Tracing {
                level: tracing::Level::DEBUG,
                span_close: false,
                target: None,
            }
        );
    }
    #[test]
    fn declared_worker_target_preserves_scoped_metadata_and_rejects_malformed_headers() {
        let scoped = format!(
            "{}actual::source 2026-01-01T00:00:00Z DEBUG outer:inner: actual::source: fixture",
            crate::logging::WORKER_TARGET_PREFIX
        );
        assert_eq!(
            worker_diagnostic_source(&scoped),
            WorkerDiagnosticSource::Tracing {
                level: tracing::Level::DEBUG,
                span_close: false,
                target: Some("actual::source".into()),
            }
        );
        for payload in [
            "bad/target 2026-01-01T00:00:00Z DEBUG actual::source: fixture".to_owned(),
            " 2026-01-01T00:00:00Z DEBUG actual::source: fixture".to_owned(),
            format!(
                "{} 2026-01-01T00:00:00Z DEBUG actual::source: fixture",
                "x".repeat(513)
            ),
            "actual::source invalid-time DEBUG actual::source: fixture".to_owned(),
            "actual::source 2026-01-01T00:00:00Z BOGUS actual::source: fixture".to_owned(),
            "actual::source".to_owned(),
        ] {
            assert_eq!(
                worker_diagnostic_source(&format!(
                    "{}{payload}",
                    crate::logging::WORKER_TARGET_PREFIX
                )),
                WorkerDiagnosticSource::Native
            );
        }
    }
    #[test]
    fn worker_close_marker_requires_a_valid_tracing_record() {
        let close = format!(
            "{}2026-01-01T00:00:00Z INFO teamy_llm_service: close time.busy=1ms",
            crate::logging::WORKER_SPAN_CLOSE_PREFIX
        );
        assert_eq!(
            worker_diagnostic_source(&close),
            WorkerDiagnosticSource::Tracing {
                level: tracing::Level::INFO,
                span_close: true,
                target: Some("teamy_llm_service".into()),
            }
        );
        assert_eq!(
            worker_diagnostic_source(
                "2026-01-01T00:00:00Z INFO teamy_llm_service: close connection"
            ),
            WorkerDiagnosticSource::Tracing {
                level: tracing::Level::INFO,
                span_close: false,
                target: Some("teamy_llm_service".into()),
            }
        );
        assert_eq!(
            worker_diagnostic_source(&format!(
                "{}INFO native message",
                crate::logging::WORKER_SPAN_CLOSE_PREFIX
            )),
            WorkerDiagnosticSource::Native
        );
    }
    #[test]
    fn worker_close_transport_keeps_kind_and_severity_across_continuations() {
        use std::sync::{Arc, Mutex};
        use tracing::field::{Field, Visit};
        use tracing_subscriber::prelude::*;

        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        struct Observed {
            line: String,
            span_close: bool,
            target: Option<String>,
        }
        impl Visit for Observed {
            fn record_str(&mut self, field: &Field, value: &str) {
                match field.name() {
                    "worker_log" => self.line = value.to_owned(),
                    "worker_target" => self.target = Some(value.to_owned()),
                    _ => {}
                }
            }
            fn record_bool(&mut self, field: &Field, value: bool) {
                if field.name() == "worker_span_close" {
                    self.span_close = value;
                }
            }
            fn record_debug(&mut self, _: &Field, _: &dyn std::fmt::Debug) {}
        }
        #[derive(Clone)]
        struct Capture(Arc<Mutex<Vec<(tracing::Level, Observed)>>>);
        impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {
            fn on_event(
                &self,
                event: &tracing::Event<'_>,
                _: tracing_subscriber::layer::Context<'_, S>,
            ) {
                let mut observed = Observed::default();
                event.record(&mut observed);
                self.0
                    .lock()
                    .unwrap()
                    .push((*event.metadata().level(), observed));
            }
        }
        let captured = Arc::new(Mutex::new(Vec::new()));
        tracing::subscriber::with_default(
            tracing_subscriber::registry().with(Capture(captured.clone())),
            || {
                let close = format!(
                    "{}{}teamy_llm_service 2026-01-01T00:00:00Z DEBUG scoped_span: teamy_llm_service: close time.busy=1ms",
                    crate::logging::WORKER_SPAN_CLOSE_PREFIX,
                    crate::logging::WORKER_TARGET_PREFIX
                );
                let source = worker_diagnostic_source(&close);
                emit_worker_diagnostic(&close, &source);
                emit_worker_diagnostic("continuation without timestamp", &source);
            },
        );
        let captured = captured.lock().unwrap();
        assert_eq!(captured.len(), 2);
        for (level, record) in captured.iter() {
            assert_eq!(*level, tracing::Level::DEBUG);
            assert!(record.span_close);
            assert_eq!(record.target.as_deref(), Some("teamy_llm_service"));
            assert!(
                !record
                    .line
                    .contains(crate::logging::WORKER_SPAN_CLOSE_PREFIX)
            );
            assert!(!record.line.contains(crate::logging::WORKER_TARGET_PREFIX));
        }
        assert_eq!(captured[1].1.line, "continuation without timestamp");
    }
    #[test]
    fn source_filtered_worker_logs_survive_target_specific_parent_filters() {
        use std::sync::{Arc, Mutex};
        use tracing_subscriber::{filter::FilterExt, prelude::*};

        #[derive(Clone)]
        struct Capture(Arc<Mutex<Vec<(tracing::Level, String)>>>);
        impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Capture {
            fn on_event(
                &self,
                event: &tracing::Event<'_>,
                _: tracing_subscriber::layer::Context<'_, S>,
            ) {
                self.0.lock().unwrap().push((
                    *event.metadata().level(),
                    event.metadata().target().to_owned(),
                ));
            }
        }

        let received = Arc::new(Mutex::new(Vec::new()));
        let filter = tracing_subscriber::EnvFilter::new("off,teamy_llm_service=debug").or(
            tracing_subscriber::filter::filter_fn(crate::logging::source_authorized_replay),
        );
        let subscriber =
            tracing_subscriber::registry().with(Capture(received.clone()).with_filter(filter));
        tracing::subscriber::with_default(subscriber, || {
            let first = "2026-01-01T00:00:00Z DEBUG teamy_llm_service: fixture";
            let source = worker_diagnostic_source(first);
            emit_worker_diagnostic(first, &source);
            // Long-line continuations retain the first chunk's level and route.
            emit_worker_diagnostic("continuation without timestamp", &source);
            let native = "DEBUG arbitrary native stderr";
            emit_worker_diagnostic(native, &worker_diagnostic_source(native));
        });
        assert_eq!(
            *received.lock().unwrap(),
            vec![
                (
                    tracing::Level::DEBUG,
                    crate::logging::SOURCE_FILTERED_WORKER_TARGET.into()
                ),
                (
                    tracing::Level::DEBUG,
                    crate::logging::SOURCE_FILTERED_WORKER_TARGET.into()
                ),
            ]
        );
    }
    #[tokio::test]
    async fn complete_stdout_eof_closes_replies_without_a_synthetic_failure() {
        let reply = WorkerReply {
            version: 1,
            id: 7,
            event: WorkerEvent::Completed {
                result_json: "{}".into(),
                elapsed_ms: 1.0,
            },
        };
        let frame = super::super::protocol::encode_reply(&reply).unwrap();
        let (sender, mut receiver) = mpsc::channel(2);
        read_worker_replies(&frame[..], sender).await;
        assert_eq!(receiver.recv().await.unwrap().unwrap(), reply);
        // A caller awaiting another inference reply sees channel closure. A
        // caller shutting down uses the process exit status to decide success.
        assert!(receiver.recv().await.is_none());
    }

    #[tokio::test]
    async fn malformed_and_truncated_stdout_still_report_reply_errors() {
        for bytes in [&b"{}\n"[..], &b"{\"version\":1"[..]] {
            let (sender, mut receiver) = mpsc::channel(1);
            read_worker_replies(bytes, sender).await;
            assert!(receiver.recv().await.unwrap().is_err());
            assert!(receiver.recv().await.is_none());
        }
    }

    #[cfg(any(unix, windows))]
    #[tokio::test]
    async fn shutdown_waits_for_real_exit_after_stdout_eof_but_preserves_bad_frames() {
        #[cfg(unix)]
        use std::os::unix::process::ExitStatusExt;
        #[cfg(windows)]
        use std::os::windows::process::ExitStatusExt;

        let (sender, mut receiver) = mpsc::channel(1);
        drop(sender);
        let (exit_polled, saw_exit_poll) = tokio::sync::oneshot::channel();
        let (allow_exit, exit_ready) = tokio::sync::oneshot::channel();
        let shutdown = tokio::spawn(async move {
            let mut active_id = None;
            wait_worker_exit(
                async {
                    exit_polled.send(()).unwrap();
                    exit_ready.await.unwrap();
                    Ok(std::process::ExitStatus::from_raw(0))
                },
                &mut receiver,
                &mut active_id,
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(1), saw_exit_poll)
            .await
            .unwrap()
            .unwrap();
        assert!(!shutdown.is_finished());
        allow_exit.send(()).unwrap();
        let status = tokio::time::timeout(Duration::from_secs(1), shutdown)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(status.success());

        let (sender, mut receiver) = mpsc::channel(1);
        sender
            .send(Err(eyre::eyre!("malformed worker frame")))
            .await
            .unwrap();
        drop(sender);
        let mut active_id = None;
        let error = tokio::time::timeout(
            Duration::from_secs(1),
            wait_worker_exit(std::future::pending(), &mut receiver, &mut active_id),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(error.to_string().contains("malformed worker frame"));
    }

    #[tokio::test]
    async fn frame_reader_rejects_oversize_and_truncated_frames() {
        assert!(bounded_line(&mut &b"abcd\n"[..], 3).await.is_err());
        assert!(bounded_line(&mut &b"abc"[..], 4).await.is_err());
        assert_eq!(
            bounded_line(&mut &b"abc\n"[..], 3).await.unwrap(),
            Some(b"abc".to_vec())
        );
        assert!(bounded_line(&mut &b""[..], 3).await.unwrap().is_none());
    }
    #[tokio::test]
    async fn closing_a_session_unblocks_a_reader_waiting_on_a_full_reply_queue() {
        let (sender, mut receiver) = mpsc::channel(1);
        sender
            .send(Ok(WorkerReply {
                version: 1,
                id: 0,
                event: WorkerEvent::Ready,
            }))
            .await
            .unwrap();
        let reader = tokio::spawn(async move {
            assert!(
                sender
                    .send(Ok(WorkerReply {
                        version: 1,
                        id: 1,
                        event: WorkerEvent::Token {
                            text: "queued".into()
                        }
                    }))
                    .await
                    .is_err()
            );
        });
        let mut readers = vec![reader];
        tokio::time::timeout(
            Duration::from_secs(1),
            join_output_readers(&mut receiver, &mut readers),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(readers.is_empty());
    }
}
