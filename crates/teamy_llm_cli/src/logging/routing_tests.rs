use super::*;
use std::io::Write;
use std::sync::Arc;
use tracing_subscriber::fmt::MakeWriter;
#[derive(Clone)]
struct Capture(Arc<Mutex<Vec<u8>>>);
impl Write for Capture {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().write(bytes)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
impl<'a> MakeWriter<'a> for Capture {
    type Writer = Self;
    fn make_writer(&'a self) -> Self {
        self.clone()
    }
}
fn remote(level: teamy_llm_core::RemoteLogLevel, message: &str) -> teamy_llm_core::RemoteLogEvent {
    teamy_llm_core::RemoteLogEvent {
        version: 1,
        request_id: 42,
        timestamp_unix_ms: 0,
        level,
        kind: teamy_llm_core::RemoteLogKind::Event,
        target: "source::fixture".into(),
        file: None,
        line: None,
        message: message.into(),
        fields: Vec::new(),
        spans: Vec::new(),
        busy_ns: None,
        idle_ns: None,
        truncated: false,
        dropped_events: 0,
    }
}
#[test]
fn daemon_request_precedence_is_independent_of_debug_and_inherited_filters() {
    let mut options = LoggingOptions {
        debug: true,
        ..Default::default()
    };
    assert_eq!(options.filter_directive(Some("off")), "debug");
    assert_eq!(options.daemon_request_directive(), "debug");
    options.filter = Some("info,source::fixture=trace".into());
    assert_eq!(
        options.daemon_request_directive(),
        "info,source::fixture=trace"
    );
    options.daemon_filter = Some("warn".into());
    assert_eq!(options.daemon_request_directive(), "warn");
}
#[test]
fn replay_debug_survives_info_stderr_only_in_debug_file_and_retains_source_target() {
    let stderr = Capture(Arc::new(Mutex::new(Vec::new())));
    let file = Capture(Arc::new(Mutex::new(Vec::new())));
    let human = tracing_subscriber::fmt::layer()
        .json()
        .with_ansi(false)
        .with_writer(stderr.clone())
        .with_filter(SourceSinkFilter::new(EnvFilter::new("info"), true));
    let storage = tracing_subscriber::fmt::layer()
        .json()
        .with_ansi(false)
        .with_writer(file.clone())
        .with_filter(SourceSinkFilter::new(EnvFilter::new("debug"), false));
    tracing::subscriber::with_default(Registry::default().with(human).with(storage), || {
        tracing::debug!("local debug marker");
        crate::remote_logging::replay(&remote(
            teamy_llm_core::RemoteLogLevel::Debug,
            "remote debug marker",
        ))
        .unwrap();
        crate::remote_logging::replay(&remote(
            teamy_llm_core::RemoteLogLevel::Info,
            "remote info marker",
        ))
        .unwrap();
    });
    let stderr = String::from_utf8(stderr.0.lock().unwrap().clone()).unwrap();
    let file = String::from_utf8(file.0.lock().unwrap().clone()).unwrap();
    assert!(!stderr.contains("debug marker"));
    assert!(stderr.contains("remote info marker"));
    assert!(file.contains("local debug marker"));
    assert!(file.contains("remote debug marker"));
    assert!(file.contains("source::fixture"));
    #[derive(facet::Facet)]
    struct Line {
        level: String,
    }
    for line in file.lines() {
        let record = facet_json::from_str::<Line>(line).unwrap();
        assert!(record.level == "INFO" || record.level == "DEBUG");
    }
}
#[test]
fn source_target_directives_and_stderr_off_are_not_bypassed_by_reserved_replay() {
    let stderr = Capture(Arc::new(Mutex::new(Vec::new())));
    let file = Capture(Arc::new(Mutex::new(Vec::new())));
    let human = tracing_subscriber::fmt::layer()
        .json()
        .with_writer(stderr.clone())
        .with_filter(SourceSinkFilter::new(EnvFilter::new("off"), true));
    let storage = tracing_subscriber::fmt::layer()
        .json()
        .with_writer(file.clone())
        .with_filter(SourceSinkFilter::new(
            EnvFilter::new("off,source::fixture=debug"),
            false,
        ));
    tracing::subscriber::with_default(Registry::default().with(human).with(storage), || {
        crate::remote_logging::replay(&remote(
            teamy_llm_core::RemoteLogLevel::Debug,
            "selected source",
        ))
        .unwrap();
        let mut other = remote(teamy_llm_core::RemoteLogLevel::Error, "rejected source");
        other.target = "other::fixture".into();
        crate::remote_logging::replay(&other).unwrap();
    });
    assert!(stderr.0.lock().unwrap().is_empty());
    let file = String::from_utf8(file.0.lock().unwrap().clone()).unwrap();
    assert!(file.contains("selected source"));
    assert!(!file.contains("rejected source"));
}

#[test]
fn daemon_and_worker_span_timings_go_only_to_file_without_hiding_real_updates() {
    let stderr = Capture(Arc::new(Mutex::new(Vec::new())));
    let file = Capture(Arc::new(Mutex::new(Vec::new())));
    let human = tracing_subscriber::fmt::layer()
        .json()
        .with_ansi(false)
        .with_writer(stderr.clone())
        .with_filter(SourceSinkFilter::new(
            EnvFilter::new("off,source::fixture=trace"),
            true,
        ));
    let storage = tracing_subscriber::fmt::layer()
        .json()
        .with_ansi(false)
        .with_writer(file.clone())
        .with_filter(SourceSinkFilter::new(
            EnvFilter::new("off,source::fixture=trace"),
            false,
        ));
    tracing::subscriber::with_default(Registry::default().with(human).with(storage), || {
        let mut event = remote(
            teamy_llm_core::RemoteLogLevel::Info,
            "daemon timing receipt",
        );
        event.kind = teamy_llm_core::RemoteLogKind::SpanClose;
        event.busy_ns = Some(1234);
        event.idle_ns = Some(56);
        crate::remote_logging::replay(&event).unwrap();
        event.kind = teamy_llm_core::RemoteLogKind::Event;
        event.message = "real operation update".into();
        event.busy_ns = None;
        event.idle_ns = None;
        crate::remote_logging::replay(&event).unwrap();
        event.kind = teamy_llm_core::RemoteLogKind::Dropped;
        event.level = teamy_llm_core::RemoteLogLevel::Warn;
        event.message = "diagnostics dropped".into();
        event.dropped_events = 1;
        crate::remote_logging::replay(&event).unwrap();
        tracing::info!(target: SOURCE_FILTERED_WORKER_TARGET,
            worker_target = "source::fixture",
            worker_span_close = true,
            worker_log = "2026-01-01T00:00:00Z INFO source::fixture: worker timing receipt",
            "worker diagnostic");
        tracing::info!(target: SOURCE_FILTERED_WORKER_TARGET,
            worker_target = "source::fixture",
            worker_span_close = true,
            worker_log = "continuation timing receipt without a timestamp or target",
            "worker diagnostic");
        tracing::info!(target: SOURCE_FILTERED_WORKER_TARGET,
            worker_target = "source::fixture",
            worker_span_close = false,
            worker_log = "2026-01-01T00:00:00Z INFO source::fixture: ordinary close message",
            "worker diagnostic");
    });
    let stderr = String::from_utf8(stderr.0.lock().unwrap().clone()).unwrap();
    let file = String::from_utf8(file.0.lock().unwrap().clone()).unwrap();
    assert!(!stderr.contains("timing receipt"));
    for marker in [
        "real operation update",
        "diagnostics dropped",
        "ordinary close message",
    ] {
        assert!(stderr.contains(marker), "{stderr}");
    }
    for marker in [
        "daemon timing receipt",
        "daemon_busy_ns",
        "worker timing receipt",
        "continuation timing receipt",
        "real operation update",
    ] {
        assert!(file.contains(marker), "{file}");
    }
}

#[test]
fn subscriber_failure_propagates_in_an_isolated_process() {
    const MARKER: &str = "TEAMY_LOG_INSTALL_TEST_CHILD";
    if std::env::var_os(MARKER).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "logging::routing_tests::subscriber_failure_propagates_in_an_isolated_process",
            ])
            .env(MARKER, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let options = LoggingOptions {
        filter: Some("off".into()),
        ..Default::default()
    };
    install(
        &options,
        &StopAfterArgs::default(),
        CancellationToken::new(),
    )
    .unwrap();
    assert!(
        install(
            &options,
            &StopAfterArgs::default(),
            CancellationToken::new()
        )
        .is_err()
    );
}

#[test]
fn source_capture_to_client_sinks_never_restores_events_rejected_by_the_ceiling() {
    let source = Registry::default()
        .with(
            tracing_subscriber::fmt::layer()
                .with_writer(std::io::sink)
                .with_filter(EnvFilter::new("off")),
        )
        .with(teamy_llm_service::request_logs::RequestTraceLayer);
    let events = tracing::subscriber::with_default(source, || {
        let (capture, mut receiver) =
            teamy_llm_service::request_logs::RequestLogCapture::start_with_ceiling(
                "trace", "debug",
            )
            .unwrap();
        {
            let _span = capture.span().entered();
            tracing::debug!(target:"source::fixture","captured source debug");
            tracing::trace!(target:"source::fixture","rejected source trace");
        }
        let _summary = capture.finish();
        std::iter::from_fn(|| receiver.try_recv().ok()).collect::<Vec<_>>()
    });
    assert!(
        events
            .iter()
            .any(|event| event.message == "captured source debug")
    );
    assert!(
        !events
            .iter()
            .any(|event| event.message == "rejected source trace")
    );
    let stderr = Capture(Arc::new(Mutex::new(Vec::new())));
    let file = Capture(Arc::new(Mutex::new(Vec::new())));
    let human = tracing_subscriber::fmt::layer()
        .json()
        .with_writer(stderr.clone())
        .with_filter(SourceSinkFilter::new(EnvFilter::new("info"), true));
    let storage = tracing_subscriber::fmt::layer()
        .json()
        .with_writer(file.clone())
        .with_filter(SourceSinkFilter::new(EnvFilter::new("trace"), false));
    tracing::subscriber::with_default(Registry::default().with(human).with(storage), || {
        for event in &events {
            crate::remote_logging::replay(event).unwrap();
        }
    });
    assert!(stderr.0.lock().unwrap().is_empty());
    let file = String::from_utf8(file.0.lock().unwrap().clone()).unwrap();
    assert!(file.contains("captured source debug"));
    assert!(file.contains("daemon_request_id"));
    assert!(!file.contains("rejected source trace"));
}
