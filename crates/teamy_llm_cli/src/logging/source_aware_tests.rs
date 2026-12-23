use super::HumanEventFormat;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};
use teamy_llm_core::{
    RemoteLogEvent, RemoteLogField, RemoteLogKind, RemoteLogLevel, RemoteLogSpan,
};
use tracing_subscriber::filter::FilterExt;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::prelude::*;

#[derive(Clone, Default)]
struct CapturedOutput(Arc<Mutex<Vec<u8>>>);

impl CapturedOutput {
    fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
}

impl Write for CapturedOutput {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<'writer> MakeWriter<'writer> for CapturedOutput {
    type Writer = Self;

    fn make_writer(&'writer self) -> Self::Writer {
        self.clone()
    }
}

#[test]
fn compact_worker_marks_only_synthetic_span_close_records() {
    let output = CapturedOutput::default();
    let subscriber = tracing_subscriber::registry().with(
        tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_writer(output.clone())
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
            .event_format(HumanEventFormat {
                compact_worker: true,
                local_daemon: false,
            }),
    );
    tracing::subscriber::with_default(subscriber, || {
        let span = tracing::info_span!(target: "worker_fixture", "worker_session");
        {
            let _entered = span.enter();
            tracing::info!(target: "worker_fixture", "close connection after ordinary work");
        }
        drop(span);
    });
    let text = output.text();
    let lines: Vec<_> = text.lines().collect();
    assert_eq!(lines.len(), 2, "{text}");
    assert!(!lines[0].starts_with(crate::logging::WORKER_SPAN_CLOSE_PREFIX));
    assert!(lines[0].starts_with(&format!(
        "{}worker_fixture ",
        crate::logging::WORKER_TARGET_PREFIX
    )));
    assert!(lines[0].contains("close connection after ordinary work"));
    let close = lines[1]
        .strip_prefix(crate::logging::WORKER_SPAN_CLOSE_PREFIX)
        .expect("synthetic close record must have a transport marker");
    let close = close
        .strip_prefix(&format!(
            "{}worker_fixture ",
            crate::logging::WORKER_TARGET_PREFIX
        ))
        .expect("scoped close must declare its actual target, not its span name");
    let mut fields = close.split_whitespace();
    assert!(humantime::parse_rfc3339(fields.next().unwrap()).is_ok());
    assert_eq!(fields.next(), Some("INFO"));
    assert!(close.contains("time.busy"));
    assert!(!text.contains('\u{1b}'));
}

fn source_event() -> RemoteLogEvent {
    RemoteLogEvent {
        version: 1,
        request_id: 7,
        timestamp_unix_ms: 42,
        level: RemoteLogLevel::Info,
        kind: RemoteLogKind::SpanClose,
        target: "teamy_llm_service::fixture".into(),
        file: Some("crates\\teamy_llm_service\\src\\fixture.rs".into()),
        line: Some(338),
        message: "Finished café, \"quoted\" C:\\weights\\model.gguf".into(),
        fields: vec![RemoteLogField {
            key: "model".into(),
            value: "café, \"model\", C:\\weights\\model.gguf".into(),
        }],
        spans: vec![
            RemoteLogSpan {
                name: "daemon_request".into(),
                target: "teamy_llm::daemon_request".into(),
                file: Some("crates\\teamy_llm_service\\src\\request_logs.rs".into()),
                line: Some(67),
                fields: vec![RemoteLogField {
                    key: "daemon_request_id".into(),
                    value: "7".into(),
                }],
            },
            RemoteLogSpan {
                name: "llm_qwen_decide".into(),
                target: "teamy_llm_service".into(),
                file: Some("crates\\teamy_llm_service\\src\\lib.rs".into()),
                line: Some(338),
                fields: vec![RemoteLogField {
                    key: "choice".into(),
                    value: "Writing programs, \"Rust\"".into(),
                }],
            },
        ],
        busy_ns: Some(334_297_800),
        idle_ns: Some(153_200),
        truncated: false,
        dropped_events: 0,
    }
}

fn render_remote(event: &RemoteLogEvent, ansi: bool) -> (String, String) {
    let human = CapturedOutput::default();
    let json = CapturedOutput::default();
    let subscriber = tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .pretty()
                .with_writer(human.clone())
                .with_ansi(ansi)
                .event_format(HumanEventFormat {
                    compact_worker: false,
                    local_daemon: false,
                }),
        )
        .with(
            tracing_subscriber::fmt::layer()
                .json()
                .with_writer(json.clone())
                .with_ansi(false),
        );
    tracing::subscriber::with_default(subscriber, || {
        crate::remote_logging::replay(event).unwrap();
    });
    (human.text(), json.text())
}

#[test]
fn remote_pretty_styling_preserves_plain_content_and_keeps_ndjson_unstyled() {
    use color_eyre::owo_colors::{OwoColorize, Style};

    for (level, style) in [
        (RemoteLogLevel::Error, Style::new().red()),
        (RemoteLogLevel::Warn, Style::new().yellow()),
        (RemoteLogLevel::Info, Style::new().green()),
        (RemoteLogLevel::Debug, Style::new().blue()),
        (RemoteLogLevel::Trace, Style::new().purple()),
    ] {
        let mut event = source_event();
        event.level = level;
        let (styled, json) = render_remote(&event, true);
        let (plain, _) = render_remote(&event, false);
        assert!(styled.contains(&format!("{}", "[daemon]".style(Style::new().blue().bold()))));
        assert!(styled.contains(&format!("{}", "1970-01-01T00:00:00.042Z".dimmed())));
        assert!(styled.contains(&format!("{}", event.target.style(style.bold()))));
        assert!(styled.contains(&format!("{}", format!(": {}", event.message).style(style))));
        assert!(styled.contains(&format!("{}", "model".style(style.bold()))));
        assert!(styled.contains(&format!("{}", "at".style(Style::new().dimmed().italic()))));
        assert!(styled.contains(&format!("{}", "llm_qwen_decide".bold())));
        assert!(styled.contains(&format!("{}", "choice".bold())));

        // Only presentation SGR wrappers may differ from the plain record.
        let without_sgr: String = styled
            .split('\u{1b}')
            .enumerate()
            .map(|(index, part)| {
                if index == 0 {
                    return part;
                }
                let (parameters, text) = part.split_once('m').unwrap();
                assert!(parameters.starts_with('['));
                assert!(
                    parameters[1..]
                        .chars()
                        .all(|value| value.is_ascii_digit() || value == ';')
                );
                text
            })
            .collect();
        assert_eq!(without_sgr, plain);
        assert!(!plain.contains('\u{1b}'));
        assert!(!json.contains('\u{1b}'));
        let record: JsonRecord = facet_json::from_str(json.trim()).unwrap();
        assert_eq!(record.fields.daemon_target, event.target);
        assert_eq!(record.fields.daemon_file, event.file.unwrap());
        assert_eq!(record.fields.daemon_busy_ns, "Some(334297800)");
    }
}

#[test]
fn styled_remote_logs_escape_source_controls_before_applying_trusted_styles() {
    let mut event = source_event();
    event.message = "first\u{1b}[2J\u{1b}[31m\n[daemon] forged".into();
    let (styled, _) = render_remote(&event, true);
    assert!(styled.contains("first\\x1b[2J\\x1b[31m\\n[daemon] forged"));
    assert!(!styled.contains("\u{1b}[2J"));
    assert!(!styled.contains("\u{1b}[31m"));
}

#[derive(facet::Facet)]
struct JsonRecord {
    fields: JsonFields,
}

#[derive(facet::Facet)]
struct JsonFields {
    side: String,
    daemon_request_id: u64,
    daemon_timestamp_unix_ms: u64,
    daemon_target: String,
    daemon_file: String,
    daemon_line: String,
    daemon_fields: String,
    daemon_spans: String,
    daemon_busy_ns: String,
    daemon_idle_ns: String,
    daemon_truncated: bool,
    daemon_dropped_events: u64,
}

#[test]
fn human_remote_records_show_source_metadata_while_ndjson_preserves_the_envelope() {
    let human = CapturedOutput::default();
    let json = CapturedOutput::default();
    let subscriber = tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .pretty()
                .with_writer(human.clone())
                .with_ansi(false)
                .event_format(HumanEventFormat {
                    compact_worker: false,
                    local_daemon: false,
                }),
        )
        .with(
            tracing_subscriber::fmt::layer()
                .json()
                .with_writer(json.clone())
                .with_ansi(false),
        );
    let event = source_event();
    tracing::subscriber::with_default(subscriber, || {
        crate::remote_logging::replay(&event).unwrap();
    });

    let rendered = human.text();
    assert!(rendered.starts_with("[daemon] 1970-01-01T00:00:00.042Z "));
    assert!(rendered.contains("INFO teamy_llm_service::fixture:"));
    assert!(rendered.contains(&event.message));
    assert!(rendered.contains("request_id=7"));
    assert!(rendered.contains("model=café, \"model\", C:\\weights\\model.gguf"));
    assert!(rendered.contains("time.busy=334ms 297us 800ns"));
    assert!(rendered.contains("time.idle=153us 200ns"));
    assert!(rendered.contains("at crates\\teamy_llm_service\\src\\fixture.rs:338"));
    assert!(rendered.contains(
        "in llm_qwen_decide @ crates\\teamy_llm_service\\src\\lib.rs:338 with choice=Writing programs, \"Rust\""
    ));
    assert!(rendered.contains(
        "in daemon_request @ crates\\teamy_llm_service\\src\\request_logs.rs:67 with daemon_request_id=7"
    ));
    for transport_detail in [
        "teamy_llm::daemon_remote:",
        "daemon_target=",
        "daemon_fields=",
        "daemon_spans=",
        "daemon_busy_ns=",
        "Some(",
        "\u{1b}",
    ] {
        assert!(!rendered.contains(transport_detail), "{rendered}");
    }

    let json_text = json.text();
    assert_eq!(json_text.lines().count(), 1);
    let structured: JsonRecord = facet_json::from_str(json_text.trim()).unwrap();
    let fields = structured.fields;
    assert_eq!(fields.side, "daemon");
    assert_eq!(fields.daemon_request_id, event.request_id);
    assert_eq!(fields.daemon_timestamp_unix_ms, event.timestamp_unix_ms);
    assert_eq!(fields.daemon_target, event.target);
    assert_eq!(fields.daemon_file, event.file.as_ref().unwrap().as_str());
    assert_eq!(fields.daemon_line, "Some(338)");
    assert_eq!(fields.daemon_busy_ns, "Some(334297800)");
    assert_eq!(fields.daemon_idle_ns, "Some(153200)");
    assert!(!fields.daemon_truncated);
    assert_eq!(fields.daemon_dropped_events, 0);
    let original_fields: Vec<RemoteLogField> = facet_json::from_str(&fields.daemon_fields).unwrap();
    let original_spans: Vec<RemoteLogSpan> = facet_json::from_str(&fields.daemon_spans).unwrap();
    assert_eq!(original_fields, event.fields);
    assert_eq!(original_spans, event.spans);
}

#[test]
fn remote_controls_cannot_forge_terminal_records_and_extreme_timestamps_remain_visible() {
    let human = CapturedOutput::default();
    let subscriber = tracing_subscriber::registry().with(
        tracing_subscriber::fmt::layer()
            .pretty()
            .with_writer(human.clone())
            .with_ansi(false)
            .event_format(HumanEventFormat {
                compact_worker: false,
                local_daemon: false,
            }),
    );
    let mut event = source_event();
    event.timestamp_unix_ms = u64::MAX;
    event.level = RemoteLogLevel::Warn;
    event.kind = RemoteLogKind::Dropped;
    event.message = "first\n[daemon] counterfeit\u{1b}[2J\r\t\u{202e}".into();
    event.fields = vec![RemoteLogField {
        key: "unsafe\nkey".into(),
        value: "value\u{1b}[0m\nsecond".into(),
    }];
    event.truncated = true;
    event.dropped_events = 3;
    tracing::subscriber::with_default(subscriber, || {
        crate::remote_logging::replay(&event).unwrap();
    });
    let rendered = human.text();
    assert!(rendered.starts_with("[daemon] unix-ms=18446744073709551615 "));
    assert!(rendered.contains("first\\n[daemon] counterfeit\\x1b[2J\\r\\t\\u{202e}"));
    assert!(rendered.contains("unsafe\\nkey=value\\x1b[0m\\nsecond"));
    assert!(rendered.contains("truncated=true"));
    assert!(rendered.contains("dropped_events=3"));
    assert_eq!(
        rendered
            .lines()
            .filter(|line| line.starts_with("[daemon]"))
            .count(),
        1
    );
    assert!(!rendered.contains('\u{1b}'));
    assert!(!rendered.contains('\u{202e}'));
}

#[test]
fn invalid_remote_records_are_rejected_before_any_human_output() {
    let human = CapturedOutput::default();
    let subscriber = tracing_subscriber::registry().with(
        tracing_subscriber::fmt::layer()
            .pretty()
            .with_writer(human.clone())
            .with_ansi(false)
            .event_format(HumanEventFormat {
                compact_worker: false,
                local_daemon: false,
            }),
    );
    let mut event = source_event();
    event.request_id = 0;
    tracing::subscriber::with_default(subscriber, || {
        assert!(crate::remote_logging::replay(&event).is_err());
    });
    assert!(human.text().is_empty());
}

#[test]
fn source_filtered_debug_is_not_filtered_again_at_the_client_replay_target() {
    let human = CapturedOutput::default();
    let filter = tracing_subscriber::EnvFilter::new("off,teamy_llm_service=debug").or(
        tracing_subscriber::filter::filter_fn(crate::logging::source_authorized_replay),
    );
    let subscriber = tracing_subscriber::registry().with(
        tracing_subscriber::fmt::layer()
            .pretty()
            .with_writer(human.clone())
            .with_ansi(false)
            .event_format(HumanEventFormat {
                compact_worker: false,
                local_daemon: false,
            })
            .with_filter(filter),
    );
    let mut event = source_event();
    event.level = RemoteLogLevel::Debug;
    tracing::subscriber::with_default(subscriber, || {
        crate::remote_logging::replay(&event).unwrap();
        tracing::info!(target: "teamy_llm::worker", "native diagnostic must remain filtered");
        tracing::debug!(target: "teamy_llm_cli", "local diagnostic must remain filtered");
    });
    let rendered = human.text();
    assert!(rendered.contains("DEBUG teamy_llm_service::fixture:"));
    assert!(!rendered.contains("must remain filtered"));
    assert_eq!(rendered.matches("[daemon]").count(), 1);
}

#[test]
fn local_records_keep_their_real_location_and_pretty_span_context() {
    let human = CapturedOutput::default();
    let subscriber = tracing_subscriber::registry().with(
        tracing_subscriber::fmt::layer()
            .pretty()
            .with_writer(human.clone())
            .with_ansi(false)
            .event_format(HumanEventFormat {
                compact_worker: false,
                local_daemon: false,
            }),
    );
    tracing::subscriber::with_default(subscriber, || {
        let span = tracing::info_span!("local_command", command = "memory");
        let _entered = span.enter();
        tracing::info!(target: "teamy_llm_cli::fixture", bytes = 1024, "local memory snapshot");
    });
    let rendered = human.text();
    assert!(rendered.starts_with("[client] "));
    assert!(rendered.contains("teamy_llm_cli::fixture:"));
    assert!(rendered.contains("local memory snapshot"));
    assert!(rendered.contains("bytes: 1024"));
    assert!(rendered.contains("at "));
    assert!(rendered.contains("source_aware_tests.rs:"));
    assert!(rendered.contains("in "));
    assert!(rendered.contains("local_command"));
    assert!(rendered.contains("command: \"memory\""));
    assert!(!rendered.contains('\u{1b}'));
}

#[test]
fn internal_workers_carry_the_source_target_before_the_single_line_rfc3339_record() {
    let human = CapturedOutput::default();
    let subscriber = tracing_subscriber::registry().with(
        tracing_subscriber::fmt::layer()
            .pretty()
            .with_writer(human.clone())
            .with_ansi(false)
            .event_format(HumanEventFormat {
                compact_worker: true,
                local_daemon: false,
            }),
    );
    tracing::subscriber::with_default(subscriber, || {
        let span = tracing::info_span!("worker_command", command = "prompt");
        let _entered = span.enter();
        tracing::debug!(target: "teamy_llm_service::fixture", bytes = 1024, "captured worker diagnostic");
    });
    let rendered = human.text();
    assert_eq!(rendered.lines().count(), 1);
    let payload = rendered
        .strip_prefix(crate::logging::WORKER_TARGET_PREFIX)
        .expect("owned worker events must carry their actual source target");
    let mut words = payload.split_whitespace();
    assert_eq!(words.next(), Some("teamy_llm_service::fixture"));
    assert!(humantime::parse_rfc3339(words.next().unwrap()).is_ok());
    assert_eq!(words.next(), Some("DEBUG"));
    assert!(rendered.contains("teamy_llm_service::fixture:"));
    assert!(rendered.contains("captured worker diagnostic"));
    assert!(!rendered.contains("[client]"));
    assert!(!rendered.contains("[daemon]"));
    assert!(!rendered.contains('\u{1b}'));
}

#[test]
fn server_local_records_use_the_daemon_prefix_without_faking_remote_metadata() {
    let human = CapturedOutput::default();
    let subscriber = tracing_subscriber::registry().with(
        tracing_subscriber::fmt::layer()
            .pretty()
            .with_writer(human.clone())
            .with_ansi(false)
            .event_format(HumanEventFormat {
                compact_worker: false,
                local_daemon: true,
            }),
    );
    tracing::subscriber::with_default(subscriber, || {
        tracing::info!(target: "teamy_llm_cli::serve", "local daemon startup");
    });
    let rendered = human.text();
    assert!(rendered.starts_with("[daemon] "));
    assert!(rendered.contains("teamy_llm_cli::serve:"));
    assert!(rendered.contains("local daemon startup"));
    assert!(rendered.contains("source_aware_tests.rs:"));
    assert!(!rendered.contains("request_id="));
    assert!(!rendered.contains("[client]"));
}
