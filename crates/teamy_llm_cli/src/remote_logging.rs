//! Replay request diagnostics through the ordinary tracing outputs.
//!
//! Source filtering already ran on the server with this client's exact filter.
//! The reserved replay target is allowed by each local output layer, preserving
//! target-specific debug/trace events while retaining stderr/NDJSON/TUI routing.
use eyre::Result;
use teamy_llm_core::{RemoteLogEvent, RemoteLogLevel};

pub(crate) const REMOTE_LOG_TARGET: &str = "teamy_llm::daemon_remote";

pub(crate) fn replay(event: &RemoteLogEvent) -> Result<()> {
    event
        .validate()
        .map_err(|message| eyre::eyre!("{message}"))?;
    let fields = facet_json::to_string(&event.fields)?;
    let spans = facet_json::to_string(&event.spans)?;
    // An event has one bounded native level. Original metadata remain explicit
    // fields; their file/line describe the daemon rather than this replay site.
    macro_rules! emit {
        ($level:expr) => {
            tracing::event!(
                target: "teamy_llm::daemon_remote", $level,
                side = "daemon",
                daemon_request_id = event.request_id,
                daemon_timestamp_unix_ms = event.timestamp_unix_ms,
                daemon_target = %event.target,
                daemon_file = event.file.as_deref().unwrap_or(""),
                daemon_line = ?event.line,
                daemon_kind = ?event.kind,
                daemon_fields = %fields,
                daemon_spans = %spans,
                daemon_busy_ns = ?event.busy_ns,
                daemon_idle_ns = ?event.idle_ns,
                daemon_truncated = event.truncated,
                daemon_dropped_events = event.dropped_events,
                "{}", event.message
            )
        };
    }
    match event.level {
        RemoteLogLevel::Trace => emit!(tracing::Level::TRACE),
        RemoteLogLevel::Debug => emit!(tracing::Level::DEBUG),
        RemoteLogLevel::Info => emit!(tracing::Level::INFO),
        RemoteLogLevel::Warn => emit!(tracing::Level::WARN),
        RemoteLogLevel::Error => emit!(tracing::Level::ERROR),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tracing::{
        Event, Subscriber,
        field::{Field, Visit},
    };
    use tracing_subscriber::{Layer, layer::Context, prelude::*};

    #[derive(Clone)]
    struct Collect(Arc<Mutex<Vec<(tracing::Level, String)>>>);
    impl<S: Subscriber> Layer<S> for Collect {
        fn on_event(&self, event: &Event<'_>, _context: Context<'_, S>) {
            #[derive(Default)]
            struct Message(String);
            impl Visit for Message {
                fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                    if field.name() == "message" {
                        self.0 = format!("{value:?}");
                    }
                }
            }
            let mut message = Message::default();
            event.record(&mut message);
            self.0
                .lock()
                .unwrap()
                .push((*event.metadata().level(), message.0));
        }
    }

    #[test]
    fn replays_at_the_original_level_and_rejects_invalid_wire_data() {
        let records = Arc::new(Mutex::new(Vec::new()));
        tracing::subscriber::with_default(
            tracing_subscriber::registry().with(Collect(records.clone())),
            || {
                let mut event = RemoteLogEvent {
                    version: 1,
                    request_id: 1,
                    timestamp_unix_ms: 42,
                    level: RemoteLogLevel::Debug,
                    kind: teamy_llm_core::RemoteLogKind::Event,
                    target: "teamy_llm_service::fixture".into(),
                    file: None,
                    line: None,
                    message: "source diagnostic".into(),
                    fields: Vec::new(),
                    spans: Vec::new(),
                    busy_ns: None,
                    idle_ns: None,
                    truncated: false,
                    dropped_events: 0,
                };
                replay(&event).unwrap();
                event.request_id = 0;
                assert!(replay(&event).is_err());
            },
        );
        let observed = records.lock().unwrap();
        assert_eq!(observed.len(), 1);
        assert_eq!(observed[0].0, tracing::Level::DEBUG);
        assert!(observed[0].1.contains("source diagnostic"));
    }
}
