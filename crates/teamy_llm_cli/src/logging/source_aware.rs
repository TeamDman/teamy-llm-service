//! Human presentation of source-owned diagnostics; NDJSON keeps the wire metadata.
//! Replay uses fixed tracing callsites, never leaked or invented source metadata.
use std::fmt;
use std::time::{Duration, UNIX_EPOCH};

use color_eyre::owo_colors::{OwoColorize, Style};
use teamy_llm_core::{RemoteLogField, RemoteLogSpan};
use tracing::field::{Field, Visit};
use tracing::{Event, Subscriber};
use tracing_subscriber::fmt::format::Writer;
use tracing_subscriber::fmt::{FmtContext, FormatEvent, FormatFields};
use tracing_subscriber::registry::LookupSpan;

pub(super) struct HumanEventFormat {
    pub compact_worker: bool,
    pub local_daemon: bool,
}

impl<S, N> FormatEvent<S, N> for HumanEventFormat
where
    S: Subscriber + for<'span> LookupSpan<'span>,
    N: for<'writer> FormatFields<'writer> + 'static,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        if self.compact_worker {
            // The parent's bounded stderr reader recognizes single-line RFC3339
            // records and preserves source filtering. Do not change that protocol.
            // Synthetic CLOSE events retain their source span metadata. Mark
            // their transport so the parent can retain file timing receipts
            // while keeping routine close messages out of human stderr/TUI.
            if event.metadata().is_span() {
                writer.write_str(crate::logging::WORKER_SPAN_CLOSE_PREFIX)?;
            }
            // Full's formatted span scope precedes its target. Carry exact
            // source metadata separately so a scope name cannot be mistaken
            // for a target by the parent's bounded line transport.
            let target = event.metadata().target();
            if !target.is_empty()
                && target.len() <= 512
                && target
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == ':')
            {
                write!(writer, "{}{target} ", crate::logging::WORKER_TARGET_PREFIX)?;
            }
            return tracing_subscriber::fmt::format().format_event(ctx, writer, event);
        }
        if event.metadata().target() != crate::remote_logging::REMOTE_LOG_TARGET {
            let (label, style) = if self.local_daemon {
                ("[daemon]", Style::new().blue().bold())
            } else {
                ("[client]", Style::new().green().bold())
            };
            write_styled(&mut writer, style, label)?;
            writer.write_str(" ")?;
            return tracing_subscriber::fmt::format()
                .pretty()
                .with_file(true)
                .with_line_number(true)
                .format_event(ctx, writer, event);
        }

        let mut record = RemotePrettyFields::default();
        event.record(&mut record);
        let source_fields: Vec<RemoteLogField> =
            facet_json::from_str(&record.fields).map_err(|_| fmt::Error)?;
        let source_spans: Vec<RemoteLogSpan> =
            facet_json::from_str(&record.spans).map_err(|_| fmt::Error)?;
        let timestamp = UNIX_EPOCH.checked_add(Duration::from_millis(record.timestamp_unix_ms));
        write_styled(&mut writer, Style::new().blue().bold(), "[daemon]")?;
        writer.write_str(" ")?;
        // humantime formats only years through 9999; malformed peer timestamps
        // remain visible as numbers instead of failing formatting or panicking.
        if let Some(timestamp) =
            timestamp.filter(|_| record.timestamp_unix_ms < 253_402_300_800_000)
        {
            write_styled(
                &mut writer,
                Style::new().dimmed(),
                humantime::format_rfc3339_millis(timestamp),
            )?;
        } else {
            write_styled(
                &mut writer,
                Style::new().dimmed(),
                format_args!("unix-ms={}", record.timestamp_unix_ms),
            )?;
        }
        writer.write_str(" ")?;
        let level = event.metadata().level();
        // Match tracing-subscriber Pretty's styles without inventing dynamic
        // tracing metadata. ANSI wrappers are applied only to sanitised data.
        let style = match *level {
            tracing::Level::ERROR => Style::new().red(),
            tracing::Level::WARN => Style::new().yellow(),
            tracing::Level::INFO => Style::new().green(),
            tracing::Level::DEBUG => Style::new().blue(),
            tracing::Level::TRACE => Style::new().purple(),
        };
        write_styled(&mut writer, style, format_args!("{level:>5}"))?;
        writer.write_str(" ")?;
        write_styled(&mut writer, style.bold(), terminal_text(&record.target))?;
        write_styled(
            &mut writer,
            style,
            format_args!(": {}", terminal_text(&record.message)),
        )?;
        write_styled(&mut writer, style, ", ")?;
        write_field(&mut writer, style, "request_id", record.request_id)?;
        for field in &source_fields {
            write_styled(&mut writer, style, ", ")?;
            write_field(
                &mut writer,
                style,
                &terminal_text(&field.key),
                terminal_text(&field.value),
            )?;
        }
        if let Some(nanos) = record.busy_ns {
            write_styled(&mut writer, style, ", ")?;
            write_field(
                &mut writer,
                style,
                "time.busy",
                humantime::format_duration(Duration::from_nanos(nanos)),
            )?;
        }
        if let Some(nanos) = record.idle_ns {
            write_styled(&mut writer, style, ", ")?;
            write_field(
                &mut writer,
                style,
                "time.idle",
                humantime::format_duration(Duration::from_nanos(nanos)),
            )?;
        }
        if record.truncated {
            write_styled(&mut writer, style, ", ")?;
            write_field(&mut writer, style, "truncated", true)?;
        }
        if record.dropped_events != 0 {
            write_styled(&mut writer, style, ", ")?;
            write_field(&mut writer, style, "dropped_events", record.dropped_events)?;
        }
        let context_style = Style::new().dimmed().italic();
        if !record.file.is_empty() {
            writer.write_str("\n    ")?;
            write_styled(&mut writer, context_style, "at")?;
            write!(writer, " {}", terminal_text(&record.file))?;
            if let Some(line) = record.line {
                write!(writer, ":{line}")?;
            }
        }
        for span in source_spans.iter().rev() {
            writer.write_str("\n    ")?;
            write_styled(&mut writer, context_style, "in")?;
            writer.write_str(" ")?;
            write_styled(&mut writer, Style::new().bold(), terminal_text(&span.name))?;
            if let Some(file) = &span.file {
                write!(writer, " @ {}", terminal_text(file))?;
                if let Some(line) = span.line {
                    write!(writer, ":{line}")?;
                }
            }
            for (index, field) in span.fields.iter().enumerate() {
                if index == 0 {
                    writer.write_str(" ")?;
                    write_styled(&mut writer, context_style, "with")?;
                    writer.write_str(" ")?;
                } else {
                    writer.write_str(", ")?;
                }
                write_field(
                    &mut writer,
                    Style::new(),
                    &terminal_text(&field.key),
                    terminal_text(&field.value),
                )?;
            }
        }
        writeln!(writer)
    }
}

fn write_styled(writer: &mut Writer<'_>, style: Style, value: impl fmt::Display) -> fmt::Result {
    if writer.has_ansi_escapes() {
        write!(writer, "{}", value.style(style))
    } else {
        write!(writer, "{value}")
    }
}

fn write_field(
    writer: &mut Writer<'_>,
    style: Style,
    name: &str,
    value: impl fmt::Display,
) -> fmt::Result {
    write_styled(writer, style.bold(), name)?;
    write_styled(writer, style, format_args!("={value}"))
}

fn terminal_text(text: &str) -> String {
    // Remote text is data, not terminal control. Keep records on their intended
    // lines so embedded newlines cannot counterfeit another [daemon] header.
    crate::interactive::terminal_output::sanitize_for_terminal_display(text)
        .replace('\n', "\\n")
        .replace('\t', "\\t")
}

#[derive(Default)]
struct RemotePrettyFields {
    message: String,
    target: String,
    file: String,
    fields: String,
    spans: String,
    request_id: u64,
    timestamp_unix_ms: u64,
    line: Option<u64>,
    busy_ns: Option<u64>,
    idle_ns: Option<u64>,
    truncated: bool,
    dropped_events: u64,
}

impl Visit for RemotePrettyFields {
    fn record_str(&mut self, field: &Field, value: &str) {
        match field.name() {
            "message" => self.message = value.into(),
            "daemon_target" => self.target = value.into(),
            "daemon_file" => self.file = value.into(),
            "daemon_fields" => self.fields = value.into(),
            "daemon_spans" => self.spans = value.into(),
            _ => {}
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        let rendered = format!("{value:?}");
        match field.name() {
            // Existing NDJSON preserves these Option values as debug strings.
            // Render only their numeric content, without changing that contract.
            "daemon_line" | "daemon_busy_ns" | "daemon_idle_ns" => {
                let number = rendered
                    .strip_prefix("Some(")
                    .and_then(|text| text.strip_suffix(')'))
                    .and_then(|text| text.parse().ok());
                match field.name() {
                    "daemon_line" => self.line = number,
                    "daemon_busy_ns" => self.busy_ns = number,
                    _ => self.idle_ns = number,
                }
            }
            _ => self.record_str(field, &rendered),
        }
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "daemon_request_id" => self.request_id = value,
            "daemon_timestamp_unix_ms" => self.timestamp_unix_ms = value,
            "daemon_dropped_events" => self.dropped_events = value,
            _ => {}
        }
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        if field.name() == "daemon_truncated" {
            self.truncated = value;
        }
    }
}

#[cfg(test)]
#[path = "source_aware_tests.rs"]
mod tests;
