//! Bounded, owned diagnostics for one resident inference request.
//!
//! The result stream and this diagnostic stream have separate credit and lifetime.
//! A slow log consumer may lose diagnostics; it must never block inference.
use facet::Facet;

pub const MAX_REMOTE_LOG_BYTES: usize = 16 * 1024;
pub const MAX_REMOTE_LOG_FIELDS: usize = 16;
pub const MAX_REMOTE_LOG_SPANS: usize = 8;
pub const MAX_REMOTE_LOG_FIELD_BYTES: usize = 512;
pub const MAX_REMOTE_LOG_METADATA_BYTES: usize = 512;
pub const MAX_REMOTE_LOG_MESSAGE_BYTES: usize = 4096;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet)]
#[facet(rename_all = "kebab-case")]
pub enum RemoteLogLevel {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet)]
#[facet(rename_all = "kebab-case")]
pub enum RemoteLogKind {
    Event,
    SpanClose,
    Dropped,
}

#[derive(Clone, Debug, PartialEq, Eq, Facet)]
#[facet(rename_all = "kebab-case", deny_unknown_fields)]
pub struct RemoteLogField {
    pub key: String,
    pub value: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Facet)]
#[facet(rename_all = "kebab-case", deny_unknown_fields)]
pub struct RemoteLogSpan {
    pub name: String,
    pub target: String,
    pub file: Option<String>,
    pub line: Option<u32>,
    pub fields: Vec<RemoteLogField>,
}

#[derive(Clone, Debug, PartialEq, Eq, Facet)]
#[facet(rename_all = "kebab-case", deny_unknown_fields)]
pub struct RemoteLogEvent {
    pub version: u32,
    pub request_id: u64,
    pub timestamp_unix_ms: u64,
    pub level: RemoteLogLevel,
    pub kind: RemoteLogKind,
    pub target: String,
    pub file: Option<String>,
    pub line: Option<u32>,
    pub message: String,
    pub fields: Vec<RemoteLogField>,
    pub spans: Vec<RemoteLogSpan>,
    /// Timing belongs to the source span, not to client-side log replay.
    pub busy_ns: Option<u64>,
    pub idle_ns: Option<u64>,
    pub truncated: bool,
    pub dropped_events: u64,
}

impl RemoteLogEvent {
    /// Validate a peer's event before rendering it into client diagnostics.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.version != 1 || self.request_id == 0 {
            return Err("unsupported remote diagnostic version or missing request identity");
        }
        if self.message.len() > MAX_REMOTE_LOG_MESSAGE_BYTES
            || self.target.len() > MAX_REMOTE_LOG_METADATA_BYTES
            || self
                .file
                .as_ref()
                .is_some_and(|file| file.len() > MAX_REMOTE_LOG_METADATA_BYTES)
            || self.fields.len() > MAX_REMOTE_LOG_FIELDS
            || self.spans.len() > MAX_REMOTE_LOG_SPANS
        {
            return Err("remote diagnostic exceeds its bounded schema");
        }
        let mut bytes =
            self.message.len() + self.target.len() + self.file.as_ref().map_or(0, String::len);
        for field in &self.fields {
            if field.key.len() > MAX_REMOTE_LOG_METADATA_BYTES
                || field.value.len() > MAX_REMOTE_LOG_FIELD_BYTES
            {
                return Err("remote diagnostic field exceeds its bound");
            }
            bytes += field.key.len() + field.value.len();
        }
        for span in &self.spans {
            if span.name.len() > MAX_REMOTE_LOG_METADATA_BYTES
                || span.target.len() > MAX_REMOTE_LOG_METADATA_BYTES
                || span
                    .file
                    .as_ref()
                    .is_some_and(|file| file.len() > MAX_REMOTE_LOG_METADATA_BYTES)
                || span.fields.len() > MAX_REMOTE_LOG_FIELDS
            {
                return Err("remote diagnostic span exceeds its bound");
            }
            bytes +=
                span.name.len() + span.target.len() + span.file.as_ref().map_or(0, String::len);
            for field in &span.fields {
                if field.key.len() > MAX_REMOTE_LOG_METADATA_BYTES
                    || field.value.len() > MAX_REMOTE_LOG_FIELD_BYTES
                {
                    return Err("remote diagnostic span field exceeds its bound");
                }
                bytes += field.key.len() + field.value.len();
            }
        }
        if bytes > MAX_REMOTE_LOG_BYTES {
            return Err("remote diagnostic exceeds its aggregate byte bound");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_events_bound_metadata_fields_and_total_payload() {
        let mut event = RemoteLogEvent {
            version: 1,
            request_id: 1,
            timestamp_unix_ms: 0,
            level: RemoteLogLevel::Info,
            kind: RemoteLogKind::Event,
            target: "fixture".into(),
            file: None,
            line: None,
            message: "ready".into(),
            fields: Vec::new(),
            spans: Vec::new(),
            busy_ns: None,
            idle_ns: None,
            truncated: false,
            dropped_events: 0,
        };
        assert!(event.validate().is_ok());
        event.fields = vec![RemoteLogField {
            key: "x".into(),
            value: "y".repeat(MAX_REMOTE_LOG_FIELD_BYTES + 1),
        }];
        assert!(event.validate().is_err());
        event.fields.clear();
        event.request_id = 0;
        assert!(event.validate().is_err());
    }
}
