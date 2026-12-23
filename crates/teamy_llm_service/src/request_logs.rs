//! Request-scoped tracing capture, derived from teamy-mft's daemon log channel.
//!
//! A registry layer inherits a private route through span extensions. There is
//! no global history to expose, and the bounded queue uses `try_send`: logging
//! cannot wait for RPC credit, hold up a GPU job, or delay cancellation.
use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::sync::{
    Arc, LazyLock, Mutex, OnceLock, Weak,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use eyre::{Result, bail};
use teamy_llm_core::remote_log::{
    MAX_REMOTE_LOG_FIELD_BYTES, MAX_REMOTE_LOG_FIELDS, MAX_REMOTE_LOG_MESSAGE_BYTES,
    MAX_REMOTE_LOG_METADATA_BYTES, MAX_REMOTE_LOG_SPANS,
};
use teamy_llm_core::{
    RemoteLogEvent, RemoteLogField, RemoteLogKind, RemoteLogLevel, RemoteLogSpan,
};
use tokio::sync::mpsc;
use tracing::{
    Event, Id, Metadata, Span, Subscriber,
    field::{Field, Visit},
};
use tracing_subscriber::{EnvFilter, Layer, layer::Context, registry::LookupSpan};

pub const REQUEST_LOG_QUEUE_CAPACITY: usize = 128;
const MAX_FILTER_BYTES: usize = 4096;
const REQUEST_TARGET: &str = "teamy_llm::daemon_request";
static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);
static REQUESTS: LazyLock<Mutex<HashMap<u64, Weak<RequestState>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Retain this guard until inference and its child spans have finished.
/// Carry `span()` and the current `tracing::Dispatch` into every blocking job.
pub struct RequestLogCapture {
    state: Arc<RequestState>,
    span: Option<Span>,
}

impl RequestLogCapture {
    pub fn start(filter: &str) -> Result<(Self, mpsc::Receiver<RemoteLogEvent>)> {
        Self::start_filters(&[filter])
    }
    pub fn start_server(filter: &str) -> Result<(Self, mpsc::Receiver<RemoteLogEvent>)> {
        Self::start_with_ceiling(filter, DAEMON_FILTER.get().map_or("debug", String::as_str))
    }
    pub fn start_with_ceiling(
        filter: &str,
        ceiling: &str,
    ) -> Result<(Self, mpsc::Receiver<RemoteLogEvent>)> {
        Self::start_filters(&[filter, ceiling])
    }
    fn start_filters(values: &[&str]) -> Result<(Self, mpsc::Receiver<RemoteLogEvent>)> {
        if values.iter().any(|value| value.len() > MAX_FILTER_BYTES) {
            bail!("request diagnostic filter exceeds 4 KiB");
        }
        let filters = values
            .iter()
            .map(|value| EnvFilter::builder().with_regex(false).parse(value))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let request_id = NEXT_REQUEST_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| eyre::eyre!("request diagnostic identifiers exhausted"))?;
        let (sender, receiver) = mpsc::channel(REQUEST_LOG_QUEUE_CAPACITY);
        let state = Arc::new(RequestState {
            request_id,
            filters,
            sender: Mutex::new(Some(sender)),
            active: AtomicBool::new(true),
            dropped: AtomicU64::new(0),
            truncated: AtomicU64::new(0),
        });
        REQUESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(request_id, Arc::downgrade(&state));
        // Only this dedicated callsite may attach a route using its integer id.
        // User data fields on unrelated spans cannot select another request.
        let span = tracing::debug_span!(target: "teamy_llm::daemon_request", parent: None, "daemon_request", daemon_request_id = request_id);
        Ok((
            Self {
                state,
                span: Some(span),
            },
            receiver,
        ))
    }

    pub fn span(&self) -> Span {
        self.span.as_ref().cloned().unwrap_or_else(Span::none)
    }

    pub fn request_id(&self) -> u64 {
        self.state.request_id
    }

    /// Close the producer before draining its receiver. Send any returned loss
    /// summary after queued diagnostics, with the forwarder's bounded timeout.
    pub fn finish(mut self) -> Option<RemoteLogEvent> {
        self.close();
        let dropped = self.state.dropped.load(Ordering::Relaxed);
        let truncated = self.state.truncated.load(Ordering::Relaxed);
        (dropped != 0 || truncated != 0).then(|| RemoteLogEvent {
            version: 1,
            request_id: self.state.request_id,
            timestamp_unix_ms: unix_ms(),
            level: RemoteLogLevel::Warn,
            kind: RemoteLogKind::Dropped,
            target: REQUEST_TARGET.into(),
            file: None,
            line: None,
            message: "Request diagnostics exceeded bounded capture; inference was not blocked"
                .into(),
            fields: vec![RemoteLogField {
                key: "truncated_events".into(),
                value: truncated.to_string(),
            }],
            spans: Vec::new(),
            busy_ns: None,
            idle_ns: None,
            truncated: truncated != 0,
            dropped_events: dropped,
        })
    }

    fn close(&mut self) {
        // Drop our root span while its route still accepts close/timing events.
        self.span.take();
        self.state.active.store(false, Ordering::Release);
        self.state
            .sender
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        REQUESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&self.state.request_id);
    }
}

impl Drop for RequestLogCapture {
    fn drop(&mut self) {
        self.close();
    }
}

struct RequestState {
    request_id: u64,
    filters: Vec<EnvFilter>,
    sender: Mutex<Option<mpsc::Sender<RemoteLogEvent>>>,
    active: AtomicBool,
    dropped: AtomicU64,
    truncated: AtomicU64,
}

impl RequestState {
    fn publish(&self, mut event: RemoteLogEvent) {
        if !self.active.load(Ordering::Acquire) {
            return;
        }
        // Every allocation is individually bounded before this aggregate cut.
        while event.validate().is_err() {
            event.truncated = true;
            if event.spans.pop().is_none() && event.fields.pop().is_none() {
                return;
            }
        }
        if event.truncated {
            self.truncated.fetch_add(1, Ordering::Relaxed);
        }
        match self.sender.try_lock() {
            Ok(sender) => {
                if let Some(sender) = sender.as_ref()
                    && sender.try_send(event).is_err()
                {
                    self.dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
            Err(_) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

struct SpanCapture {
    state: Arc<RequestState>,
    fields: Vec<RemoteLogField>,
    truncated: bool,
    created: Instant,
    entered: usize,
    busy_start: Option<Instant>,
    busy: Duration,
}

/// Install independently of console/file filters, which apply to output sinks.
/// It observes TRACE callsites but forwards only events in a live request that
/// the requesting client's own filter enables.
#[derive(Clone, Copy, Debug, Default)]
pub struct RequestTraceLayer;

impl<S> Layer<S> for RequestTraceLayer
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
{
    fn max_level_hint(&self) -> Option<tracing::level_filters::LevelFilter> {
        Some(tracing::level_filters::LevelFilter::TRACE)
    }

    fn on_new_span(
        &self,
        attributes: &tracing::span::Attributes<'_>,
        id: &Id,
        context: Context<'_, S>,
    ) {
        let Some(span) = context.span(id) else {
            return;
        };
        let inherited = span.parent().and_then(|parent| {
            parent
                .extensions()
                .get::<SpanCapture>()
                .map(|capture| capture.state.clone())
        });
        let mut visitor = Fields::default();
        let state = inherited.or_else(|| {
            if attributes.metadata().target() != REQUEST_TARGET
                || attributes.metadata().name() != "daemon_request"
            {
                return None;
            }
            attributes.record(&mut visitor);
            visitor.request_id.and_then(|request_id| {
                REQUESTS
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .get(&request_id)
                    .and_then(Weak::upgrade)
            })
        });
        let Some(state) = state else {
            return;
        };
        if !state.active.load(Ordering::Acquire) {
            return;
        }
        if visitor.request_id.is_none() {
            attributes.record(&mut visitor);
        }
        for filter in &state.filters {
            <EnvFilter as Layer<S>>::register_callsite(filter, attributes.metadata());
            filter.on_new_span(attributes, id, context.clone());
        }
        span.extensions_mut().insert(SpanCapture {
            state,
            fields: visitor.fields,
            truncated: visitor.truncated,
            created: Instant::now(),
            entered: 0,
            busy_start: None,
            busy: Duration::ZERO,
        });
    }

    fn on_record(&self, id: &Id, values: &tracing::span::Record<'_>, context: Context<'_, S>) {
        let Some(span) = context.span(id) else {
            return;
        };
        let mut extensions = span.extensions_mut();
        let Some(capture) = extensions.get_mut::<SpanCapture>() else {
            return;
        };
        for filter in &capture.state.filters {
            filter.on_record(id, values, context.clone());
        }
        let mut visitor = Fields::default();
        values.record(&mut visitor);
        for field in visitor.fields {
            if let Some(previous) = capture
                .fields
                .iter_mut()
                .find(|previous| previous.key == field.key)
            {
                *previous = field;
            } else if capture.fields.len() < MAX_REMOTE_LOG_FIELDS {
                capture.fields.push(field);
            } else {
                capture.truncated = true;
            }
        }
        capture.truncated |= visitor.truncated;
    }

    fn on_enter(&self, id: &Id, context: Context<'_, S>) {
        let Some(span) = context.span(id) else {
            return;
        };
        let mut extensions = span.extensions_mut();
        let Some(capture) = extensions.get_mut::<SpanCapture>() else {
            return;
        };
        for filter in &capture.state.filters {
            filter.on_enter(id, context.clone());
        }
        if capture.entered == 0 {
            capture.busy_start = Some(Instant::now());
        }
        capture.entered = capture.entered.saturating_add(1);
    }

    fn on_exit(&self, id: &Id, context: Context<'_, S>) {
        let Some(span) = context.span(id) else {
            return;
        };
        let mut extensions = span.extensions_mut();
        let Some(capture) = extensions.get_mut::<SpanCapture>() else {
            return;
        };
        for filter in &capture.state.filters {
            filter.on_exit(id, context.clone());
        }
        capture.entered = capture.entered.saturating_sub(1);
        if capture.entered == 0
            && let Some(start) = capture.busy_start.take()
        {
            capture.busy = capture.busy.saturating_add(start.elapsed());
        }
    }

    fn on_event(&self, event: &Event<'_>, context: Context<'_, S>) {
        let Some(scope) = context.event_scope(event) else {
            return;
        };
        let Some(state) = scope.from_root().find_map(|span| {
            span.extensions()
                .get::<SpanCapture>()
                .map(|capture| capture.state.clone())
        }) else {
            return;
        };
        let metadata = event.metadata();
        if metadata.fields().field("tracy.frame_mark").is_some()
            || state
                .filters
                .iter()
                .any(|filter| !filter.enabled(metadata, context.clone()))
        {
            return;
        }
        let mut visitor = Fields::default();
        event.record(&mut visitor);
        let mut record = source_event(&state, metadata, RemoteLogKind::Event);
        record.message = visitor
            .message
            .unwrap_or_else(|| bounded(metadata.name(), MAX_REMOTE_LOG_MESSAGE_BYTES).0);
        record.fields = visitor.fields;
        record.truncated |= visitor.truncated;
        record.spans = event_spans(event, &context, &mut record.truncated);
        state.publish(record);
    }

    fn on_close(&self, id: Id, context: Context<'_, S>) {
        let Some(span) = context.span(&id) else {
            return;
        };
        let Some((state, busy, elapsed, truncated)) =
            span.extensions().get::<SpanCapture>().map(|capture| {
                let busy = capture.busy.saturating_add(
                    capture
                        .busy_start
                        .map_or(Duration::ZERO, |start| start.elapsed()),
                );
                (
                    capture.state.clone(),
                    busy,
                    capture.created.elapsed(),
                    capture.truncated,
                )
            })
        else {
            return;
        };
        let metadata = span.metadata();
        if state
            .filters
            .iter()
            .all(|filter| filter.enabled(metadata, context.clone()))
        {
            let mut record = source_event(&state, metadata, RemoteLogKind::SpanClose);
            record.message = format!("{} closed", metadata.name());
            record.message = bounded(&record.message, MAX_REMOTE_LOG_MESSAGE_BYTES).0;
            record.busy_ns = Some(busy.as_nanos().min(u64::MAX as u128) as u64);
            record.idle_ns = Some(
                elapsed
                    .saturating_sub(busy)
                    .as_nanos()
                    .min(u64::MAX as u128) as u64,
            );
            record.truncated |= truncated;
            for ancestor in span.scope().from_root().take(MAX_REMOTE_LOG_SPANS + 1) {
                if record.spans.len() == MAX_REMOTE_LOG_SPANS {
                    record.truncated = true;
                    break;
                }
                record
                    .spans
                    .push(span_record(&ancestor, &mut record.truncated));
            }
            state.publish(record);
        }
        for filter in &state.filters {
            filter.on_close(id.clone(), context.clone());
        }
    }
}

fn source_event(
    state: &RequestState,
    metadata: &Metadata<'_>,
    kind: RemoteLogKind,
) -> RemoteLogEvent {
    let (target, target_truncated) = bounded(metadata.target(), MAX_REMOTE_LOG_METADATA_BYTES);
    let (file, file_truncated) = metadata
        .file()
        .map(|file| bounded(file, MAX_REMOTE_LOG_METADATA_BYTES))
        .map_or((None, false), |(file, truncated)| (Some(file), truncated));
    RemoteLogEvent {
        version: 1,
        request_id: state.request_id,
        timestamp_unix_ms: unix_ms(),
        level: match *metadata.level() {
            tracing::Level::TRACE => RemoteLogLevel::Trace,
            tracing::Level::DEBUG => RemoteLogLevel::Debug,
            tracing::Level::INFO => RemoteLogLevel::Info,
            tracing::Level::WARN => RemoteLogLevel::Warn,
            tracing::Level::ERROR => RemoteLogLevel::Error,
        },
        kind,
        target,
        file,
        line: metadata.line(),
        message: String::new(),
        fields: Vec::new(),
        spans: Vec::new(),
        busy_ns: None,
        idle_ns: None,
        truncated: target_truncated || file_truncated,
        dropped_events: 0,
    }
}

fn event_spans<S>(
    event: &Event<'_>,
    context: &Context<'_, S>,
    truncated: &mut bool,
) -> Vec<RemoteLogSpan>
where
    S: Subscriber + for<'lookup> LookupSpan<'lookup>,
{
    let mut spans = Vec::new();
    if let Some(scope) = context.event_scope(event) {
        for span in scope.from_root().take(MAX_REMOTE_LOG_SPANS + 1) {
            if spans.len() == MAX_REMOTE_LOG_SPANS {
                *truncated = true;
                break;
            }
            spans.push(span_record(&span, truncated));
        }
    }
    spans
}

fn span_record<S>(
    span: &tracing_subscriber::registry::SpanRef<'_, S>,
    truncated: &mut bool,
) -> RemoteLogSpan
where
    S: for<'lookup> LookupSpan<'lookup>,
{
    let metadata = span.metadata();
    let (name, cut_name) = bounded(metadata.name(), MAX_REMOTE_LOG_METADATA_BYTES);
    let (target, cut_target) = bounded(metadata.target(), MAX_REMOTE_LOG_METADATA_BYTES);
    let (file, cut_file) = metadata
        .file()
        .map(|file| bounded(file, MAX_REMOTE_LOG_METADATA_BYTES))
        .map_or((None, false), |(file, cut)| (Some(file), cut));
    let fields = span
        .extensions()
        .get::<SpanCapture>()
        .map(|capture| {
            *truncated |= capture.truncated;
            capture.fields.clone()
        })
        .unwrap_or_default();
    *truncated |= cut_name || cut_target || cut_file;
    RemoteLogSpan {
        name,
        target,
        file,
        line: metadata.line(),
        fields,
    }
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u64::MAX as u128) as u64
}

fn bounded(value: &str, maximum: usize) -> (String, bool) {
    let mut end = value.len().min(maximum);
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    (value[..end].to_owned(), end != value.len())
}

#[derive(Default)]
struct Fields {
    request_id: Option<u64>,
    message: Option<String>,
    fields: Vec<RemoteLogField>,
    truncated: bool,
}

impl Fields {
    fn record_value(&mut self, field: &Field, value: &str, already_truncated: bool) {
        let maximum = if field.name() == "message" {
            MAX_REMOTE_LOG_MESSAGE_BYTES
        } else {
            MAX_REMOTE_LOG_FIELD_BYTES
        };
        let (value, cut_value) = bounded(value, maximum);
        self.truncated |= already_truncated || cut_value;
        if field.name() == "message" {
            self.message = Some(value);
            return;
        }
        if self.fields.len() >= MAX_REMOTE_LOG_FIELDS {
            self.truncated = true;
            return;
        }
        let (key, cut_key) = bounded(field.name(), MAX_REMOTE_LOG_METADATA_BYTES);
        self.truncated |= cut_key;
        self.fields.push(RemoteLogField { key, value });
    }
}

impl Visit for Fields {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.record_value(field, value, false);
    }
    fn record_u64(&mut self, field: &Field, value: u64) {
        if field.name() == "daemon_request_id" {
            self.request_id = Some(value);
        }
        self.record_value(field, &value.to_string(), false);
    }
    fn record_i64(&mut self, field: &Field, value: i64) {
        self.record_value(field, &value.to_string(), false);
    }
    fn record_bool(&mut self, field: &Field, value: bool) {
        self.record_value(field, &value.to_string(), false);
    }
    fn record_f64(&mut self, field: &Field, value: f64) {
        self.record_value(field, &value.to_string(), false);
    }
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        let maximum = if field.name() == "message" {
            MAX_REMOTE_LOG_MESSAGE_BYTES
        } else {
            MAX_REMOTE_LOG_FIELD_BYTES
        };
        let mut writer = BoundedFormat {
            value: String::new(),
            maximum,
            truncated: false,
        };
        let _ = write!(writer, "{value:?}");
        self.record_value(field, &writer.value, writer.truncated);
    }
}

struct BoundedFormat {
    value: String,
    maximum: usize,
    truncated: bool,
}
impl fmt::Write for BoundedFormat {
    fn write_str(&mut self, value: &str) -> fmt::Result {
        let remaining = self.maximum.saturating_sub(self.value.len());
        let mut end = remaining.min(value.len());
        while !value.is_char_boundary(end) {
            end -= 1;
        }
        self.value.push_str(&value[..end]);
        self.truncated |= end != value.len();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_llm_core::remote_log::MAX_REMOTE_LOG_BYTES;
    use tracing_subscriber::prelude::*;

    fn drain(receiver: &mut mpsc::Receiver<RemoteLogEvent>) -> Vec<RemoteLogEvent> {
        std::iter::from_fn(|| receiver.try_recv().ok()).collect()
    }

    #[test]
    fn captures_only_its_request_and_preserves_debug_independently_of_console_filter() {
        let sink = tracing_subscriber::fmt::layer()
            .with_writer(std::io::sink)
            .with_filter(EnvFilter::new("warn"));
        let subscriber = tracing_subscriber::registry()
            .with(sink)
            .with(RequestTraceLayer);
        tracing::subscriber::with_default(subscriber, || {
            tracing::warn!("global private marker");
            let (first, mut first_rx) = RequestLogCapture::start("trace").unwrap();
            let (second, mut second_rx) = RequestLogCapture::start("warn").unwrap();
            {
                let _first = first.span().entered();
                let child = tracing::debug_span!("child", stage = "load");
                let _child = child.enter();
                tracing::debug!(bytes = 42, "first request marker");
                tracing::info!("first info marker");
            }
            {
                let _second = second.span().entered();
                tracing::debug!("second filtered marker");
                tracing::warn!("second request marker");
            }
            assert!(first.finish().is_none());
            assert!(second.finish().is_none());
            let first_events = drain(&mut first_rx);
            let second_events = drain(&mut second_rx);
            assert!(first_events.iter().any(|event| {
                event.message == "first request marker"
                    && event
                        .fields
                        .iter()
                        .any(|field| field.key == "bytes" && field.value == "42")
            }));
            assert!(
                first_events
                    .iter()
                    .any(|event| event.kind == RemoteLogKind::SpanClose && event.busy_ns.is_some())
            );
            assert!(
                !first_events
                    .iter()
                    .any(|event| event.message.contains("second")
                        || event.message.contains("global"))
            );
            assert_eq!(second_events.len(), 1);
            assert_eq!(second_events[0].message, "second request marker");
        });
    }

    #[test]
    fn a_slow_consumer_never_blocks_and_loss_has_an_explicit_summary() {
        tracing::subscriber::with_default(
            tracing_subscriber::registry().with(RequestTraceLayer),
            || {
                let (capture, mut receiver) = RequestLogCapture::start("trace").unwrap();
                {
                    let _span = capture.span().entered();
                    for number in 0..REQUEST_LOG_QUEUE_CAPACITY + 20 {
                        tracing::info!(number, "bounded fixture");
                    }
                }
                let summary = capture.finish().unwrap();
                assert_eq!(summary.kind, RemoteLogKind::Dropped);
                assert!(summary.dropped_events >= 20);
                assert_eq!(drain(&mut receiver).len(), REQUEST_LOG_QUEUE_CAPACITY);
            },
        );
    }

    #[test]
    fn bounds_unicode_debug_values_and_nested_span_payloads() {
        tracing::subscriber::with_default(
            tracing_subscriber::registry().with(RequestTraceLayer),
            || {
                let (capture, mut receiver) = RequestLogCapture::start("trace").unwrap();
                {
                    let _span = capture.span().entered();
                    let large = "🦀".repeat(MAX_REMOTE_LOG_BYTES);
                    tracing::info!(value = ?large, "oversized fixture");
                }
                let summary = capture.finish().unwrap();
                assert!(summary.truncated);
                for event in drain(&mut receiver) {
                    assert!(event.validate().is_ok());
                    assert!(
                        event
                            .fields
                            .iter()
                            .all(|field| field.value.len() <= MAX_REMOTE_LOG_FIELD_BYTES)
                    );
                }
            },
        );
    }

    #[test]
    fn nested_requests_and_explicit_worker_dispatches_keep_their_own_routes() {
        tracing::subscriber::with_default(
            tracing_subscriber::registry().with(RequestTraceLayer),
            || {
                let (outer, mut outer_rx) = RequestLogCapture::start("trace").unwrap();
                let outer_span = outer.span();
                let outer_entered = outer_span.enter();
                let (inner, mut inner_rx) = RequestLogCapture::start("trace").unwrap();
                let inner_span = inner.span();
                let dispatch = tracing::dispatcher::get_default(Clone::clone);
                std::thread::spawn(move || {
                    tracing::dispatcher::with_default(&dispatch, || {
                        let _inner = inner_span.enter();
                        tracing::info!("worker belongs to inner request");
                    });
                })
                .join()
                .unwrap();
                tracing::info!("caller belongs to outer request");
                inner.finish();
                drop(outer_entered);
                drop(outer_span);
                outer.finish();
                let outer_events = drain(&mut outer_rx);
                let inner_events = drain(&mut inner_rx);
                assert!(
                    outer_events
                        .iter()
                        .any(|event| event.message == "caller belongs to outer request")
                );
                assert!(
                    !outer_events
                        .iter()
                        .any(|event| event.message == "worker belongs to inner request")
                );
                assert!(
                    inner_events
                        .iter()
                        .any(|event| event.message == "worker belongs to inner request")
                );
                assert!(
                    !inner_events
                        .iter()
                        .any(|event| event.message == "caller belongs to outer request")
                );
            },
        );
    }

    #[test]
    fn filters_target_and_span_directives_in_the_source_context() {
        tracing::subscriber::with_default(
            tracing_subscriber::registry().with(RequestTraceLayer),
            || {
                let (capture, mut receiver) =
                    RequestLogCapture::start("off,[selected]=debug").unwrap();
                {
                    let _root = capture.span().entered();
                    tracing::debug!("outside selected");
                    let selected = tracing::debug_span!("selected");
                    let _selected = selected.enter();
                    tracing::debug!("inside selected");
                }
                capture.finish();
                let events = drain(&mut receiver);
                assert!(
                    events
                        .iter()
                        .any(|event| event.message == "inside selected")
                );
                assert!(
                    !events
                        .iter()
                        .any(|event| event.message == "outside selected")
                );
            },
        );
    }
}

static DAEMON_FILTER: OnceLock<String> = OnceLock::new();
/// Configure the standalone daemon's independent capture ceiling once.
pub fn configure_daemon_filter(value: &str) -> Result<()> {
    if value.len() > MAX_FILTER_BYTES {
        bail!("daemon diagnostic filter exceeds 4 KiB");
    }
    let _filter = EnvFilter::builder().with_regex(false).parse(value)?;
    DAEMON_FILTER
        .set(value.to_owned())
        .map_err(|_| eyre::eyre!("daemon capture filter already configured"))
}

#[cfg(test)]
mod ceiling_tests {
    use super::*;
    use tracing_subscriber::prelude::*;
    #[test]
    fn capture_ceiling_and_request_filters_intersect_semantically_in_source_context() {
        tracing::subscriber::with_default(
            tracing_subscriber::registry().with(RequestTraceLayer),
            || {
                let (capture, mut receiver) =
                    RequestLogCapture::start_with_ceiling("trace", "debug").unwrap();
                {
                    let _span = capture.span().entered();
                    tracing::trace!("ceiling rejects trace");
                    tracing::debug!("ceiling retains debug");
                }
                capture.finish();
                let events: Vec<_> = std::iter::from_fn(|| receiver.try_recv().ok()).collect();
                assert!(
                    events
                        .iter()
                        .any(|event| event.message == "ceiling retains debug")
                );
                assert!(
                    !events
                        .iter()
                        .any(|event| event.message == "ceiling rejects trace")
                );
                let (capture, mut receiver) =
                    RequestLogCapture::start_with_ceiling("off,[selected]=debug", "debug").unwrap();
                {
                    let _root = capture.span().entered();
                    tracing::debug!("outside source span");
                    let child = tracing::debug_span!("selected");
                    let _child = child.enter();
                    tracing::debug!("inside source span");
                }
                capture.finish();
                let events: Vec<_> = std::iter::from_fn(|| receiver.try_recv().ok()).collect();
                assert!(
                    events
                        .iter()
                        .any(|event| event.message == "inside source span")
                );
                assert!(
                    !events
                        .iter()
                        .any(|event| event.message == "outside source span")
                );
                let (capture, mut receiver) =
                    RequestLogCapture::start_with_ceiling("off", "trace").unwrap();
                {
                    let _span = capture.span().entered();
                    tracing::error!("disabled request");
                }
                capture.finish();
                assert!(receiver.try_recv().is_err());
            },
        );
    }
}
