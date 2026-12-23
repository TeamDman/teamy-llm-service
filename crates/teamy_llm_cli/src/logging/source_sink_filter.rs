//! Apply source target/level directives at each replay sink. Live source span
//! conditions are evaluated by daemon capture, not reconstructed from strings.
use tracing::{
    Event, Metadata, Subscriber,
    field::{Field, Visit},
    span,
};
use tracing_subscriber::{
    EnvFilter,
    layer::{Context, Filter},
};
pub(super) struct SourceSinkFilter {
    filter: EnvFilter,
    stderr: bool,
}
impl SourceSinkFilter {
    pub(super) fn new(filter: EnvFilter, stderr: bool) -> Self {
        Self { filter, stderr }
    }
    fn keep(&self, meta: &Metadata<'_>) -> bool {
        meta.fields().field("tracy.frame_mark").is_none()
            && !(self.stderr && meta.target() == "teamy::failure_file")
    }
}
impl<S: Subscriber> Filter<S> for SourceSinkFilter {
    fn enabled(&self, meta: &Metadata<'_>, ctx: &Context<'_, S>) -> bool {
        self.keep(meta)
            && (super::source_authorized_replay(meta) || self.filter.enabled(meta, ctx.clone()))
    }
    fn callsite_enabled(&self, meta: &'static Metadata<'static>) -> tracing::subscriber::Interest {
        if !self.keep(meta) {
            tracing::subscriber::Interest::never()
        } else if super::source_authorized_replay(meta) {
            tracing::subscriber::Interest::sometimes()
        } else {
            <EnvFilter as Filter<S>>::callsite_enabled(&self.filter, meta)
        }
    }
    fn event_enabled(&self, event: &Event<'_>, ctx: &Context<'_, S>) -> bool {
        if !super::source_authorized_replay(event.metadata()) {
            return true;
        }
        #[derive(Default)]
        struct Source {
            target: Option<String>,
            span_close: bool,
        }
        impl Visit for Source {
            fn record_str(&mut self, field: &Field, value: &str) {
                match field.name() {
                    "daemon_target" | "worker_target" => self.target = Some(value.to_owned()),
                    "daemon_kind" => self.span_close = value == "SpanClose",
                    _ => {}
                }
            }
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                if field.name() == "daemon_target" || field.name() == "worker_target" {
                    self.target = Some(format!("{value:?}"));
                } else if field.name() == "daemon_kind" {
                    self.span_close = format!("{value:?}") == "SpanClose";
                }
            }
            fn record_bool(&mut self, field: &Field, value: bool) {
                if field.name() == "worker_span_close" {
                    self.span_close = value;
                }
            }
        }
        let mut source = Source::default();
        event.record(&mut source);
        // Keep profiling receipts in independently filtered files. Ordinary
        // INFO updates and warnings still reach stderr, including in the TUI.
        if self.stderr && source.span_close {
            return false;
        }
        // The worker carries its validated source target from the first chunk.
        // Formatted span scopes and continuation text are not source metadata.
        let target = source
            .target
            .as_deref()
            .unwrap_or(event.metadata().target());
        let original = Metadata::new(
            event.metadata().name(),
            target,
            *event.metadata().level(),
            None,
            None,
            None,
            tracing::field::FieldSet::new(&[], event.metadata().callsite()),
            tracing::metadata::Kind::EVENT,
        );
        self.filter.enabled(&original, ctx.clone())
    }
    fn max_level_hint(&self) -> Option<tracing::level_filters::LevelFilter> {
        Some(tracing::level_filters::LevelFilter::TRACE)
    }
    fn on_new_span(&self, attrs: &span::Attributes<'_>, id: &span::Id, ctx: Context<'_, S>) {
        self.filter.on_new_span(attrs, id, ctx);
    }
    fn on_record(&self, id: &span::Id, values: &span::Record<'_>, ctx: Context<'_, S>) {
        self.filter.on_record(id, values, ctx);
    }
    fn on_enter(&self, id: &span::Id, ctx: Context<'_, S>) {
        self.filter.on_enter(id, ctx);
    }
    fn on_exit(&self, id: &span::Id, ctx: Context<'_, S>) {
        self.filter.on_exit(id, ctx);
    }
    fn on_close(&self, id: span::Id, ctx: Context<'_, S>) {
        self.filter.on_close(id, ctx);
    }
}
