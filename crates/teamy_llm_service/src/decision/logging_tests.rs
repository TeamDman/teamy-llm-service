//! Exercise the real request span before any artifact or GPU access.
use super::*;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};
use tracing_subscriber::fmt::format::FmtSpan;
#[derive(Clone, Default)]
struct Buffer(Arc<Mutex<Vec<u8>>>);
impl Write for Buffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
fn capture(filter: &str) -> String {
    let buffer = Buffer::default();
    let writer = buffer.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_ansi(false)
        .with_span_events(FmtSpan::CLOSE)
        .with_writer(move || writer.clone())
        .finish();
    let home = tempfile::tempdir().unwrap();
    let mut engine = DecisionEngine::new_in(tests::config(), AppHome(home.path().into())).unwrap();
    tracing::subscriber::with_default(subscriber, || {
        tracing::info!("lifecycle-marker");
        assert!(
            engine
                .evaluate_json(b"not JSON", CancellationToken::new())
                .is_err()
        );
    });
    assert!(!engine.has_loaded_artifacts());
    String::from_utf8(buffer.0.lock().unwrap().clone()).unwrap()
}
#[test]
fn decision_timing_is_debug_and_info_lifecycle_remains_visible() {
    let info = capture("info");
    let debug = capture("debug");
    assert!(info.contains("lifecycle-marker"));
    assert!(!info.contains("evaluate_json"));
    assert!(debug.contains("evaluate_json"));
    assert!(debug.contains("close"));
    assert!(debug.contains("time.busy"));
}
