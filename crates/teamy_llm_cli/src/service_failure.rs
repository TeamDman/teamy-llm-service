//! Safe service categories; service messages may contain input and must never be echoed.
use teamy_llm_core::{ServiceError, ServiceErrorKind};
pub(crate) fn message(error: &eyre::Report) -> Option<&'static str> {
    let error = error.downcast_ref::<ServiceError>()?;
    Some(match error.kind {
        ServiceErrorKind::ModelNotPrepared => {
            "[model-not-prepared] Required model artifacts are missing or incompatible; run teamy-llm decide model list, then teamy-llm model prepare --help"
        }
        ServiceErrorKind::GpuResourceExhausted => {
            "[gpu-resource-exhausted] GPU allocation or VRAM capacity check failed; inspect GPU memory usage. For parallel local invocations, use decide --daemon with an already running daemon to share resident weights"
        }
        ServiceErrorKind::BackendUnavailable => {
            "[backend-unavailable] Model provider/runtime failed; check teamy-llm doctor and model preparation status. Allocation exhaustion was not established"
        }
        ServiceErrorKind::InvalidRequest => {
            "[invalid-request] Provider rejected the request or options; check decide --help and supported model capabilities"
        }
        ServiceErrorKind::Timeout => {
            "[timeout] Model operation timed out; check the configured timeout and workload"
        }
        ServiceErrorKind::Cancelled => {
            "[cancelled] Command was cancelled; check cancellation or stop-after settings"
        }
        ServiceErrorKind::Internal => {
            "[internal] Service operation failed; capture diagnostic events with --log-file and check teamy-llm doctor"
        }
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn service_kinds_are_specific_without_exposing_messages() {
        for (kind, category) in [
            (ServiceErrorKind::ModelNotPrepared, "[model-not-prepared]"),
            (
                ServiceErrorKind::GpuResourceExhausted,
                "[gpu-resource-exhausted]",
            ),
            (
                ServiceErrorKind::BackendUnavailable,
                "[backend-unavailable]",
            ),
            (ServiceErrorKind::InvalidRequest, "[invalid-request]"),
            (ServiceErrorKind::Internal, "[internal]"),
        ] {
            let error = eyre::Report::new(ServiceError::new(
                kind,
                "FAKE_ARG_SECRET FAKE_ENV_SECRET out of memory",
            ))
            .wrap_err("FAKE_WRAPPER_SECRET");
            let output = message(&error).unwrap();
            assert!(output.starts_with(category));
            assert!(!output.contains("SECRET"));
            assert_eq!(
                output.contains("--daemon"),
                kind == ServiceErrorKind::GpuResourceExhausted
            );
        }
        assert_eq!(message(&eyre::eyre!("out of memory FAKE_SECRET")), None);
    }
}
