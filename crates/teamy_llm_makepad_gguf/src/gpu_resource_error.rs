//! Classification at the trusted backend boundary, never by scanning an arbitrary report.
use makepad_ai_llm::LlamaError;
#[derive(Debug)]
pub struct GpuResourceExhausted;
impl std::fmt::Display for GpuResourceExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GPU allocation or VRAM capacity check failed")
    }
}
impl std::error::Error for GpuResourceExhausted {}
pub(crate) fn classify(error: eyre::Report) -> eyre::Report {
    let exhausted = match error.downcast_ref::<LlamaError>() {
        // The pinned backend exposes CUDA errors as Format strings. Match only its
        // reviewed allocation sites and exact runtime memory-allocation error text.
        Some(LlamaError::Format(text)) => matches!(
            text.as_str(),
            "cuda arena alloc failed: out of memory"
                | "cuda weights region alloc failed: out of memory"
        ),
        Some(LlamaError::Unsupported(text)) => {
            text.starts_with("model needs ")
                && text.contains(" GiB device memory (")
                && text.contains(" GiB VRAM is free on ")
        }
        _ => false,
    };
    if exhausted {
        error.wrap_err(GpuResourceExhausted)
    } else {
        error
    }
}
#[must_use]
pub fn is_gpu_resource_exhausted(error: &eyre::Report) -> bool {
    error.downcast_ref::<GpuResourceExhausted>().is_some()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_backend_allocation_evidence_is_resource_exhaustion() {
        for text in [
            "cuda arena alloc failed: out of memory",
            "cuda weights region alloc failed: out of memory",
        ] {
            let error = classify(eyre::Report::new(LlamaError::Format(text.into())));
            assert!(is_gpu_resource_exhausted(&error.wrap_err("FAKE_SECRET")));
        }
        let budget = LlamaError::Unsupported("model needs 9.00 GiB device memory (+1.0 GiB reserve) but only 2.00 GiB of 12.00 GiB VRAM is free on FAKE_DEVICE_SECRET".into());
        assert!(is_gpu_resource_exhausted(&classify(eyre::Report::new(
            budget
        ))));
        for error in [
            eyre::eyre!("cuda arena alloc failed: out of memory"),
            eyre::Report::new(LlamaError::Format(
                "prompt says out of memory FAKE_SECRET".into(),
            )),
            eyre::Report::new(LlamaError::Format(
                "cuda arena alloc failed: invalid argument".into(),
            )),
            eyre::Report::new(LlamaError::Io(std::io::Error::other("out of memory"))),
        ] {
            assert!(!is_gpu_resource_exhausted(&classify(error)));
        }
    }
}
