/// Public, fixed diagnostics for the optional worker. Never return a Python
/// traceback or a driver error containing host paths, prompts or model text.
#[derive(Clone, Copy, Debug, Eq, PartialEq, facet::Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum VideoBackendFailure {
    Disabled,
    Resident,
    Busy,
    Isolation,
    Assets,
    Model,
    Memory,
    Runtime,
    Cleanup,
}

impl VideoBackendFailure {
    pub const fn message(self) -> &'static str {
        match self {
            Self::Disabled => {
                "[video-disabled] OneVision is disabled. Supply --onevision-cache to serve or run locally"
            }
            Self::Resident => {
                "[video-resident] this runner already holds another model. Use an idle runner without prewarming"
            }
            Self::Busy => "[video-busy] another request owns this runner. Wait for it to finish",
            Self::Isolation => {
                "[video-isolation] check rootless Podman and the offline sandbox settings"
            }
            Self::Assets => {
                "[video-assets] staging failed. Verify the cache with scripts/onevision-assets.py verify --cache PATH and check WSL memory"
            }
            Self::Model => {
                "[video-model] OneVision initialization failed. Check the pinned image, WSL driver and BF16 CUDA support"
            }
            Self::Memory => {
                "[video-memory] OneVision ran out of memory. Check GPU and WSL availability and reduce context or input size"
            }
            Self::Cleanup => {
                "[video-cleanup] worker shutdown could not be confirmed. Check the runner log and Podman status before reusing the GPU"
            }
            Self::Runtime => {
                "[video-runtime] OneVision stopped during processing. Check the pinned runtime and retry with a fresh session"
            }
        }
    }

    pub fn matches(self, error: &super::ServiceError) -> bool {
        error.kind == super::ServiceErrorKind::BackendUnavailable && error.message == self.message()
    }

    /// Allow only exact reviewed messages through the existing ServiceError
    /// envelope. Unknown messages, including those from other daemon builds,
    /// must use the CLI's generic backend hint.
    pub fn safe_message(message: &str) -> Option<&'static str> {
        [
            Self::Disabled,
            Self::Resident,
            Self::Busy,
            Self::Isolation,
            Self::Assets,
            Self::Model,
            Self::Memory,
            Self::Runtime,
            Self::Cleanup,
        ]
        .into_iter()
        .map(Self::message)
        .find(|hint| *hint == message)
    }
}
