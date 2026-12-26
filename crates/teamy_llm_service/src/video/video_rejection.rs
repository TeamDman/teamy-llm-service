/// Controlled diagnostics at the guest boundary. Never pass a Python
/// traceback, model output or input text to an operator log or RPC error.
#[derive(Clone, Copy, Debug, Eq, PartialEq, facet::Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum VideoRejection {
    InvalidMedia,
    InvalidTime,
    ContextLimit,
}

impl VideoRejection {
    pub const fn message(self) -> &'static str {
        match self {
            Self::InvalidMedia => {
                "[video-media] check static PNG/JPEG, single-stream H.264 MP4, presentation times, image dimensions or I+P positions"
            }
            Self::InvalidTime => {
                "[video-time] supply nondecreasing session milliseconds within the exact timestamp range, or reset the context first"
            }
            Self::ContextLimit => {
                "[video-context] observation and answer reserve exceed the context. Shorten the input, reduce the answer budget or reset first"
            }
        }
    }
}
