//! Reviewed failure contexts. Neither Display nor Debug contains caller-controlled data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafeFailure {
    Configuration,
    InvalidInput,
    Video(&'static str),
    Runtime,
    #[cfg(delay_cublas)]
    CudaImports,
}
impl SafeFailure {
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::Configuration => {
                "[configuration] Cannot initialize configuration; check home/cache settings and command --help"
            }
            Self::Video(message) => message,
            Self::InvalidInput => {
                "[invalid-input] Invalid command options or request; check command --help and input format"
            }
            #[cfg(delay_cublas)]
            Self::CudaImports => concat!(
                "[runtime] Cannot load ",
                env!("TEAMY_CUBLAS_DLL"),
                " or its dependencies. Check CUDA toolkit compatibility and PATH"
            ),
            Self::Runtime => {
                "[runtime] Cannot initialize command runtime; check available system resources and diagnostic events"
            }
        }
    }
}
impl std::fmt::Display for SafeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}
impl std::error::Error for SafeFailure {}
/// Read typed context only. Unreviewed causes are never formatted for presentation.
#[must_use]
pub fn typed_failure_message(error: &eyre::Report) -> Option<&'static str> {
    error
        .downcast_ref::<SafeFailure>()
        .map(|context| context.message())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wrapped_secrets_never_reach_safe_presentation() {
        for context in [
            SafeFailure::Configuration,
            SafeFailure::InvalidInput,
            SafeFailure::Runtime,
        ] {
            let error =
                eyre::eyre!("FAKE_ARG_SECRET FAKE_ENV_SECRET out of memory").wrap_err(context);
            let message = typed_failure_message(&error).unwrap();
            assert!(!message.contains("SECRET"));
            assert_eq!(message, context.message());
        }
        assert_eq!(
            typed_failure_message(&eyre::eyre!("out of memory FAKE_SECRET")),
            None
        );
    }
}
