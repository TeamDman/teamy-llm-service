/// Receipt for output already emitted by an operation, including streaming output.
#[derive(Debug)]
pub struct CliOutput {
    /// Execution metadata, deliberately separate from serializable reports.
    pub elapsed_duration_warn_threshold: Option<std::time::Duration>,
}
impl CliOutput {
    #[must_use]
    pub const fn none(elapsed_duration_warn_threshold: Option<std::time::Duration>) -> Self {
        Self {
            elapsed_duration_warn_threshold,
        }
    }
}
