use teamy_llm_core::GenerateResult;

/// Completed chat generation output and measurements returned by the blocking inference worker.
pub(crate) struct CtmpChatOutcome {
    pub(crate) result: GenerateResult,
    pub(crate) eval_nanos: Option<u64>,
    pub(crate) prompt_tokens: Option<u64>,
    pub(crate) model_maximum_context: Option<u64>,
    pub(crate) loaded_context: Option<u64>,
}
