use facet::Facet;
use facet_json::RawJson;

/// Wire shape of a `<tool_call>{...}</tool_call>` JSON payload emitted by Qwen models.
#[derive(Debug, Facet)]
pub(crate) struct CtmpParsedToolCall {
    pub(crate) name: String,
    #[facet(default)]
    pub(crate) arguments: Option<RawJson<'static>>,
}
