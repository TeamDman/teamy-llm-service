use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use cloud_terrastodon_ctmp::{
    ModelBackendChatRequest, ModelBackendMessage, ModelBackendRole, ModelBackendToolCall,
    ModelBackendToolDefinition,
};
use eyre::{Result, WrapErr, bail, ensure};
use teamy_llm_core::{
    ChatMessage, ChatRole, GenerateContent, GenerateContentPart, GenerateConversation,
    GenerateRequest, ModelSelector, ThinkingMode,
};

use super::ctmp_parsed_tool_call::CtmpParsedToolCall;

/// A validated CTMP chat request translated into a [`GenerateRequest`].
pub(crate) struct TranslatedChatTurn {
    pub(crate) request: GenerateRequest,
    pub(crate) selector: ModelSelector,
    pub(crate) tools_offered: bool,
}

impl TranslatedChatTurn {
    /// Translate a CTMP [`ModelBackendChatRequest`] into a [`GenerateRequest`].
    pub(crate) fn from_request(
        request: &ModelBackendChatRequest,
        supports_tools: bool,
    ) -> Result<Self> {
        let model = request.model.trim();
        ensure!(
            !model.is_empty(),
            "chat request requires a model identifier"
        );
        ensure!(
            !request.messages.is_empty(),
            "chat request requires at least one message"
        );

        let requested_context = match request.context_tokens {
            Some(tokens) => {
                let context = u32::try_from(tokens)
                    .wrap_err("context_tokens exceeds addressable u32 range")?;
                teamy_llm_service::validate_context_tokens(context)?;
                Some(context)
            }
            None => None,
        };

        let mut system_sections = Vec::new();
        let mut turns: Vec<(ChatRole, String, Vec<String>)> = Vec::new();

        for message in &request.messages {
            match message.role {
                ModelBackendRole::System => {
                    let trimmed = message.content.trim();
                    if !trimmed.is_empty() {
                        system_sections.push(trimmed.to_owned());
                    }
                }
                ModelBackendRole::User => {
                    push_turn(
                        &mut turns,
                        ChatRole::User,
                        message.content.clone(),
                        message.images_base64.clone(),
                    );
                }
                ModelBackendRole::Assistant => {
                    ensure!(
                        message.images_base64.is_empty(),
                        "assistant messages cannot carry image attachments"
                    );
                    let rendered = render_assistant_history(message)?;
                    push_turn(&mut turns, ChatRole::Assistant, rendered, Vec::new());
                }
                ModelBackendRole::Tool => {
                    ensure!(
                        message.images_base64.is_empty(),
                        "tool messages cannot carry image attachments"
                    );
                    let rendered = render_tool_response(message)?;
                    push_turn(&mut turns, ChatRole::User, rendered, Vec::new());
                }
            }
        }

        let tools_offered = supports_tools && !request.tools.is_empty();
        if tools_offered {
            system_sections.push(render_tools_system_block(&request.tools)?);
        }

        ensure!(
            !turns.is_empty(),
            "chat request requires at least one user or tool message"
        );
        ensure!(
            turns
                .first()
                .is_some_and(|(role, _, _)| *role == ChatRole::User),
            "chat conversation must begin with a user message"
        );
        let Some((last_role, last_text, last_images)) = turns.pop() else {
            bail!("chat request requires at least one user or tool message");
        };
        ensure!(
            last_role == ChatRole::User,
            "chat request must end with a user or tool message"
        );

        let has_prior_images = turns.iter().any(|(_, _, images)| !images.is_empty());
        ensure!(
            !has_prior_images,
            "images in prior conversation turns are not supported yet"
        );

        let prior_messages: Vec<ChatMessage> = turns
            .into_iter()
            .map(|(role, text, _)| ChatMessage { role, text })
            .collect();

        let (user_prompt, user_content) = if last_images.is_empty() {
            ensure!(
                !last_text.is_empty(),
                "final user message must contain text or images"
            );
            (last_text, None)
        } else {
            ensure!(
                prior_messages.is_empty(),
                "Teamy LLM does not yet support images combined with multi-turn conversation history"
            );
            let mut parts = Vec::with_capacity(last_images.len() + 1);
            if !last_text.is_empty() {
                parts.push(GenerateContentPart::Text { text: last_text });
            }
            for (index, encoded) in last_images.iter().enumerate() {
                let data = BASE64_STANDARD
                    .decode(encoded.trim())
                    .wrap_err_with(|| format!("invalid base64 image at index {index}"))?;
                parts.push(GenerateContentPart::Image { data });
            }
            let content = GenerateContent { version: 1, parts };
            content
                .validate()
                .map_err(|message| eyre::eyre!("{message}"))?;
            (String::new(), Some(content))
        };

        let conversation = if prior_messages.is_empty() {
            None
        } else {
            Some(GenerateConversation {
                messages: prior_messages,
                context_tokens: requested_context
                    .unwrap_or(teamy_llm_service::DEFAULT_CONTEXT_TOKENS),
            })
        };

        let system_prompt = if system_sections.is_empty() {
            None
        } else {
            Some(system_sections.join("\n\n"))
        };

        let selector = ModelSelector::managed(model);
        let generate_request = GenerateRequest {
            conversation,
            selector: selector.clone(),
            system_prompt,
            user_prompt,
            user_content,
            thinking_mode: ThinkingMode::Direct,
            max_new_tokens: None,
            timeout_ms: None,
            context_tokens: requested_context,
            strict: false,
        };

        Ok(Self {
            request: generate_request,
            selector,
            tools_offered,
        })
    }
}

/// Parse optional `<think>...</think>` reasoning and `<tool_call>...</tool_call>`
/// payloads from an assistant generation into CTMP fields.
pub(crate) fn parse_assistant_output(
    raw: &str,
    tools_offered: bool,
) -> (String, Option<String>, Vec<ModelBackendToolCall>) {
    let (without_think, thinking) = extract_thinking(raw);
    if !tools_offered {
        return (without_think, thinking, Vec::new());
    }
    let (content, tool_calls) = extract_tool_calls(&without_think);
    (content, thinking, tool_calls)
}

fn push_turn(
    turns: &mut Vec<(ChatRole, String, Vec<String>)>,
    role: ChatRole,
    text: String,
    images: Vec<String>,
) {
    if let Some((prev_role, prev_text, prev_images)) = turns.last_mut()
        && *prev_role == role
    {
        if !text.is_empty() {
            if !prev_text.is_empty() {
                prev_text.push_str("\n\n");
            }
            prev_text.push_str(&text);
        }
        prev_images.extend(images);
        return;
    }
    turns.push((role, text, images));
}

fn render_assistant_history(message: &ModelBackendMessage) -> Result<String> {
    let mut rendered = message.content.clone();
    for call in &message.tool_calls {
        if !rendered.is_empty() && !rendered.ends_with('\n') {
            rendered.push('\n');
        }
        let encoded_name = facet_json::to_string(&call.name)?;
        let args = normalize_json_object(&call.arguments_json);
        rendered.push_str("<tool_call>\n{\"name\":");
        rendered.push_str(&encoded_name);
        rendered.push_str(",\"arguments\":");
        rendered.push_str(&args);
        rendered.push_str("}\n</tool_call>");
    }
    Ok(rendered)
}

fn render_tool_response(message: &ModelBackendMessage) -> Result<String> {
    let name = message.tool_name.as_deref().unwrap_or("tool");
    let encoded_name = facet_json::to_string(&name)?;
    let encoded_content = facet_json::to_string(&message.content)?;
    Ok(format!(
        "<tool_response>\n{{\"name\":{encoded_name},\"content\":{encoded_content}}}\n</tool_response>"
    ))
}

fn render_tools_system_block(tools: &[ModelBackendToolDefinition]) -> Result<String> {
    let mut block = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        let name = facet_json::to_string(&tool.name)?;
        let description = facet_json::to_string(&tool.description)?;
        let parameters = normalize_json_object(&tool.parameters_json);
        block.push_str("{\"type\":\"function\",\"function\":{\"name\":");
        block.push_str(&name);
        block.push_str(",\"description\":");
        block.push_str(&description);
        block.push_str(",\"parameters\":");
        block.push_str(&parameters);
        block.push_str("}}\n");
    }
    block.push_str(
        "</tools>\n\nFor each function call, return a JSON object with function name and arguments \
         within <tool_call></tool_call> XML tags:\n<tool_call>\n\
         {\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
    );
    Ok(block)
}

fn normalize_json_object(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        trimmed.to_owned()
    } else {
        "{}".to_owned()
    }
}

fn extract_thinking(raw: &str) -> (String, Option<String>) {
    const OPEN: &str = "<think>";
    const CLOSE: &str = "</think>";
    let Some(start) = raw.find(OPEN) else {
        return (raw.to_owned(), None);
    };
    let after_open = start + OPEN.len();
    let Some(rel_end) = raw[after_open..].find(CLOSE) else {
        return (raw.to_owned(), None);
    };
    let end = after_open + rel_end;
    let thought = raw[after_open..end].trim();
    let mut remainder = String::with_capacity(raw.len());
    remainder.push_str(&raw[..start]);
    remainder.push_str(&raw[end + CLOSE.len()..]);
    let thinking = (!thought.is_empty()).then(|| thought.to_owned());
    (remainder.trim_start_matches('\n').to_owned(), thinking)
}

fn extract_tool_calls(raw: &str) -> (String, Vec<ModelBackendToolCall>) {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";

    let mut content = String::with_capacity(raw.len());
    let mut tool_calls = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel_start) = raw[cursor..].find(OPEN) {
        let start = cursor + rel_start;
        let payload_start = start + OPEN.len();
        let Some(rel_end) = raw[payload_start..].find(CLOSE) else {
            break;
        };
        let payload_end = payload_start + rel_end;
        let payload = raw[payload_start..payload_end].trim();

        if let Some(call) = parse_single_tool_call(payload, tool_calls.len()) {
            content.push_str(&raw[cursor..start]);
            tool_calls.push(call);
            cursor = payload_end + CLOSE.len();
        } else {
            content.push_str(&raw[cursor..payload_end + CLOSE.len()]);
            cursor = payload_end + CLOSE.len();
        }
    }
    content.push_str(&raw[cursor..]);
    if !tool_calls.is_empty() {
        content = content.trim().to_owned();
    }
    (content, tool_calls)
}

fn parse_single_tool_call(payload: &str, index: usize) -> Option<ModelBackendToolCall> {
    let parsed: CtmpParsedToolCall = match facet_json::from_str(payload) {
        Ok(parsed) => parsed,
        Err(error) => {
            tracing::warn!(
                error = %error,
                "ignoring malformed <tool_call> JSON emitted by model"
            );
            return None;
        }
    };
    let name = parsed.name.trim();
    if name.is_empty() {
        return None;
    }
    let arguments_json = match parsed.arguments {
        None => "{}".to_owned(),
        Some(raw) => {
            let trimmed = raw.as_ref().trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                trimmed.to_owned()
            } else {
                match facet_json::from_str::<String>(trimmed) {
                    Ok(unwrapped) => {
                        let inner = unwrapped.trim();
                        if inner.starts_with('{') && inner.ends_with('}') {
                            inner.to_owned()
                        } else {
                            tracing::warn!(
                                tool = name,
                                "ignoring <tool_call> whose stringified arguments are not a JSON object"
                            );
                            return None;
                        }
                    }
                    Err(error) => {
                        tracing::warn!(
                            tool = name,
                            error = %error,
                            "ignoring <tool_call> with non-object arguments JSON"
                        );
                        return None;
                    }
                }
            }
        }
    };
    Some(ModelBackendToolCall {
        id: Some(format!("call_{}", index + 1)),
        name: name.to_owned(),
        arguments_json,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(role: ModelBackendRole, content: &str) -> ModelBackendMessage {
        ModelBackendMessage {
            role,
            content: content.into(),
            thinking: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            images_base64: Vec::new(),
        }
    }

    #[test]
    fn translates_single_and_multi_turn_messages_system_tools_and_context() {
        let req = ModelBackendChatRequest {
            model: "qwopus-3.5-9b-coder-q4-k-m".into(),
            messages: vec![
                message(ModelBackendRole::System, "Be concise."),
                message(ModelBackendRole::User, "List files"),
                ModelBackendMessage {
                    role: ModelBackendRole::Assistant,
                    content: String::new(),
                    thinking: None,
                    tool_calls: vec![ModelBackendToolCall {
                        id: Some("call_1".into()),
                        name: "shell".into(),
                        arguments_json: r#"{"cmd":"ls"}"#.into(),
                    }],
                    tool_call_id: None,
                    tool_name: None,
                    images_base64: Vec::new(),
                },
                ModelBackendMessage {
                    role: ModelBackendRole::Tool,
                    content: "Cargo.toml".into(),
                    thinking: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some("call_1".into()),
                    tool_name: Some("shell".into()),
                    images_base64: Vec::new(),
                },
            ],
            tools: vec![ModelBackendToolDefinition {
                name: "shell".into(),
                description: "Run a shell command".into(),
                parameters_json: r#"{"type":"object"}"#.into(),
            }],
            context_tokens: Some(16_384),
        };

        let translated = TranslatedChatTurn::from_request(&req, true).unwrap();
        assert!(translated.tools_offered);
        assert_eq!(
            translated.selector.model.as_deref(),
            Some("qwopus-3.5-9b-coder-q4-k-m")
        );
        let system = translated.request.system_prompt.as_deref().unwrap();
        assert!(system.contains("Be concise."));
        assert!(system.contains("<tools>"));
        assert!(system.contains("\"name\":\"shell\""));

        let conversation = translated.request.conversation.as_ref().unwrap();
        assert_eq!(conversation.context_tokens, 16_384);
        assert_eq!(conversation.messages.len(), 2);
        assert_eq!(conversation.messages[0].role, ChatRole::User);
        assert_eq!(conversation.messages[0].text, "List files");
        assert_eq!(conversation.messages[1].role, ChatRole::Assistant);
        assert!(conversation.messages[1].text.contains("<tool_call>"));
        assert!(translated.request.user_prompt.contains(
            "<tool_response>\n{\"name\":\"shell\",\"content\":\"Cargo.toml\"}\n</tool_response>"
        ));
    }

    #[test]
    fn parses_thinking_and_tool_calls_from_assistant_output() {
        let raw = "<think>\nCheck tools first.\n</think>\nInspecting workspace.\n\
                   <tool_call>\n{\"name\": \"cloud_terrastodon_shell\", \"arguments\": {\"command\": \"help list --short\"}}\n</tool_call>";
        let (content, thinking, tool_calls) = parse_assistant_output(raw, true);
        assert_eq!(thinking.as_deref(), Some("Check tools first."));
        assert_eq!(content, "Inspecting workspace.");
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].id.as_deref(), Some("call_1"));
        assert_eq!(tool_calls[0].name, "cloud_terrastodon_shell");
        assert_eq!(
            tool_calls[0].arguments_json,
            r#"{"command": "help list --short"}"#
        );
    }

    #[test]
    fn rejects_empty_messages_and_invalid_context_bounds() {
        let empty = ModelBackendChatRequest {
            model: "demo".into(),
            messages: Vec::new(),
            tools: Vec::new(),
            context_tokens: None,
        };
        assert!(TranslatedChatTurn::from_request(&empty, false).is_err());

        let zero_ctx = ModelBackendChatRequest {
            model: "demo".into(),
            messages: vec![message(ModelBackendRole::User, "hello")],
            tools: Vec::new(),
            context_tokens: Some(0),
        };
        assert!(TranslatedChatTurn::from_request(&zero_ctx, false).is_err());
    }
}
