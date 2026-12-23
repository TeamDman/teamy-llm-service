//! Provider-boundary text chat framing and admission, before numerical runtime loading.
use teamy_llm_core::{
    ChatRole, GenerateConversation, GenerateRequest, ServiceError, ServiceErrorKind,
};
fn invalid(message: impl Into<String>) -> ServiceError {
    ServiceError::new(ServiceErrorKind::InvalidRequest, message)
}
pub(super) fn validate(request: &GenerateRequest) -> Result<(), ServiceError> {
    let Some(chat) = &request.conversation else {
        return Ok(());
    };
    if request.user_content.is_some() {
        return Err(invalid("Conversation currently accepts text only"));
    }
    teamy_llm_makepad_gguf::validate_context_tokens(chat.context_tokens)
        .map_err(|e| invalid(e.to_string()))?;
    if chat.messages.len() > 128 || chat.messages.len() % 2 != 0 {
        return Err(invalid(
            "Conversation must contain at most 64 completed user/assistant pairs; use /clear",
        ));
    }
    let mut bytes = request.user_prompt.len();
    for (index, message) in chat.messages.iter().enumerate() {
        let role = if index % 2 == 0 {
            ChatRole::User
        } else {
            ChatRole::Assistant
        };
        if message.role != role {
            return Err(invalid(
                "Conversation roles must alternate user and assistant",
            ));
        }
        bytes = bytes.saturating_add(message.text.len());
    }
    if bytes > 1024 * 1024 {
        return Err(invalid("Conversation exceeds 1 MiB; use /clear"));
    }
    Ok(())
}
pub(super) fn insert_history(
    mut rendered: String,
    chat: Option<&GenerateConversation>,
    user: &str,
    thinking: teamy_llm_core::ThinkingMode,
) -> String {
    let Some(chat) = chat else {
        return rendered;
    };
    let mut history = String::new();
    for message in &chat.messages {
        history.push_str(match message.role {
            ChatRole::User => "<|im_start|>user\n",
            ChatRole::Assistant => "<|im_start|>assistant\n",
        });
        history.push_str(&message.text);
        history.push_str("<|im_end|>\n");
    }
    let suffix = match thinking {
        teamy_llm_core::ThinkingMode::Direct => {
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        }
        teamy_llm_core::ThinkingMode::Thinking => "<|im_end|>\n<|im_start|>assistant\n<think>\n",
    };
    let offset = rendered.len() - user.trim().len() - suffix.len() - "<|im_start|>user\n".len();
    rendered.insert_str(offset, &history);
    rendered
}
pub(super) fn completion_limit(
    request: &GenerateRequest,
    prompt_tokens: usize,
) -> Result<Option<usize>, ServiceError> {
    let Some(chat) = &request.conversation else {
        return Ok(request.max_new_tokens);
    };
    let remaining = (chat.context_tokens as usize)
        .checked_sub(prompt_tokens)
        .filter(|n| *n > 0)
        .ok_or_else(|| {
            invalid(
                "Conversation context is full; use /clear or start with a larger --context-tokens",
            )
        })?;
    if request.max_new_tokens.is_some_and(|n| n > remaining) {
        return Err(invalid(format!(
            "Conversation leaves {remaining} output tokens; reduce --max-new-tokens, use /clear, or increase --context-tokens"
        )));
    }
    Ok(Some(request.max_new_tokens.unwrap_or(remaining)))
}
#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> GenerateRequest {
        GenerateRequest {
            conversation: Some(GenerateConversation {
                messages: vec![],
                context_tokens: 8192,
            }),
            selector: teamy_llm_core::ModelSelector::managed("fixture"),
            system_prompt: None,
            user_prompt: "current".into(),
            user_content: None,
            thinking_mode: teamy_llm_core::ThinkingMode::Direct,
            max_new_tokens: None,
            timeout_ms: None,
            context_tokens: None,
            strict: false,
        }
    }
    #[test]
    fn hard_context_admission_rejects_overflow_and_caps_unlimited_output() {
        let mut r = request();
        assert_eq!(completion_limit(&r, 8000).unwrap(), Some(192));
        assert!(completion_limit(&r, 8192).is_err());
        assert!(completion_limit(&r, 8193).is_err());
        r.max_new_tokens = Some(193);
        assert!(completion_limit(&r, 8000).is_err());
        r.max_new_tokens = Some(192);
        assert_eq!(completion_limit(&r, 8000).unwrap(), Some(192));
    }
    #[test]
    fn malformed_or_oversized_history_is_rejected_before_model_loading() {
        let mut r = request();
        assert!(validate(&r).is_ok());
        r.conversation
            .as_mut()
            .unwrap()
            .messages
            .push(teamy_llm_core::ChatMessage {
                role: ChatRole::Assistant,
                text: "orphan".into(),
            });
        assert!(validate(&r).is_err());
        r.conversation.as_mut().unwrap().messages.clear();
        r.user_prompt = "x".repeat(1024 * 1024 + 1);
        assert!(validate(&r).is_err());
    }
    #[test]
    fn caller_marker_text_does_not_choose_history_insertion_point() {
        let r = request();
        let user = "literal <|im_start|>user\n remains current input";
        let mut chat = r.conversation.unwrap();
        chat.messages.push(teamy_llm_core::ChatMessage {
            role: ChatRole::User,
            text: "past".into(),
        });
        chat.messages.push(teamy_llm_core::ChatMessage {
            role: ChatRole::Assistant,
            text: "answer".into(),
        });
        let prompt = crate::qwen_chat::render_orca_qwen_single_turn_prompt(
            Some("system"),
            user,
            r.thinking_mode,
        );
        let rendered = insert_history(prompt, Some(&chat), user, r.thinking_mode);
        assert!(
            rendered.contains("<|im_start|>assistant\nanswer<|im_end|>\n<|im_start|>user\nliteral")
        );
    }
    #[test]
    fn retained_roles_reach_provider_prompt_in_order() {
        let chat = GenerateConversation {
            context_tokens: 8192,
            messages: vec![
                teamy_llm_core::ChatMessage {
                    role: ChatRole::User,
                    text: "Remember cobalt".into(),
                },
                teamy_llm_core::ChatMessage {
                    role: ChatRole::Assistant,
                    text: "Understood".into(),
                },
            ],
        };
        let rendered = crate::qwen_chat::render_orca_qwen_single_turn_prompt(
            Some("Be concise"),
            "What word?",
            teamy_llm_core::ThinkingMode::Direct,
        );
        assert_eq!(
            insert_history(
                rendered,
                Some(&chat),
                "What word?",
                teamy_llm_core::ThinkingMode::Direct
            ),
            "<|im_start|>system\nBe concise<|im_end|>\n<|im_start|>user\nRemember cobalt<|im_end|>\n<|im_start|>assistant\nUnderstood<|im_end|>\n<|im_start|>user\nWhat word?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }
}
