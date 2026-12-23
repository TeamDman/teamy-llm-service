//! Retain only acknowledged successful prompt turns; decisions are independent.
use eyre::{Result, ensure};
use teamy_llm_core::{
    ChatMessage, ChatRole, GenerateConversation, GenerateRequest, GenerateResult,
};

#[derive(Default)]
pub(super) struct Conversation {
    messages: Vec<ChatMessage>,
}
impl Conversation {
    pub(super) fn prepare(&self, mut request: GenerateRequest) -> Result<GenerateRequest> {
        ensure!(
            self.messages.len() < 128,
            "Conversation has 64 turns; use /clear"
        );
        let bytes =
            self.messages.iter().map(|m| m.text.len()).sum::<usize>() + request.user_prompt.len();
        ensure!(
            bytes <= 1024 * 1024,
            "Conversation exceeds 1 MiB; use /clear"
        );
        request.conversation = Some(GenerateConversation {
            messages: self.messages.clone(),
            context_tokens: request.context_tokens.unwrap_or(8192),
        });
        Ok(request)
    }
    pub(super) fn complete(
        &mut self,
        user: String,
        result_json: &str,
        cancel_requested: bool,
        thinking: bool,
    ) -> Result<GenerateResult> {
        let result: GenerateResult = facet_json::from_str(result_json)?;
        if !cancel_requested {
            self.messages.push(ChatMessage {
                role: ChatRole::User,
                text: user,
            });
            self.messages.push(ChatMessage {
                role: ChatRole::Assistant,
                text: if thinking {
                    format!("<think>\n{}", result.generated_text)
                } else {
                    result.generated_text.clone()
                },
            });
        }
        Ok(result)
    }
    pub(super) fn clear(&mut self) {
        self.messages.clear();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_successful_uncancelled_reply_commits_a_pair() {
        let mut history = Conversation::default();
        let reply = facet_json::to_string(&GenerateResult {
            rendered_prompt: "fixture".into(),
            generated_token_ids: vec![],
            generated_text: "cobalt".into(),
        })
        .unwrap();
        history
            .complete("remember".into(), &reply, false, false)
            .unwrap();
        history
            .complete("cancelled".into(), &reply, true, false)
            .unwrap();
        assert!(
            history
                .complete("malformed".into(), "invalid", false, false)
                .is_err()
        );
        assert_eq!(history.messages.len(), 2);
        assert_eq!(history.messages[0].role, ChatRole::User);
        assert_eq!(history.messages[1].text, "cobalt");
        history.clear();
        assert!(history.messages.is_empty());
    }
}
