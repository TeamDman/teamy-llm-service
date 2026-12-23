//! Bounded text/image single-turn rendering for the pinned OrcaRouter Qwen3.8 template.
//!
//! Source: <https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored/blob/8cb32d72080f6a47bf34dc5adf8067daa6c63a31/tokenizer_config.json>.
//! This helper has no message-history, tools or video-input surface. It does not implement the
//! publisher's complete template or grant authority to execute generated text. Image placeholders
//! are represented as typed parts rather than parsed from rendered user text.

use teamy_llm_core::{ServiceError, ServiceErrorKind, ThinkingMode};
use teamy_llm_makepad_gguf::GgufPromptPart;

const DEFAULT_THINKING_INSTRUCTION: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";

/// Render system + user + assistant generation prefix with the publisher's default reasoning
/// effort. Direct mode corresponds to `enable_thinking=false`; Thinking corresponds to
/// `enable_thinking=true` with its default `reasoning_effort=xhigh`.
///
/// No default reasoning instruction is added in Direct mode. Caller-provided text is trimmed in
/// the same way as the bounded publisher-template fixtures; structural token text is not escaped.
pub(crate) fn render_orca_qwen_single_turn_prompt(
    system_prompt: Option<&str>,
    user_prompt: &str,
    thinking_mode: ThinkingMode,
) -> String {
    let mut prompt = single_turn_prefix(system_prompt, thinking_mode);
    prompt.push_str(user_prompt.trim());
    prompt.push_str(assistant_suffix(thinking_mode));
    prompt
}

fn single_turn_prefix(system_prompt: Option<&str>, thinking_mode: ThinkingMode) -> String {
    let system = system_prompt.map(str::trim).filter(|text| !text.is_empty());
    let thinking = matches!(thinking_mode, ThinkingMode::Thinking);
    let mut prompt = String::new();
    if thinking || system.is_some() {
        prompt.push_str("<|im_start|>system\n");
        if thinking {
            prompt.push_str(DEFAULT_THINKING_INSTRUCTION);
            if system.is_some() {
                prompt.push_str("\n\n");
            }
        }
        if let Some(system) = system {
            prompt.push_str(system);
        }
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>user\n");
    prompt
}

fn assistant_suffix(thinking_mode: ThinkingMode) -> &'static str {
    match thinking_mode {
        ThinkingMode::Direct => "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        ThinkingMode::Thinking => "<|im_end|>\n<|im_start|>assistant\n<think>\n",
    }
}

/// Frame typed user content with the publisher's single-turn envelope.
/// The full rendered content is trimmed at its outer text boundaries, while interior text
/// remains opaque. Every image receives server-owned vision markers in its sequence position.
pub(crate) fn render_orca_qwen_parts(
    system: Option<&str>,
    parts: Vec<GgufPromptPart>,
    thinking: ThinkingMode,
) -> Result<Vec<GgufPromptPart>, ServiceError> {
    if !parts
        .iter()
        .any(|part| matches!(part, GgufPromptPart::Image(_)))
    {
        let user = parts
            .into_iter()
            .filter_map(|part| match part {
                GgufPromptPart::Text(text) => Some(text),
                GgufPromptPart::Image(_) => None,
            })
            .collect::<String>();
        return Ok(vec![GgufPromptPart::Text(
            render_orca_qwen_single_turn_prompt(system, &user, thinking),
        )]);
    }
    const RESERVED: [&str; 3] = ["<|image_pad|>", "<|vision_start|>", "<|vision_end|>"];
    let has_reserved = |text: &str| RESERVED.iter().any(|marker| text.contains(marker));
    if system.is_some_and(has_reserved)
        || parts
            .iter()
            .any(|part| matches!(part, GgufPromptPart::Text(text) if has_reserved(text)))
    {
        return Err(ServiceError::new(
            ServiceErrorKind::InvalidRequest,
            "Mixed image prompts cannot contain reserved Qwen vision marker text; supply images as typed content",
        ));
    }

    let mut content = Vec::with_capacity(parts.len());
    for part in parts {
        match part {
            GgufPromptPart::Text(text) => append_text(&mut content, &text),
            image @ GgufPromptPart::Image(_) => content.push(image),
        }
    }
    trim_outer_text(&mut content);
    let mut framed = Vec::with_capacity(content.len() * 2 + 2);
    append_text(&mut framed, &single_turn_prefix(system, thinking));
    for part in content {
        match part {
            GgufPromptPart::Text(text) => append_text(&mut framed, &text),
            image @ GgufPromptPart::Image(_) => {
                append_text(&mut framed, "<|vision_start|>");
                framed.push(image);
                append_text(&mut framed, "<|vision_end|>");
            }
        }
    }
    append_text(&mut framed, assistant_suffix(thinking));
    Ok(framed)
}

fn append_text(parts: &mut Vec<GgufPromptPart>, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(GgufPromptPart::Text(previous)) = parts.last_mut() {
        previous.push_str(text);
    } else {
        parts.push(GgufPromptPart::Text(text.into()));
    }
}

fn trim_outer_text(parts: &mut Vec<GgufPromptPart>) {
    if let Some(GgufPromptPart::Text(text)) = parts.first_mut() {
        *text = text.trim_start().into();
        if text.is_empty() {
            parts.remove(0);
        }
    }
    if let Some(GgufPromptPart::Text(text)) = parts.last_mut() {
        *text = text.trim_end().into();
        if text.is_empty() {
            parts.pop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_THINKING_INSTRUCTION, render_orca_qwen_parts, render_orca_qwen_single_turn_prompt,
    };
    use teamy_llm_core::ThinkingMode;
    use teamy_llm_makepad_gguf::{GgufImageInput, GgufPromptPart};

    // Expected bytes were independently produced by the pinned publisher Jinja template through
    // Transformers5.0.0, not by this Rust renderer. qwen_chat_fixtures.json retains token arrays,
    // source hashes and reference provenance for the same four requests.
    const USER: &str = "  Hello, café and 日本語.\n";
    const SYSTEM: &str = "  You are concise.\n";

    #[test]
    fn direct_without_system_matches_publisher_fixture() {
        assert_eq!(
            render_orca_qwen_single_turn_prompt(None, USER, ThinkingMode::Direct),
            "<|im_start|>user\nHello, café and 日本語.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn direct_with_system_matches_publisher_fixture() {
        assert_eq!(
            render_orca_qwen_single_turn_prompt(Some(SYSTEM), USER, ThinkingMode::Direct),
            "<|im_start|>system\nYou are concise.<|im_end|>\n<|im_start|>user\nHello, café and 日本語.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn thinking_without_system_matches_publisher_default_xhigh_fixture() {
        assert_eq!(
            render_orca_qwen_single_turn_prompt(None, USER, ThinkingMode::Thinking),
            "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>\n<|im_start|>user\nHello, café and 日本語.<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn thinking_with_system_matches_publisher_default_xhigh_fixture() {
        assert_eq!(
            render_orca_qwen_single_turn_prompt(Some(SYSTEM), USER, ThinkingMode::Thinking),
            "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\nYou are concise.<|im_end|>\n<|im_start|>user\nHello, café and 日本語.<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn blank_system_is_absent_and_direct_mode_does_not_add_thinking_instruction() {
        for mode in [ThinkingMode::Direct, ThinkingMode::Thinking] {
            assert_eq!(
                render_orca_qwen_single_turn_prompt(Some(" \n\t"), USER, mode),
                render_orca_qwen_single_turn_prompt(None, USER, mode)
            );
        }
        assert!(
            !render_orca_qwen_single_turn_prompt(None, USER, ThinkingMode::Direct)
                .contains("Reasoning effort")
        );
    }

    fn image() -> GgufPromptPart {
        GgufPromptPart::Image(GgufImageInput {
            rgb: vec![0; 12],
            width: 2,
            height: 2,
        })
    }

    fn placeholder_text(parts: &[GgufPromptPart]) -> String {
        parts
            .iter()
            .map(|part| match part {
                GgufPromptPart::Text(text) => text.as_str(),
                GgufPromptPart::Image(_) => "<|image_pad|>",
            })
            .collect()
    }

    #[test]
    fn image_position_and_interior_whitespace_match_publisher_content_order() {
        let cases = [
            (
                vec![image(), GgufPromptPart::Text(" Describe it. \n".into())],
                "<|vision_start|><|image_pad|><|vision_end|> Describe it.",
            ),
            (
                vec![
                    GgufPromptPart::Text("  Before  ".into()),
                    image(),
                    GgufPromptPart::Text("  after \n".into()),
                ],
                "Before  <|vision_start|><|image_pad|><|vision_end|>  after",
            ),
            (
                vec![GgufPromptPart::Text("  Look: ".into()), image()],
                "Look: <|vision_start|><|image_pad|><|vision_end|>",
            ),
        ];
        for (content, expected_user) in cases {
            for mode in [ThinkingMode::Direct, ThinkingMode::Thinking] {
                let parts = render_orca_qwen_parts(None, content.clone(), mode).unwrap();
                assert_eq!(parts.len(), 3);
                let expected_prefix = match mode {
                    ThinkingMode::Direct => "<|im_start|>user\n".to_owned(),
                    ThinkingMode::Thinking => format!(
                        "<|im_start|>system\n{DEFAULT_THINKING_INSTRUCTION}<|im_end|>\n<|im_start|>user\n"
                    ),
                };
                let expected_suffix = match mode {
                    ThinkingMode::Direct => {
                        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    }
                    ThinkingMode::Thinking => "<|im_end|>\n<|im_start|>assistant\n<think>\n",
                };
                assert_eq!(
                    placeholder_text(&parts),
                    format!("{expected_prefix}{expected_user}{expected_suffix}")
                );
            }
        }
    }

    #[test]
    fn adjacent_images_have_individual_markers_and_merge_only_text() {
        let parts =
            render_orca_qwen_parts(Some(SYSTEM), vec![image(), image()], ThinkingMode::Direct)
                .unwrap();
        assert_eq!(parts.len(), 5);
        assert!(
            matches!(&parts[2], GgufPromptPart::Text(text) if text == "<|vision_end|><|vision_start|>")
        );
        assert_eq!(
            placeholder_text(&parts),
            "<|im_start|>system\nYou are concise.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn image_requests_reject_phantom_marker_text_but_legacy_text_remains_unchanged() {
        for marker in ["<|image_pad|>", "<|vision_start|>", "<|vision_end|>"] {
            assert!(
                render_orca_qwen_parts(
                    None,
                    vec![GgufPromptPart::Text(marker.into()), image()],
                    ThinkingMode::Direct
                )
                .is_err()
            );
            assert!(
                render_orca_qwen_parts(Some(marker), vec![image()], ThinkingMode::Thinking)
                    .is_err()
            );
            let plain = render_orca_qwen_parts(
                None,
                vec![GgufPromptPart::Text(marker.into())],
                ThinkingMode::Direct,
            )
            .unwrap();
            assert_eq!(
                placeholder_text(&plain),
                render_orca_qwen_single_turn_prompt(None, marker, ThinkingMode::Direct)
            );
        }
    }

    #[test]
    fn text_only_parts_preserve_all_existing_modes_and_system_fixtures() {
        for system in [None, Some(SYSTEM)] {
            for thinking in [ThinkingMode::Direct, ThinkingMode::Thinking] {
                let parts = render_orca_qwen_parts(
                    system,
                    vec![
                        GgufPromptPart::Text("  Hello, ".into()),
                        GgufPromptPart::Text("café and 日本語.\n".into()),
                    ],
                    thinking,
                )
                .unwrap();
                assert_eq!(parts.len(), 1);
                assert_eq!(
                    placeholder_text(&parts),
                    render_orca_qwen_single_turn_prompt(system, USER, thinking)
                );
            }
        }
    }
}
