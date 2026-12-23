//! Single-label finite-choice scoring through the resident language model.
use eyre::{Result, ensure, eyre};
use facet::Facet;
use teamy_llm_burn_qwen35::model::ORCA_QWEN_MODEL_NAME;
use teamy_llm_core::finite_choice::{
    BackendCapabilities, ChoiceContent, ContentCapabilities, FiniteChoiceCapabilities,
    FiniteChoiceRequest, FiniteChoiceResult, VisualFormat,
};
use teamy_llm_core::{GenerateContent, GenerateContentPart, ModelSelector};

use super::{
    DecideOutput, DecisionConfig, DecisionDevice, DecisionModel, DecisionProvider, decode_request,
};

pub(super) fn validate_config(config: &DecisionConfig) -> Result<()> {
    ensure!(
        config.provider != DecisionProvider::Onnx,
        "The Qwen model requires --provider qwen or native, not ONNX"
    );
    ensure!(
        config.device == DecisionDevice::Cuda,
        "Qwen decisions require --device cuda"
    );
    ensure!(
        config.model_dir.is_none(),
        "Qwen decisions use a managed named --model; --model-dir applies to Julia"
    );
    ensure!(
        config.runtime_library.is_none()
            && !config.allow_cpu_fallback
            && config.profile_prefix.is_none(),
        "ONNX runtime, fallback and profiling options do not apply to Qwen"
    );
    ensure!(
        !config.include_encoding,
        "--include-encoding exposes Julia arrays; Qwen JSON always includes label token metadata"
    );
    ensure!(
        config.context_tokens != Some(0),
        "--context-tokens must be at least 1"
    );
    Ok(())
}

pub fn is_qwen_request(config: &DecisionConfig, bytes: &[u8]) -> Result<bool> {
    let wire = decode_request(bytes)?;
    let named_qwen = config
        .model
        .as_deref()
        .or(wire.model.as_deref())
        .map(DecisionModel::resolve)
        .transpose()?
        == Some(DecisionModel::Qwen);
    if named_qwen || config.provider == DecisionProvider::Qwen {
        validate_config(config)?;
        return Ok(true);
    }
    Ok(false)
}

#[derive(Debug, Clone, Facet)]
#[facet(rename_all = "kebab-case")]
pub struct QwenDecisionLabel {
    pub option_id: String,
    pub label: String,
    pub token_id: usize,
}

#[derive(Debug, Clone, Facet)]
#[facet(rename_all = "kebab-case")]
pub struct QwenDecisionEncoding {
    /// Probabilities are softmax over these label logits only, at unit temperature.
    pub scoring_method: String,
    pub labels: Vec<QwenDecisionLabel>,
    pub image_token_count: usize,
}

pub struct PreparedQwenDecision {
    pub model: String,
    pub question: String,
    pub content: GenerateContent,
    pub labels: Vec<String>,
    request: FiniteChoiceRequest,
}

pub(super) fn capabilities() -> BackendCapabilities {
    let content = ContentCapabilities {
        text: true,
        visual_formats: vec![VisualFormat::Png, VisualFormat::Jpeg],
    };
    BackendCapabilities {
        text_generation: true,
        finite_choice: Some(FiniteChoiceCapabilities {
            min_options: 2,
            max_options: 20,
            input: content.clone(),
            options: content,
        }),
    }
}

fn literal_content(content: &ChoiceContent) -> Result<GenerateContent> {
    let mut parts = Vec::new();
    if let Some(text) = &content.text {
        parts.push(GenerateContentPart::Text { text: text.clone() });
    }
    for visual in &content.visuals {
        ensure!(
            matches!(visual.format, VisualFormat::Png | VisualFormat::Jpeg),
            "Qwen decisions accept encoded PNG/JPEG images"
        );
        parts.push(GenerateContentPart::Image {
            data: visual.bytes.clone(),
        });
    }
    let content = GenerateContent { version: 1, parts };
    content.validate().map_err(|message| eyre!(message))?;
    Ok(content)
}

fn contract_content(content: &GenerateContent) -> ChoiceContent {
    // Ordered image acquisition/decoding has its own contract. The generic result
    // guard needs IDs and option order, and does not consume image bytes again.
    let text = content
        .parts
        .iter()
        .filter_map(|part| match part {
            GenerateContentPart::Text { text } => Some(text.as_str()),
            GenerateContentPart::Image { .. } => None,
        })
        .collect::<String>();
    ChoiceContent::text(if text.is_empty() {
        "[image content]".to_owned()
    } else {
        text
    })
}

pub fn prepare_qwen_request(config: &DecisionConfig, bytes: &[u8]) -> Result<PreparedQwenDecision> {
    config.validate()?;
    validate_config(config)?;
    let wire = decode_request(bytes)?;
    let model = config
        .model
        .clone()
        .or(wire.model)
        .unwrap_or_else(|| ORCA_QWEN_MODEL_NAME.to_owned());
    ensure!(
        DecisionModel::resolve(&model)? == DecisionModel::Qwen,
        "--model {model} requires --provider native or onnx; run `teamy-llm decide model list`"
    );
    let model = ORCA_QWEN_MODEL_NAME.to_owned();
    let question = config
        .question
        .clone()
        .or(wire.question)
        .unwrap_or_else(|| "Which option should be chosen?".to_owned());
    ensure!(
        !question.trim().is_empty(),
        "decision question must not be empty"
    );
    let input = match wire.input_content {
        Some(content) => {
            content.validate().map_err(|message| eyre!(message))?;
            content
        }
        None => literal_content(&wire.input)?,
    };
    let mut options = wire.options;
    let mut option_contents = Vec::with_capacity(options.len());
    for option in &mut options {
        let matches = wire
            .option_contents
            .iter()
            .filter(|content| content.option_id == option.id)
            .collect::<Vec<_>>();
        ensure!(
            matches.len() <= 1,
            "duplicate typed content for option {}",
            option.id
        );
        let content = if let Some(typed) = matches.first() {
            typed.content.validate().map_err(|message| eyre!(message))?;
            typed.content.clone()
        } else {
            literal_content(&option.content)?
        };
        option.content = contract_content(&content);
        option_contents.push(content);
    }
    ensure!(
        wire.option_contents
            .iter()
            .all(|content| options.iter().any(|option| option.id == content.option_id)),
        "typed option content must reference an existing option ID"
    );
    let request = FiniteChoiceRequest {
        selector: ModelSelector {
            model: Some(model.clone()),
            model_dir: None,
        },
        input: contract_content(&input),
        options,
    };
    request.validate_for(&capabilities())?;
    let labels = (0..request.options.len())
        .map(|index| ((b'A' + index as u8) as char).to_string())
        .collect::<Vec<_>>();
    let mut parts = vec![GenerateContentPart::Text {
        text: format!(
            "Choose the best option for the following input.\nQuestion: {question}\n\nInput:\n"
        ),
    }];
    parts.extend(input.parts);
    parts.push(GenerateContentPart::Text {
        text: "\n\nOptions:\n".into(),
    });
    for (label, content) in labels.iter().zip(option_contents) {
        parts.push(GenerateContentPart::Text {
            text: format!("\n{label}: "),
        });
        parts.extend(content.parts);
    }
    parts.push(GenerateContentPart::Text {
        text: format!("\n\nAnswer with exactly one option label from {}. Output the label only, with no explanation.", labels.join(", ")),
    });
    let content = GenerateContent { version: 1, parts };
    // Enforce limits over input and every option together, including repeated images.
    content.validate().map_err(|message| eyre!(message))?;
    Ok(PreparedQwenDecision {
        model,
        question,
        content,
        labels,
        request,
    })
}

impl PreparedQwenDecision {
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        self,
        logits: Vec<f64>,
        label_token_ids: Vec<usize>,
        prompt_token_count: usize,
        image_token_count: usize,
        load_ms: f64,
        inference_ms: Vec<f64>,
    ) -> Result<DecideOutput> {
        ensure!(
            label_token_ids.len() == self.labels.len(),
            "label token count must equal option count"
        );
        ensure!(
            label_token_ids
                .iter()
                .enumerate()
                .all(|(index, id)| !label_token_ids[..index].contains(id)),
            "option labels must map to distinct single tokens"
        );
        let validated = self.request.validate_for(&capabilities())?;
        let result = FiniteChoiceResult::from_logits(&validated, logits)?;
        result.validate(&validated)?;
        let best_option_id = result
            .best_option()
            .ok_or_else(|| eyre!("empty decision result"))?
            .option_id
            .clone();
        let labels = self
            .request
            .options
            .iter()
            .zip(self.labels)
            .zip(label_token_ids)
            .map(|((option, label), token_id)| QwenDecisionLabel {
                option_id: option.id.clone(),
                label,
                token_id,
            })
            .collect();
        Ok(DecideOutput {
            version: 1,
            task: "finite-choice".into(),
            model: self.model,
            provider: "qwen".into(),
            device: "cuda".into(),
            question: self.question,
            encoding_policy: None,
            token_count: prompt_token_count,
            option_count: self.request.options.len(),
            load_ms,
            inference_ms,
            best_option_id,
            result,
            encoding: None,
            onnx_audit: None,
            native_metadata: None,
            profiling_file: None,
            qwen_encoding: Some(QwenDecisionEncoding {
                scoring_method: "restricted-single-token-label-softmax".into(),
                labels,
                image_token_count,
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{DecideRequest, DecisionOptionContent, validate_request};
    use super::*;

    fn config() -> DecisionConfig {
        let mut config = super::super::tests::config();
        config.provider = DecisionProvider::Qwen;
        config.device = DecisionDevice::Cuda;
        config.model = Some(ORCA_QWEN_MODEL_NAME.into());
        config
    }

    fn request() -> DecideRequest {
        decode_request(super::super::tests::request("source").as_bytes()).unwrap()
    }

    #[test]
    fn model_name_infers_qwen_and_invalid_devices_fail_before_loading() {
        let mut config = config();
        config.provider = DecisionProvider::Native;
        let bytes = facet_json::to_string(&request()).unwrap();
        assert!(is_qwen_request(&config, bytes.as_bytes()).unwrap());
        config.device = DecisionDevice::Cpu;
        assert!(is_qwen_request(&config, bytes.as_bytes()).is_err());
        config.device = DecisionDevice::Cuda;
        config.provider = DecisionProvider::Onnx;
        assert!(is_qwen_request(&config, bytes.as_bytes()).is_err());
    }

    #[test]
    fn decision_content_retains_images_in_input_and_option_order() {
        let mut wire = request();
        wire.input_content = Some(GenerateContent {
            version: 1,
            parts: vec![GenerateContentPart::Image { data: vec![1] }],
        });
        wire.option_contents.push(DecisionOptionContent {
            option_id: "second".into(),
            content: GenerateContent {
                version: 1,
                parts: vec![
                    GenerateContentPart::Text {
                        text: "other".into(),
                    },
                    GenerateContentPart::Image { data: vec![2] },
                ],
            },
        });
        let bytes = facet_json::to_string(&wire).unwrap();
        let prepared = prepare_qwen_request(&config(), bytes.as_bytes()).unwrap();
        assert_eq!(prepared.labels, ["A", "B"]);
        assert_eq!(
            prepared
                .content
                .parts
                .iter()
                .filter_map(|part| match part {
                    GenerateContentPart::Image { data } => Some(data.as_slice()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            [&[1_u8][..], &[2_u8][..]]
        );
        assert!(validate_request(&super::super::tests::config(), bytes.as_bytes()).is_err());
    }

    #[test]
    fn scores_preserve_ids_and_report_restricted_label_probabilities() {
        let bytes = facet_json::to_string(&request()).unwrap();
        let prepared = prepare_qwen_request(&config(), bytes.as_bytes()).unwrap();
        let output = prepared
            .finish(vec![3_f64.ln(), 0.0], vec![11, 12], 42, 0, 0.0, vec![2.0])
            .unwrap();
        assert_eq!(output.best_option_id, "first");
        assert_eq!(output.result.scores[1].option_id, "second");
        assert!((output.result.scores[0].probability - 0.75).abs() < 1e-6);
        assert!(output.encoding_policy.is_none() && output.encoding.is_none());
        let encoding = output.qwen_encoding.unwrap();
        assert_eq!(encoding.labels[1].token_id, 12);
        assert_eq!(
            encoding.scoring_method,
            "restricted-single-token-label-softmax"
        );
        let prepared = prepare_qwen_request(&config(), bytes.as_bytes()).unwrap();
        assert!(
            prepared
                .finish(vec![0.0, 0.0], vec![11, 11], 42, 0, 0.0, vec![2.0])
                .is_err()
        );
    }

    #[test]
    fn aggregate_image_limit_and_unknown_option_content_fail_before_loading() {
        let mut wire = request();
        wire.input_content = Some(GenerateContent {
            version: 1,
            parts: vec![GenerateContentPart::Image { data: vec![1] }; 3],
        });
        wire.option_contents.push(DecisionOptionContent {
            option_id: "first".into(),
            content: GenerateContent {
                version: 1,
                parts: vec![GenerateContentPart::Image { data: vec![2] }; 2],
            },
        });
        let bytes = facet_json::to_string(&wire).unwrap();
        assert!(prepare_qwen_request(&config(), bytes.as_bytes()).is_err());
        wire.input_content = None;
        wire.option_contents[0].option_id = "unknown".into();
        let bytes = facet_json::to_string(&wire).unwrap();
        assert!(prepare_qwen_request(&config(), bytes.as_bytes()).is_err());
    }
}
