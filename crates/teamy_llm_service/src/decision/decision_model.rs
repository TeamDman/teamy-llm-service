//! Decision compatibility is distinct from text-generation preparation.
use eyre::{Result, bail};
use teamy_llm_burn_qwen35::model::ORCA_QWEN_MODEL_NAME;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionModel {
    Julia,
    Qwen,
}
impl DecisionModel {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Julia => "julia-1",
            Self::Qwen => ORCA_QWEN_MODEL_NAME,
        }
    }
    pub const fn supported() -> &'static [Self] {
        &[Self::Julia, Self::Qwen]
    }
    pub fn capabilities(self) -> teamy_llm_core::finite_choice::BackendCapabilities {
        match self {
            Self::Julia => teamy_llm_julia_common::julia_capabilities(),
            Self::Qwen => super::qwen::capabilities(),
        }
    }
    pub const fn providers(self) -> &'static [super::DecisionProvider] {
        match self {
            Self::Julia => &[
                super::DecisionProvider::Native,
                super::DecisionProvider::Onnx,
            ],
            Self::Qwen => &[
                super::DecisionProvider::Qwen,
                super::DecisionProvider::Native,
            ],
        }
    }
    pub const fn devices(self) -> &'static [super::DecisionDevice] {
        match self {
            Self::Julia => &[super::DecisionDevice::Cpu, super::DecisionDevice::Cuda],
            Self::Qwen => &[super::DecisionDevice::Cuda],
        }
    }
    pub fn supports_images(self) -> bool {
        self.capabilities().finite_choice.is_some_and(|caps| {
            !caps.input.visual_formats.is_empty() && !caps.options.visual_formats.is_empty()
        })
    }
    /// Derive suggestions from the same compatibility declarations used by inference.
    pub fn image_alternatives() -> String {
        let mut message = String::from(
            "Julia decisions are text only. Image-capable decision models/providers:\nMODEL | PROVIDERS | DEVICES | FORMATS\n",
        );
        for model in Self::supported()
            .iter()
            .copied()
            .filter(|model| model.supports_images())
        {
            let providers = model
                .providers()
                .iter()
                .map(|provider| provider.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let devices = model
                .devices()
                .iter()
                .map(|device| device.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let formats = model
                .capabilities()
                .finite_choice
                .expect("image scorer")
                .input
                .visual_formats
                .iter()
                .map(|format| format!("{format:?}").to_lowercase())
                .collect::<Vec<_>>()
                .join(", ");
            use std::fmt::Write as _;
            writeln!(
                message,
                "{} | {providers} | {devices} | {formats}",
                model.name()
            )
            .expect("string write");
            writeln!(message, "Use: teamy-llm decide --model {} --provider {} --device {} --prompt-template '<template>' --choice '<first>' --choice '<second>'", model.name(), model.providers()[0].as_str(), model.devices()[0].as_str()).expect("string write");
        }
        message.push_str("Run `teamy-llm decide model list` for local preparation status; prepare/register the selected model and its matching projector before image inference.");
        message
    }
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "julia-1" | "SupersonicLabs/Julia-1" => Some(Self::Julia),
            _ if name.trim().eq_ignore_ascii_case(ORCA_QWEN_MODEL_NAME) => Some(Self::Qwen),
            _ => None,
        }
    }
    pub fn resolve(name: &str) -> Result<Self> {
        if let Some(model) = Self::from_name(name) {
            return Ok(model);
        }
        bail!(
            "Unsupported decision model {name:?}. Use --model julia-1 (native/onnx) or --model {} (qwen/native, CUDA). Run `teamy-llm decide model list` for decision compatibility and preparation status. `qwen` is a provider selected with --provider qwen, not a model alias; generation compatibility alone does not establish decision support.",
            Self::Qwen.name()
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resolution_preserves_supported_models_and_rejects_generation_only_names() {
        assert_eq!(
            DecisionModel::resolve("SupersonicLabs/Julia-1").unwrap(),
            DecisionModel::Julia
        );
        assert_eq!(
            DecisionModel::resolve(&ORCA_QWEN_MODEL_NAME.to_uppercase()).unwrap(),
            DecisionModel::Qwen
        );
        for name in ["qwen", "qwopus-3.5-9b-coder-q4-k-m", "missing"] {
            let error = DecisionModel::resolve(name).unwrap_err().to_string();
            assert!(error.contains(name));
            assert!(error.contains("teamy-llm decide model list"));
            assert!(error.contains(ORCA_QWEN_MODEL_NAME));
        }
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;
    #[test]
    fn image_suggestions_come_from_the_executable_capability_registry() {
        let message = DecisionModel::image_alternatives();
        for model in DecisionModel::supported()
            .iter()
            .copied()
            .filter(|model| model.supports_images())
        {
            assert!(message.contains(model.name()));
            assert!(message.contains(model.providers()[0].as_str()));
        }
        assert!(message.contains("--provider qwen"));
        assert!(message.contains("png, jpeg"));
        assert!(!DecisionModel::Julia.supports_images());
    }
}
