use crate::cli::{
    model_selection::ModelSelectionArgs,
    output::{OutputFormat, emit_report},
    status::device_memory,
};
use eyre::{Result, ensure};
use facet::Facet;
use figue as args;
use teamy_llm_service::{TeamyLlmService, decision::DecisionModel};
#[derive(Debug, Facet)]
pub struct DoctorCli {
    #[facet(args::subcommand)]
    pub command: Option<DoctorCommand>,
    #[facet(flatten, default)]
    pub selection: ModelSelectionArgs,
}
#[derive(Debug, Facet)]
#[repr(u8)]
pub enum DoctorCommand {
    Benchmark(super::benchmark::BenchmarkCli),
}
#[derive(Debug, Facet)]
struct Readiness {
    version: u32,
    ready_for_text: bool,
    ready_for_images: bool,
    inference_tested: bool,
    model: Option<teamy_llm_core::ModelReport>,
    model_error: Option<String>,
    cuda_ready: bool,
    cuda_error: Option<String>,
    device_memory: Vec<crate::cli::status::DeviceMemory>,
    device_query_error: Option<String>,
    decision_models: Vec<DecisionCapability>,
    limits: String,
}
#[derive(Debug, Facet)]
struct DecisionCapability {
    model: String,
    providers: String,
    devices: String,
    images: bool,
}
impl DoctorCli {
    pub fn invoke(
        self,
        service: &TeamyLlmService,
        output: Option<OutputFormat>,
        cancellation: teamy_cancellation::CancellationToken,
    ) -> Result<crate::cli::cli_output::CliOutput> {
        if let Some(DoctorCommand::Benchmark(command)) = self.command {
            ensure!(
                self.selection.model.is_none() && self.selection.model_dir.is_none(),
                "doctor benchmark owns its model selection; place --model after benchmark"
            );
            return command.invoke(service, output, cancellation);
        }
        let selector = self.selection.to_selector()?;
        let selected = selector
            .model
            .clone()
            .or_else(|| service.default_model().ok().map(|model| model.model_name));
        let (model, model_error) = match service.inspect_model(selector) {
            Ok(model) => (Some(model), None),
            Err(error) => (None, Some(error.to_string())),
        };
        let (cuda_ready, cuda_error) =
            match teamy_llm_burn_qwen35::burn_text::verify_required_cuda_runtime() {
                Ok(_) => (true, None),
                Err(error) => (false, Some(error.to_string())),
            };
        let (device_memory, device_query_error) = match device_memory() {
            Ok(memory) => (memory, None),
            Err(error) => (vec![], Some(error.to_string())),
        };
        let ready_for_text = cuda_ready
            && model.as_ref().is_some_and(|model| {
                model.burn_support_state == "Ready"
                    || selected.as_deref().and_then(DecisionModel::from_name)
                        == Some(DecisionModel::Qwen)
            });
        let ready_for_images =
            ready_for_text && model.as_ref().is_some_and(|model| model.supports_vision);
        let decision_models = DecisionModel::supported()
            .iter()
            .copied()
            .map(|model| DecisionCapability {
                model: model.name().into(),
                providers: model
                    .providers()
                    .iter()
                    .map(|provider| provider.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                devices: model
                    .devices()
                    .iter()
                    .map(|device| device.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                images: model.supports_images(),
            })
            .collect();
        emit_report(&Readiness {version:1,ready_for_text,ready_for_images,inference_tested:false,model,model_error,cuda_ready,cuda_error,device_memory,device_query_error,decision_models,
            limits:"Checks metadata/artifact presence, CUDA prerequisites and declared capabilities only; no weights loaded or inference performed. Does not qualify correctness/performance or guarantee image/cache admission. Decision capability does not establish local Julia preparation. Device memory is device-wide, not per-process.".into()},output).map(|()| crate::cli::cli_output::CliOutput::none(Some(std::time::Duration::from_secs(15))))
    }
}
