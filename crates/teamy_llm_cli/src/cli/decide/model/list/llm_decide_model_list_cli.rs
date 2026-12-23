use crate::cli::output::{OutputFormat, emit_report};
use eyre::Result;
use facet::Facet;
use std::io::{self, Write};
use teamy_llm_core::ModelStatus;
use teamy_llm_service::{TeamyLlmService, decision::DecisionModel};
/// Decision compatibility and preparation; generation defaults do not change Julia's text default.
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
pub struct DecideModelListCli;
#[derive(Debug, Facet)]
#[facet(rename_all = "kebab-case")]
struct DecisionInventoryModel {
    model: String,
    decision_supported: bool,
    images: bool,
    providers: String,
    devices: String,
    default_for_text: bool,
    preparation: String,
    note: String,
}
fn inventory(statuses: Vec<ModelStatus>) -> Vec<DecisionInventoryModel> {
    let mut rows = vec![DecisionInventoryModel {
        model: DecisionModel::Julia.name().into(), decision_supported: true, images: DecisionModel::Julia.supports_images(),
        providers: "native, onnx".into(), devices: "cpu, cuda".into(), default_for_text: true,
        preparation: "not checked".into(),
        note: "Native uses --model-dir or its recorded location; ONNX requires --model-dir and --runtime-library. Text only.".into(),
    }];
    for status in statuses {
        let supported = DecisionModel::from_name(&status.model_name) == Some(DecisionModel::Qwen);
        rows.push(DecisionInventoryModel {
            model: status.model_name, decision_supported: supported, images: supported && DecisionModel::Qwen.supports_images(),
            providers: if supported { DecisionModel::Qwen.providers().iter().map(|provider|provider.as_str()).collect::<Vec<_>>().join(", ") } else { "none".into() },
            devices: if supported { "cuda" } else { "none" }.into(), default_for_text: false,
            preparation: format!("{:?}",status.state),
            note: if supported { "Managed model; text and PNG/JPEG. --provider qwen selects this model when --model is omitted." }
                  else { "Generation model only; the current decision scorer does not support this model." }.into(),
        });
    }
    if !rows
        .iter()
        .any(|row| row.model == DecisionModel::Qwen.name())
    {
        rows.push(DecisionInventoryModel {
            model: DecisionModel::Qwen.name().into(),
            decision_supported: true,
            images: DecisionModel::Qwen.supports_images(),
            providers: "qwen (inferred from --model), native".into(),
            devices: "cuda".into(),
            default_for_text: false,
            preparation: "not registered".into(),
            note: "Prepare/register this managed model before inference.".into(),
        });
    }
    rows
}
impl DecideModelListCli {
    pub fn invoke(
        self,
        service: &TeamyLlmService,
        output: Option<OutputFormat>,
    ) -> Result<crate::cli::cli_output::CliOutput> {
        let elapsed_duration_warn_threshold = Some(std::time::Duration::from_secs(5));
        self.run(service, output)?;
        Ok(crate::cli::cli_output::CliOutput::none(
            elapsed_duration_warn_threshold,
        ))
    }

    fn run(self, service: &TeamyLlmService, output: Option<OutputFormat>) -> Result<()> {
        let rows = inventory(service.list_models()?);
        if OutputFormat::resolved(output) != OutputFormat::Text {
            return emit_report(&rows, output);
        }
        let mut stdout = io::stdout().lock();
        writeln!(stdout, "MODEL / DECISION SUPPORT / LOCAL PREPARATION")?;
        for row in rows {
            writeln!(
                stdout,
                "{}: decision={} preparation={}{}",
                row.model,
                row.decision_supported,
                row.preparation,
                if row.default_for_text {
                    " (default for text decisions)"
                } else {
                    ""
                }
            )?;
            writeln!(
                stdout,
                "  providers={} devices={} images={}; {}",
                row.providers, row.devices, row.images, row.note
            )?;
        }
        stdout.flush()?;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use teamy_llm_core::ModelPreparationState;
    #[test]
    fn discovery_command_reports_an_empty_local_registry_without_inference() {
        use teamy_llm_burn_qwen35::paths::{AppHome, CacheHome};
        let home = tempfile::tempdir().unwrap();
        let service = TeamyLlmService::new(
            AppHome(home.path().join("home")),
            CacheHome(home.path().join("cache")),
        );
        let cli = crate::cli::parse(["decide", "model", "list"])
            .into_result()
            .unwrap()
            .value;
        let crate::cli::Command::Decide(options) = cli.command else {
            panic!("decide")
        };
        options
            .command
            .unwrap()
            .invoke(&service, Some(OutputFormat::Json))
            .unwrap();
        let rows = inventory(service.list_models().unwrap());
        assert!(
            rows.iter()
                .any(|row| row.model == DecisionModel::Qwen.name() && row.decision_supported)
        );
        assert!(
            rows.iter()
                .filter(|row| row.model != "julia-1")
                .all(|row| row.preparation == "Missing")
        );
    }

    #[test]
    fn preparation_does_not_imply_decision_support_or_change_default() {
        let statuses = [DecisionModel::Qwen.name(), "qwopus-3.5-9b-coder-q4-k-m"]
            .into_iter()
            .map(|model_name| ModelStatus {
                model_name: model_name.into(),
                state: ModelPreparationState::Compatible,
                locations: vec![],
            })
            .collect();
        let rows = inventory(statuses);
        assert_eq!(rows.len(), 3);
        assert!(rows[0].default_for_text);
        assert!(rows[1].decision_supported);
        assert!(!rows[1].default_for_text);
        assert!(!rows[2].decision_supported);
        assert_eq!(rows[2].preparation, "Compatible");
    }
}
