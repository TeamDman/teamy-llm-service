use crate::cli::output::OutputFormat;
use eyre::Result;
use facet::Facet;
use teamy_llm_service::TeamyLlmService;
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
#[repr(u8)]
pub enum DecideCommand {
    /// Inspect decision model compatibility separately from generation support.
    Model(super::model::DecideModelCli),
}
impl DecideCommand {
    pub fn invoke(
        self,
        service: &TeamyLlmService,
        output: Option<OutputFormat>,
    ) -> Result<crate::cli::cli_output::CliOutput> {
        match self {
            Self::Model(args) => args.invoke(service, output),
        }
    }
}
