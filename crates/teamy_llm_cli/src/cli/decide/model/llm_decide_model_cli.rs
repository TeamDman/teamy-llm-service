use crate::cli::output::OutputFormat;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_llm_service::TeamyLlmService;
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
pub struct DecideModelCli {
    #[facet(args::subcommand)]
    pub command: DecideModelCommand,
}
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
#[repr(u8)]
pub enum DecideModelCommand {
    /// List decision support and local preparation without loading or downloading models.
    List(super::list::DecideModelListCli),
}
impl DecideModelCli {
    pub fn invoke(
        self,
        service: &TeamyLlmService,
        output: Option<OutputFormat>,
    ) -> Result<crate::cli::cli_output::CliOutput> {
        match self.command {
            DecideModelCommand::List(args) => args.invoke(service, output),
        }
    }
}
