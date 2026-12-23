use crate::cli::{
    output::{OutputFormat, emit_report},
    serve::{default_local_address, validate_local_address},
};
use eyre::{Result, WrapErr};
use facet::Facet;
use figue as args;
use std::time::Duration;
use teamy_llm_service::vox_api::TeamyLlmClient;
/// Cancel active/queued inference and drain before stopping this local endpoint.
/// Executing GPU kernels finish cooperatively; no PID is killed.
#[derive(Debug, Facet)]
pub struct StopCli {
    #[facet(args::named, default = default_local_address())]
    pub address: String,
}
impl StopCli {
    pub async fn invoke(
        self,
        output: Option<OutputFormat>,
    ) -> Result<crate::cli::cli_output::CliOutput> {
        let elapsed_duration_warn_threshold = Some(std::time::Duration::from_secs(40));
        self.run(output).await?;
        Ok(crate::cli::cli_output::CliOutput::none(
            elapsed_duration_warn_threshold,
        ))
    }

    async fn run(self, output: Option<OutputFormat>) -> Result<()> {
        validate_local_address(&self.address)?;
        let connection = vox::connect(&self.address)
            .connect_timeout(Duration::from_secs(5))
            .await
            .wrap_err("cannot connect to daemon to stop it")?;
        let result=async {
            let client:TeamyLlmClient=tokio::time::timeout(Duration::from_secs(5),connection.open_lane()).await??;
            let (ack_tx,ack_rx)=vox::channel::<()>();
            let report=tokio::time::timeout(Duration::from_secs(30),client.stop(ack_rx)).await.wrap_err("stop requested but draining exceeded 30 seconds; inspect status before assuming the daemon stopped")?.map_err(|error|eyre::eyre!("graceful stop failed: {error}"))?;
            // The successful RPC response already confirms drain and shutdown.
            // Vox may close argument-channel credit as the call completes.
            if let Err(error) = ack_tx.send(()).await {
                tracing::debug!(%error, "stop acknowledgement channel already closed");
            }
            emit_report(&report,output)
        }.await;
        let _ = connection.shutdown();
        result
    }
}
