use crate::cli::{
    output::{OutputFormat, emit_report},
    serve::{default_local_address, validate_local_address},
};
use eyre::{Result, WrapErr};
use facet::Facet;
use figue as args;
use std::time::Duration;
use teamy_llm_service::{runtime_status::RuntimeStatus, vox_api::TeamyLlmClient};

#[derive(Debug, Facet)]
pub struct StatusCli {
    /// Query this existing local daemon; never starts a service or loads weights.
    #[facet(args::named, default = default_local_address())]
    pub address: String,
}
#[derive(Debug, Facet)]
pub(crate) struct DeviceMemory {
    index: u32,
    name: String,
    total_bytes: u64,
    used_bytes: u64,
    free_bytes: u64,
}
#[derive(Debug, Facet)]
struct StatusOutput {
    version: u32,
    endpoint: String,
    reachable: bool,
    runtime: Option<RuntimeStatus>,
    unavailable_reason: Option<String>,
    device_memory: Vec<DeviceMemory>,
    device_query_error: Option<String>,
    device_memory_scope: String,
}
/// NVIDIA's device totals are independent observations, never attributed to a PID.
pub(crate) fn device_memory() -> Result<Vec<DeviceMemory>> {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .wrap_err("nvidia-smi device observation unavailable")?;
    eyre::ensure!(
        output.status.success(),
        "nvidia-smi could not report device memory"
    );
    parse_device_memory(std::str::from_utf8(&output.stdout)?)
}
fn parse_device_memory(text: &str) -> Result<Vec<DeviceMemory>> {
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let cells = line.split(',').map(str::trim).collect::<Vec<_>>();
            eyre::ensure!(cells.len() == 5, "unexpected NVIDIA device-memory report");
            Ok(DeviceMemory {
                index: cells[0].parse()?,
                name: cells[1].into(),
                total_bytes: cells[2].parse::<u64>()? * 1_048_576,
                used_bytes: cells[3].parse::<u64>()? * 1_048_576,
                free_bytes: cells[4].parse::<u64>()? * 1_048_576,
            })
        })
        .collect()
}
async fn observe_runtime(address: &str) -> (bool, Option<RuntimeStatus>, Option<String>) {
    let timeout = Duration::from_secs(5);
    let connection = match vox::connect(address)
        .channel_capacity(16)
        .connect_timeout(timeout)
        .await
    {
        Ok(connection) => connection,
        Err(error) => {
            return (
                false,
                None,
                Some(format!(
                    "daemon not reachable; no service was started: {error}"
                )),
            );
        }
    };
    let result: Result<RuntimeStatus> = async {
        let client: TeamyLlmClient = tokio::time::timeout(timeout, connection.open_lane())
            .await
            .wrap_err("daemon negotiation timed out")??;
        tokio::time::timeout(timeout, client.status())
            .await
            .wrap_err("daemon status timed out")?
            .map_err(|error| eyre::eyre!("daemon status failed: {error}"))
    }
    .await;
    let _ = connection.shutdown();
    match result {
        Ok(runtime) => (true, Some(runtime), None),
        Err(error) => (
            true,
            None,
            Some(format!("endpoint connected; status unavailable: {error:#}")),
        ),
    }
}
impl StatusCli {
    pub async fn invoke(
        self,
        output: Option<OutputFormat>,
    ) -> Result<crate::cli::cli_output::CliOutput> {
        let elapsed_duration_warn_threshold = Some(std::time::Duration::from_secs(10));
        self.run(output).await?;
        Ok(crate::cli::cli_output::CliOutput::none(
            elapsed_duration_warn_threshold,
        ))
    }

    async fn run(self, output: Option<OutputFormat>) -> Result<()> {
        validate_local_address(&self.address)?;
        let (reachable, runtime, unavailable_reason) = observe_runtime(&self.address).await;
        let (device_memory, device_query_error) = match device_memory() {
            Ok(memory) => (memory, None),
            Err(error) => (vec![], Some(error.to_string())),
        };
        emit_report(&StatusOutput {version:1,endpoint:self.address,reachable,runtime,unavailable_reason,
            device_memory,device_query_error,device_memory_scope:"NVIDIA device totals rounded to MiB; not per-process allocations. Unavailable measurements are not zero.".into()},output)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn device_totals_are_typed_and_unavailable_values_are_not_zero() {
        let rows = parse_device_memory("0, NVIDIA GeForce RTX 4090, 24564, 3011, 21132\n").unwrap();
        assert_eq!(rows[0].free_bytes, 21132 * 1_048_576);
        assert!(parse_device_memory("0, NVIDIA GeForce RTX 4090, 24564, N/A, N/A").is_err());
    }
}
