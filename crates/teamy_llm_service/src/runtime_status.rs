//! Runtime observations; allocation scope is explicit and inspection never loads weights.
use super::{ModelDefaultInfo, ResidentMemoryReport, ServiceError, TeamyLlmService};
use facet::Facet;
#[derive(Clone, Debug, Facet)]
pub struct ServerIdentity {
    pub pid: u32,
    pub build: String,
    pub endpoint: String,
}
#[derive(Clone, Debug, Facet)]
pub struct ResidentModel {
    pub model: String,
    pub backend: String,
    pub device: String,
    pub allocation_bytes: Option<u64>,
}
#[derive(Clone, Debug, Facet)]
pub struct RuntimeStatus {
    pub version: u32,
    pub server: ServerIdentity,
    pub accepting_work: bool,
    /// Includes active/queued generation, decisions and preparation, not only GPU lanes.
    pub outstanding_calls: usize,
    pub default_model: Option<ModelDefaultInfo>,
    pub default_error: Option<String>,
    pub resident_models: Vec<ResidentModel>,
    pub memory: Option<ResidentMemoryReport>,
    pub memory_error: Option<String>,
    pub memory_scope: String,
    pub process_gpu_bytes: Option<u64>,
}
#[derive(Clone, Debug, Facet)]
pub struct StopReport {
    pub pid: u32,
    pub outstanding_calls_on_request: usize,
    pub drained: bool,
    pub shutdown_requested: bool,
}
impl TeamyLlmService {
    pub async fn runtime_status(
        &self,
        server: ServerIdentity,
        accepting_work: bool,
        outstanding_calls: usize,
    ) -> Result<RuntimeStatus, ServiceError> {
        let mut residents = self
            .cached_gguf_runtimes
            .lock()
            .map_err(super::map_poison)?
            .keys()
            .map(|path| ResidentModel {
                model: path.file_name().map_or_else(
                    || "unknown".into(),
                    |name| name.to_string_lossy().into_owned(),
                ),
                backend: "makepad-gguf-cuda".into(),
                device: "cuda".into(),
                allocation_bytes: None,
            })
            .collect::<Vec<_>>();
        residents.extend(
            self.cached_burn_runtimes
                .lock()
                .map_err(super::map_poison)?
                .keys()
                .map(|path| ResidentModel {
                    model: path.file_name().map_or_else(
                        || "unknown".into(),
                        |name| name.to_string_lossy().into_owned(),
                    ),
                    backend: "burn-qwen35".into(),
                    device: "cuda".into(),
                    allocation_bytes: None,
                }),
        );
        if let Some(model) = self.decision_actor.resident_model() {
            residents.push(model);
        }
        let (default_model, default_error) = match self.default_model() {
            Ok(model) => (Some(model), None),
            Err(error) => (None, Some(error.to_string())),
        };
        let (memory, memory_error) = match self.memory_report().await {
            Ok(memory) => (Some(memory), None),
            Err(error) => (None, Some(error.to_string())),
        };
        if let Some(bytes) = memory
            .as_ref()
            .and_then(|memory| memory.gguf.as_ref())
            .map(|gguf| gguf.resident_allocated_bytes as u64)
            && let Some(model) = residents
                .iter_mut()
                .find(|model| model.backend == "makepad-gguf-cuda")
        {
            model.allocation_bytes = Some(bytes);
        }
        Ok(RuntimeStatus { version:1, server, accepting_work, outstanding_calls, default_model, default_error,
            resident_models:residents, memory, memory_error, process_gpu_bytes:None,
            memory_scope:"GGUF allocator/session measurements only; Julia and Burn allocation bytes are unavailable. CUDA used/free are device totals, not this process's ownership. WDDM process GPU bytes are unavailable here.".into() })
    }
}
