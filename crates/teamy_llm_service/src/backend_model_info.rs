//! Non-blocking model catalogue metadata for CTMP model-backend consumers.

use std::collections::HashSet;
use std::path::Path;

use facet::Facet;
use teamy_llm_burn_qwen35::model::{
    LlmModelArtifacts, list_known_llm_model_statuses, list_registered_model_dirs,
};
use teamy_llm_core::{ModelSelector, ServiceError};

use crate::{ORCA_MODEL_NAME, TeamyLlmService, map_internal_error, map_poison, vision_projector};

/// Metadata describing one prepared local model without loading model weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendModelInfo {
    pub id: String,
    pub display_name: String,
    pub family: String,
    pub parameter_size: String,
    pub context_window_tokens: Option<u64>,
    pub loaded_context_tokens: Option<u64>,
    pub supports_tools: bool,
    pub supports_thinking: bool,
    pub supports_vision: bool,
}

#[derive(Facet)]
struct SourceContextConfig {
    #[facet(default)]
    max_position_embeddings: Option<u64>,
    #[facet(default)]
    text_config: Option<SourceTextContextConfig>,
}

#[derive(Facet)]
struct SourceTextContextConfig {
    #[facet(default)]
    max_position_embeddings: Option<u64>,
}

impl TeamyLlmService {
    /// List prepared models ready for local chat inference without loading weights
    /// or blocking on exclusive GPU work.
    pub fn list_backend_models(&self) -> Result<Vec<BackendModelInfo>, ServiceError> {
        let statuses = list_known_llm_model_statuses(&self.app_home, &self.cache_home)
            .map_err(map_internal_error)?;
        let mut seen = HashSet::new();
        let mut models = Vec::new();

        for status in statuses {
            let compatible_root = status
                .locations
                .iter()
                .find(|location| location.compatible)
                .map(|location| location.path.as_path());
            let Some(root) = compatible_root else {
                continue;
            };
            match self.inspect_artifacts(root) {
                Ok(artifacts) => {
                    if seen.insert(artifacts.metadata.model_name.clone()) {
                        models.push(self.backend_info_for_artifacts(&artifacts)?);
                    }
                }
                Err(error) => {
                    tracing::warn!(
                        path = %root.display(),
                        error = %error,
                        "skipping compatible model directory whose artifacts could not be inspected"
                    );
                }
            }
        }

        let registered = list_registered_model_dirs(&self.app_home).map_err(map_internal_error)?;
        for root in registered {
            match self.inspect_artifacts(&root) {
                Ok(artifacts) => {
                    if seen.insert(artifacts.metadata.model_name.clone()) {
                        models.push(self.backend_info_for_artifacts(&artifacts)?);
                    }
                }
                Err(error) => {
                    tracing::warn!(
                        path = %root.display(),
                        error = %error,
                        "skipping registered model directory whose artifacts could not be inspected"
                    );
                }
            }
        }

        Ok(models)
    }

    /// Observe the model's declared maximum context window and live loaded context
    /// capacity without loading weights or blocking on an active GPU job.
    pub fn model_context_snapshot(
        &self,
        selector: &ModelSelector,
    ) -> Result<(Option<u64>, Option<u64>), ServiceError> {
        let root = self.resolve_model_dir(selector)?;
        let artifacts = self.inspect_artifacts(&root)?;
        self.context_snapshot_for_artifacts(&artifacts)
    }

    /// Inspect whether the selected model advertises tool-calling support without loading weights.
    pub fn model_supports_tools(&self, selector: &ModelSelector) -> Result<bool, ServiceError> {
        let root = self.resolve_model_dir(selector)?;
        let artifacts = self.inspect_artifacts(&root)?;
        Ok(artifacts.metadata.supports_tool_calling)
    }

    fn backend_info_for_artifacts(
        &self,
        artifacts: &LlmModelArtifacts,
    ) -> Result<BackendModelInfo, ServiceError> {
        let (context_window_tokens, loaded_context_tokens) =
            self.context_snapshot_for_artifacts(artifacts)?;
        let supports_vision = artifacts.metadata.model_name == ORCA_MODEL_NAME
            && vision_projector::options(&artifacts.root).is_ok();
        Ok(BackendModelInfo {
            id: artifacts.metadata.model_name.clone(),
            display_name: artifacts.metadata.display_name.clone(),
            family: artifacts.metadata.family.clone(),
            parameter_size: artifacts.metadata.parameter_count.clone(),
            context_window_tokens,
            loaded_context_tokens,
            supports_tools: artifacts.metadata.supports_tool_calling,
            supports_thinking: true,
            supports_vision,
        })
    }

    fn context_snapshot_for_artifacts(
        &self,
        artifacts: &LlmModelArtifacts,
    ) -> Result<(Option<u64>, Option<u64>), ServiceError> {
        let mut context_window_tokens = read_hf_context_window(&artifacts.hf_config_path);
        let mut loaded_context_tokens = None;

        let resident = self
            .cached_gguf_runtimes
            .lock()
            .map_err(map_poison)?
            .get(&artifacts.root)
            .cloned();
        if let Some(runtime) = resident {
            loaded_context_tokens = Some(u64::from(runtime.audit().max_context));
            if let Ok(_access) = self.gpu_queue.try_read() {
                match runtime.memory_report() {
                    Ok(report) => {
                        if report.trained_context_tokens > 0 {
                            context_window_tokens = Some(u64::from(report.trained_context_tokens));
                        }
                        if let Ok(capacity) = u64::try_from(report.context_capacity_tokens)
                            && capacity > 0
                        {
                            loaded_context_tokens = Some(capacity);
                        }
                    }
                    Err(error) => {
                        tracing::warn!(
                            model = %artifacts.metadata.model_name,
                            error = %error,
                            "could not read resident runtime memory report for context snapshot"
                        );
                    }
                }
            }
        }

        Ok((context_window_tokens, loaded_context_tokens))
    }
}

fn read_hf_context_window(path: &Path) -> Option<u64> {
    let source = match std::fs::read_to_string(path) {
        Ok(source) => source,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            tracing::debug!(
                path = %path.display(),
                "model Hugging Face config not found while reading context window"
            );
            return None;
        }
        Err(error) => {
            tracing::warn!(
                path = %path.display(),
                error = %error,
                "failed to read model Hugging Face config for context window"
            );
            return None;
        }
    };
    let config: SourceContextConfig = match facet_json::from_str(&source) {
        Ok(config) => config,
        Err(error) => {
            tracing::warn!(
                path = %path.display(),
                error = %error,
                "failed to parse model Hugging Face config for context window"
            );
            return None;
        }
    };
    config
        .text_config
        .and_then(|text| text.max_position_embeddings)
        .or(config.max_position_embeddings)
        .filter(|&tokens| tokens > 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use teamy_llm_burn_qwen35::model::{
        HF_CONFIG_FILE_NAME, KNOWN_LLM_MODELS, MODEL_FILE_NAME, TOKENIZER_CONFIG_FILE_NAME,
        TOKENIZER_FILE_NAME, add_registered_model_dir, managed_model_dir, write_model_metadata,
    };
    use teamy_llm_burn_qwen35::paths::{AppHome, CacheHome};
    use tokenizers::{Tokenizer, models::bpe::BPE};

    fn write_fixture_model(cache: &CacheHome, index: usize, config_json: &str) -> PathBuf {
        let known = &KNOWN_LLM_MODELS[index];
        let root = managed_model_dir(cache, known.name);
        fs::create_dir_all(&root).unwrap();
        let model_file = if index == 1 {
            known.model_file_name
        } else {
            MODEL_FILE_NAME
        };
        fs::write(root.join(model_file), b"synthetic-placeholder").unwrap();
        Tokenizer::new(BPE::default())
            .save(root.join(TOKENIZER_FILE_NAME), false)
            .unwrap();
        fs::write(root.join(TOKENIZER_CONFIG_FILE_NAME), b"{}").unwrap();
        fs::write(root.join(HF_CONFIG_FILE_NAME), config_json).unwrap();
        write_model_metadata(&root, known, false).unwrap();
        root
    }

    #[test]
    fn empty_homes_report_no_prepared_backend_models() {
        let temp = tempfile::tempdir().unwrap();
        let service = TeamyLlmService::new(
            AppHome(temp.path().join("app")),
            CacheHome(temp.path().join("cache")),
        );
        assert!(service.list_backend_models().unwrap().is_empty());
    }

    #[test]
    fn prepared_models_report_metadata_context_window_and_capabilities() {
        let temp = tempfile::tempdir().unwrap();
        let app = AppHome(temp.path().join("app"));
        let cache = CacheHome(temp.path().join("cache"));
        let root = write_fixture_model(
            &cache,
            0,
            r#"{"text_config":{"max_position_embeddings":262144}}"#,
        );
        add_registered_model_dir(&app, &root).unwrap();
        let service = TeamyLlmService::new(app, cache);

        let models = service.list_backend_models().unwrap();
        assert_eq!(models.len(), 1);
        let model = &models[0];
        assert_eq!(model.id, KNOWN_LLM_MODELS[0].name);
        assert_eq!(model.display_name, KNOWN_LLM_MODELS[0].display_name);
        assert_eq!(model.family, KNOWN_LLM_MODELS[0].family);
        assert_eq!(model.parameter_size, KNOWN_LLM_MODELS[0].parameter_count);
        assert_eq!(model.context_window_tokens, Some(262_144));
        assert_eq!(model.loaded_context_tokens, None);
        assert!(model.supports_tools);
        assert!(model.supports_thinking);
        assert!(!model.supports_vision);
    }

    #[test]
    fn list_backend_models_does_not_block_on_exclusive_gpu_lock() {
        let temp = tempfile::tempdir().unwrap();
        let app = AppHome(temp.path().join("app"));
        let cache = CacheHome(temp.path().join("cache"));
        let root = write_fixture_model(&cache, 1, r#"{"max_position_embeddings":131072}"#);
        add_registered_model_dir(&app, &root).unwrap();
        let service = TeamyLlmService::new(app, cache);
        let _gpu_guard = service.lock_gpu_queue(None).unwrap();

        let models = service.list_backend_models().unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, KNOWN_LLM_MODELS[1].name);
        assert_eq!(models[0].context_window_tokens, Some(131_072));
        assert!(!models[0].supports_tools);
        assert!(!models[0].supports_vision);
    }
}
