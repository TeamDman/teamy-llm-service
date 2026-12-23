//! Offline token counting using the resolved model's cached tokenizer without loading weights.

use std::path::Path;

use teamy_llm_burn_qwen35::model::{MODEL_METADATA_FILE_NAME, TOKENIZER_FILE_NAME};
use teamy_llm_core::{ModelSelector, ServiceError, ServiceErrorKind};

use crate::TeamyLlmService;

/// Token count and text statistics produced by a model's tokenizer without loading weights.
#[derive(Clone, Debug, PartialEq, Eq, facet::Facet)]
pub struct TokenCountResult {
    pub model_id: String,
    pub tokenizer_path: String,
    pub add_special_tokens: bool,
    pub token_count: usize,
    pub char_count: usize,
    pub byte_count: usize,
    pub line_count: usize,
}

impl TeamyLlmService {
    /// Count tokens in `text` using the selected model's `tokenizer.json` via [`TokenizerCache`].
    ///
    /// Resolves the default, named, or explicit model directory without acquiring GPU locks or
    /// loading model weights. When `selector.model_dir` points to a directory that contains
    /// `tokenizer.json` without Teamy's `model-metadata.json`, the tokenizer is loaded directly
    /// from that directory.
    #[tracing::instrument(level = "debug", name = "llm_count_tokens", skip_all)]
    pub fn count_tokens(
        &self,
        selector: &ModelSelector,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<TokenCountResult, ServiceError> {
        let (model_id, tokenizer_path) = self.resolve_tokenizer_target(selector)?;
        let tokenizer = self
            .cached_tokenizers
            .get(&tokenizer_path)
            .map_err(|error| {
                ServiceError::new(ServiceErrorKind::ModelNotPrepared, error.to_string())
            })?;
        let encoding = tokenizer
            .encode(text, add_special_tokens)
            .map_err(|error| {
                ServiceError::new(
                    ServiceErrorKind::InvalidRequest,
                    format!("Failed to tokenize input text: {error}"),
                )
            })?;
        let token_count = encoding.len();
        let char_count = text.chars().count();
        let byte_count = text.len();
        let line_count = text.lines().count();
        tracing::debug!(
            model_id = %model_id,
            add_special_tokens,
            token_count,
            char_count,
            byte_count,
            line_count,
            "counted tokens offline"
        );
        Ok(TokenCountResult {
            model_id,
            tokenizer_path: tokenizer_path.display().to_string(),
            add_special_tokens,
            token_count,
            char_count,
            byte_count,
            line_count,
        })
    }

    fn resolve_tokenizer_target(
        &self,
        selector: &ModelSelector,
    ) -> Result<(String, std::path::PathBuf), ServiceError> {
        if selector.model.is_some() && selector.model_dir.is_some() {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "--model and --model-dir cannot be combined",
            ));
        }
        if selector
            .model
            .as_deref()
            .is_some_and(|model| model.trim().is_empty())
        {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "--model must not be empty",
            ));
        }
        if selector
            .model_dir
            .as_deref()
            .is_some_and(|dir| dir.trim().is_empty())
        {
            return Err(ServiceError::new(
                ServiceErrorKind::InvalidRequest,
                "--model-dir must not be empty",
            ));
        }
        let model_dir = self.resolve_model_dir(selector)?;
        // Explicit --model-dir may point either to a full prepared Teamy model directory
        // (with model-metadata.json) or to a lightweight tokenizer-only directory.
        if selector.model_dir.is_some()
            && model_dir.is_dir()
            && !model_dir.join(MODEL_METADATA_FILE_NAME).exists()
        {
            let tokenizer_path = model_dir.join(TOKENIZER_FILE_NAME);
            if !tokenizer_path.is_file() {
                return Err(ServiceError::new(
                    ServiceErrorKind::ModelNotPrepared,
                    format!(
                        "Model directory is missing {}: {}",
                        TOKENIZER_FILE_NAME,
                        tokenizer_path.display()
                    ),
                ));
            }
            return Ok((directory_model_label(&model_dir), tokenizer_path));
        }
        let artifacts = self.inspect_artifacts(&model_dir)?;
        Ok((artifacts.metadata.model_name, artifacts.tokenizer_path))
    }
}

fn directory_model_label(model_dir: &Path) -> String {
    model_dir
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| model_dir.display().to_string())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use teamy_llm_burn_qwen35::{
        model::{
            HF_CONFIG_FILE_NAME, KNOWN_LLM_MODELS, MODEL_FILE_NAME, TOKENIZER_CONFIG_FILE_NAME,
            TOKENIZER_FILE_NAME, add_registered_model_dir, managed_model_dir, write_model_metadata,
        },
        paths::{AppHome, CacheHome},
    };
    use teamy_llm_core::{ModelSelector, ServiceErrorKind};

    use crate::TeamyLlmService;

    const BPE_WITH_BOS_JSON: &str = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}}
            ],
            "pair": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}}
            ],
            "special_tokens": {
                "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]}
            }
        },
        "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": "<unk>",
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": {
                "<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3,
                "▁": 4, "a": 5, "b": 6, "ab": 7, "▁ab": 8, "ba": 9, "▁ba": 10
            },
            "merges": [["a", "b"], ["▁", "ab"], ["b", "a"], ["▁", "ba"]]
        }
    }"#;

    fn write_managed_fixture(cache: &CacheHome, index: usize) -> PathBuf {
        let known = &KNOWN_LLM_MODELS[index];
        let root = managed_model_dir(cache, known.name);
        fs::create_dir_all(&root).unwrap();
        let model_file = if index == 1 {
            known.model_file_name
        } else {
            MODEL_FILE_NAME
        };
        fs::write(root.join(model_file), b"synthetic-model-placeholder").unwrap();
        fs::write(root.join(TOKENIZER_FILE_NAME), BPE_WITH_BOS_JSON).unwrap();
        fs::write(root.join(TOKENIZER_CONFIG_FILE_NAME), b"{}").unwrap();
        fs::write(root.join(HF_CONFIG_FILE_NAME), b"{}").unwrap();
        write_model_metadata(&root, known, false).unwrap();
        root
    }

    fn homes(root: &Path) -> (AppHome, CacheHome) {
        (AppHome(root.join("app")), CacheHome(root.join("cache")))
    }

    #[test]
    fn counts_tokens_with_and_without_special_tokens_and_reuses_cache() {
        let temp = tempfile::tempdir().unwrap();
        let (app, cache) = homes(temp.path());
        let model_dir = write_managed_fixture(&cache, 0);
        add_registered_model_dir(&app, &model_dir).unwrap();
        let service = TeamyLlmService::new(app, cache);

        let with_special = service
            .count_tokens(&ModelSelector::default(), "ab ba", true)
            .unwrap();
        assert_eq!(with_special.model_id, KNOWN_LLM_MODELS[0].name);
        assert_eq!(
            PathBuf::from(&with_special.tokenizer_path),
            model_dir.join(TOKENIZER_FILE_NAME)
        );
        assert!(with_special.add_special_tokens);
        assert_eq!(with_special.token_count, 3);
        assert_eq!(with_special.char_count, 5);
        assert_eq!(with_special.byte_count, 5);
        assert_eq!(with_special.line_count, 1);

        let cached_first = service
            .cached_tokenizers
            .get(&model_dir.join(TOKENIZER_FILE_NAME))
            .unwrap();
        let without_special = service
            .count_tokens(&ModelSelector::default(), "ab ba", false)
            .unwrap();
        let cached_second = service
            .cached_tokenizers
            .get(&model_dir.join(TOKENIZER_FILE_NAME))
            .unwrap();
        assert!(Arc::ptr_eq(&cached_first, &cached_second));
        assert!(!without_special.add_special_tokens);
        assert_eq!(without_special.token_count, 2);
    }

    #[test]
    fn explicit_tokenizer_only_model_dir_works_without_weights_or_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let tokenizer_dir = temp.path().join("custom-bpe");
        fs::create_dir_all(&tokenizer_dir).unwrap();
        fs::write(tokenizer_dir.join(TOKENIZER_FILE_NAME), BPE_WITH_BOS_JSON).unwrap();
        let (app, cache) = homes(temp.path());
        let service = TeamyLlmService::new(app, cache);

        let result = service
            .count_tokens(
                &ModelSelector::explicit_dir(tokenizer_dir.display().to_string()),
                "ab\r\nba\ncafé",
                false,
            )
            .unwrap();
        assert_eq!(result.model_id, "custom-bpe");
        assert_eq!(
            PathBuf::from(&result.tokenizer_path),
            tokenizer_dir.join(TOKENIZER_FILE_NAME)
        );
        assert_eq!(result.line_count, 3);
        assert_eq!(result.char_count, "ab\r\nba\ncafé".chars().count());
        assert_eq!(result.byte_count, "ab\r\nba\ncafé".len());
        assert!(result.byte_count > result.char_count);
    }

    #[test]
    fn empty_text_and_invalid_inputs_are_handled_consistently() {
        let temp = tempfile::tempdir().unwrap();
        let tokenizer_dir = temp.path().join("tok");
        fs::create_dir_all(&tokenizer_dir).unwrap();
        fs::write(tokenizer_dir.join(TOKENIZER_FILE_NAME), BPE_WITH_BOS_JSON).unwrap();
        let (app, cache) = homes(temp.path());
        let service = TeamyLlmService::new(app, cache);

        let selector = ModelSelector::explicit_dir(tokenizer_dir.display().to_string());
        let empty_with_bos = service.count_tokens(&selector, "", true).unwrap();
        assert_eq!(empty_with_bos.token_count, 1);
        assert_eq!(empty_with_bos.char_count, 0);
        assert_eq!(empty_with_bos.byte_count, 0);
        assert_eq!(empty_with_bos.line_count, 0);

        let empty_without_bos = service.count_tokens(&selector, "", false).unwrap();
        assert_eq!(empty_without_bos.token_count, 0);

        let combined = ModelSelector {
            model: Some("a".into()),
            model_dir: Some("b".into()),
        };
        assert_eq!(
            service
                .count_tokens(&combined, "ab", true)
                .unwrap_err()
                .kind,
            ServiceErrorKind::InvalidRequest
        );
        assert_eq!(
            service
                .count_tokens(&ModelSelector::managed("   "), "ab", true)
                .unwrap_err()
                .kind,
            ServiceErrorKind::InvalidRequest
        );

        let missing_dir = temp.path().join("missing-tok");
        fs::create_dir_all(&missing_dir).unwrap();
        assert_eq!(
            service
                .count_tokens(
                    &ModelSelector::explicit_dir(missing_dir.display().to_string()),
                    "ab",
                    true,
                )
                .unwrap_err()
                .kind,
            ServiceErrorKind::ModelNotPrepared
        );
    }

    #[test]
    fn count_tokens_does_not_block_on_gpu_queue() {
        let temp = tempfile::tempdir().unwrap();
        let tokenizer_dir = temp.path().join("tok");
        fs::create_dir_all(&tokenizer_dir).unwrap();
        fs::write(tokenizer_dir.join(TOKENIZER_FILE_NAME), BPE_WITH_BOS_JSON).unwrap();
        let (app, cache) = homes(temp.path());
        let service = TeamyLlmService::new(app, cache);
        let _gpu_guard = service.lock_gpu_queue(None).unwrap();

        let result = service
            .count_tokens(
                &ModelSelector::explicit_dir(tokenizer_dir.display().to_string()),
                "ab",
                false,
            )
            .unwrap();
        assert_eq!(result.token_count, 1);
    }
}
