//! Select the compiled artifact identity; receipts record provenance, never grant trust.
use std::path::Path;
use teamy_llm_burn_qwen35::model::{
    ORCA_QWEN_GGUF_REVISION, ORCA_QWEN_MMPROJ_BYTES, ORCA_QWEN_MMPROJ_FILE,
    ORCA_QWEN_MMPROJ_SHA256, ORCA_QWEN_MODEL_NAME, load_mmproj_identity,
};
use teamy_llm_core::{ServiceError, ServiceErrorKind};
use teamy_llm_makepad_gguf::GgufProjectorOptions;

pub(crate) fn options(root: &Path) -> Result<GgufProjectorOptions, ServiceError> {
    let identity = load_mmproj_identity(root).map_err(|_| ServiceError::new(ServiceErrorKind::ModelNotPrepared,
        "Vision projector is not prepared. Run `teamy-llm model prepare qwen3.8-27b-uncensored-q4-k-m --with-mmproj`"))?;
    if identity.version != 1
        || identity.model_name != ORCA_QWEN_MODEL_NAME
        || identity.source_repo_id != "orcarouter/Qwen3.8-27B-Uncensored-GGUF"
        || identity.source_revision != ORCA_QWEN_GGUF_REVISION
        || identity.file_name != ORCA_QWEN_MMPROJ_FILE
        || identity.bytes != ORCA_QWEN_MMPROJ_BYTES
        || identity.sha256 != ORCA_QWEN_MMPROJ_SHA256
    {
        return Err(ServiceError::new(
            ServiceErrorKind::ModelNotPrepared,
            "Vision projector receipt differs from the compiled pinned artifact identity; repeat --with-mmproj preparation",
        ));
    }
    let path = root.join(ORCA_QWEN_MMPROJ_FILE);
    let file = std::fs::metadata(&path).map_err(|_| ServiceError::new(ServiceErrorKind::ModelNotPrepared, "Prepared vision projector file is missing or inaccessible; repeat --with-mmproj preparation"))?;
    if !file.is_file() || file.len() != ORCA_QWEN_MMPROJ_BYTES {
        return Err(ServiceError::new(
            ServiceErrorKind::ModelNotPrepared,
            "Vision projector must be a regular file of the pinned byte size",
        ));
    }
    Ok(GgufProjectorOptions {
        path,
        expected_bytes: ORCA_QWEN_MMPROJ_BYTES,
        expected_sha256: ORCA_QWEN_MMPROJ_SHA256.into(),
    })
}
