//! Typed image transport and bounded, owner-thread vision prefill.

use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::time::Instant;

use eyre::{Result, WrapErr, ensure, eyre};
use makepad_ai_llm::{
    LlamaSession, VisionConfig, VisionExecutionConfig, VisionTower, calc_size_preserved_ratio,
    preprocess_rgb8,
};
use sha2::{Digest, Sha256};

use crate::{
    GenerateJob, GgufGenerationOptions, check, makepad_error, open_model_for_verification,
    validate_prompt_identity,
};

const VISION_START: &str = "<|vision_start|>";
const VISION_END: &str = "<|vision_end|>";
const MAX_IMAGES: usize = 4;
const MAX_RGB_BYTES: usize = 64 * 1024 * 1024;
const MAX_IMAGE_DIMENSION: usize = 4096;
const ORCA_PROJECTOR_BYTES: u64 = 931_145_984;
const ORCA_PROJECTOR_SHA256: &str =
    "add205b7bfdb3f71f6da36b0a82aa20928dd829a920878c602628cdfbebc5288";

/// Frozen projector identity selected by the caller's model catalogue.
#[derive(Clone, Debug)]
pub struct GgufProjectorOptions {
    pub path: PathBuf,
    pub expected_sha256: String,
    pub expected_bytes: u64,
}

impl GgufProjectorOptions {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.expected_bytes > 0
                && self.expected_sha256.len() == 64
                && self
                    .expected_sha256
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit()),
            "Projector requires a nonzero frozen size and a SHA-256 identity"
        );
        ensure!(
            self.expected_bytes == ORCA_PROJECTOR_BYTES
                && self
                    .expected_sha256
                    .eq_ignore_ascii_case(ORCA_PROJECTOR_SHA256),
            "This adapter supports only the pinned OrcaRouter Qwen3.8 27B vision projector identity"
        );
        Ok(())
    }

    /// Count image sequence positions using the compiled, pinned projector configuration.
    /// This pure input preflight never opens or parses an unverified artifact. The CUDA owner
    /// verifies every projector byte before parsing its metadata or loading its weights.
    pub fn image_token_count_for_dimensions(&self, width: usize, height: usize) -> Result<usize> {
        validate_dimensions(width, height)?;
        let config = self.pinned_config()?;
        let (tokens_w, tokens_h) = image_grid(width, height, &config)?;
        tokens_w
            .checked_mul(tokens_h)
            .ok_or_else(|| eyre!("Image position overflow"))
    }

    fn pinned_config(&self) -> Result<VisionConfig> {
        self.validate()?;
        Ok(pinned_projector_config())
    }
}

/// Obtained from a bounded GGUF-header read after full SHA verification of the pinned artifact.
/// Image min/max metadata is absent in that file; the pinned tower's defaults are explicit here.
fn pinned_projector_config() -> VisionConfig {
    VisionConfig {
        image_size: 768,
        patch_size: 16,
        n_embd: 1152,
        n_ffn: 4304,
        n_layers: 27,
        n_heads: 16,
        proj_dim: 5120,
        n_merge: 2,
        eps: 1e-6,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
        min_pixels: 8192,
        max_pixels: 4_194_304,
    }
}

/// Decoded, interleaved RGB8. Decoding and filesystem access belong to the service.
#[derive(Clone, Debug)]
pub struct GgufImageInput {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

/// Fully framed text interleaved with the images occupying those sequence positions.
#[derive(Clone, Debug)]
pub enum GgufPromptPart {
    Text(String),
    Image(GgufImageInput),
}

pub(crate) fn validate_parts(
    parts: &[GgufPromptPart],
    options: &GgufGenerationOptions,
) -> Result<()> {
    let mut text_bytes = 0usize;
    let mut rgb_bytes = 0usize;
    let mut images = 0usize;
    for (index, part) in parts.iter().enumerate() {
        match part {
            GgufPromptPart::Text(text) => {
                text_bytes = text_bytes
                    .checked_add(text.len())
                    .ok_or_else(|| eyre!("Prompt size overflow"))?;
            }
            GgufPromptPart::Image(image) => {
                images += 1;
                ensure!(
                    images <= MAX_IMAGES,
                    "At most {MAX_IMAGES} images are supported per prompt"
                );
                validate_rgb(image)?;
                rgb_bytes = rgb_bytes
                    .checked_add(image.rgb.len())
                    .ok_or_else(|| eyre!("Image size overflow"))?;
                ensure!(
                    rgb_bytes <= MAX_RGB_BYTES,
                    "Decoded prompt images exceed 64 MiB"
                );
                ensure!(
                    index > 0
                        && matches!(&parts[index - 1], GgufPromptPart::Text(text) if text.ends_with(VISION_START))
                        && matches!(parts.get(index + 1), Some(GgufPromptPart::Text(text)) if text.starts_with(VISION_END)),
                    "Each image requires adjacent server-owned vision start/end text markers"
                );
            }
        }
    }
    ensure!(text_bytes > 0, "Empty framed prompt");
    options.validate("bounded mixed prompt")
}

fn validate_rgb(image: &GgufImageInput) -> Result<()> {
    // The pinned bilinear preprocessor requires two source pixels per axis.
    validate_dimensions(image.width, image.height)?;
    let expected = image
        .width
        .checked_mul(image.height)
        .and_then(|pixels| pixels.checked_mul(3));
    ensure!(
        expected == Some(image.rgb.len()),
        "RGB8 size differs from decoded image dimensions"
    );
    ensure!(
        image.rgb.len() <= MAX_RGB_BYTES,
        "Decoded image exceeds 64 MiB"
    );
    Ok(())
}

fn validate_dimensions(width: usize, height: usize) -> Result<()> {
    ensure!(
        (2..=MAX_IMAGE_DIMENSION).contains(&width) && (2..=MAX_IMAGE_DIMENSION).contains(&height),
        "Image dimensions must each be in 2..={MAX_IMAGE_DIMENSION} pixels"
    );
    Ok(())
}

fn validate_vision_config(config: &VisionConfig, embedding_length: usize) -> Result<()> {
    let expected = pinned_projector_config();
    ensure!(
        embedding_length == expected.proj_dim
            && config.proj_dim == expected.proj_dim
            && config.image_size == expected.image_size
            && config.patch_size == expected.patch_size
            && config.n_merge == expected.n_merge
            && config.n_layers == expected.n_layers
            && config.n_embd == expected.n_embd
            && config.n_ffn == expected.n_ffn
            && config.n_heads == expected.n_heads,
        "Projector layout differs from the compiled pinned OrcaRouter vision configuration"
    );
    ensure!(
        config.min_pixels == expected.min_pixels
            && config.max_pixels == expected.max_pixels
            && config.eps.to_bits() == expected.eps.to_bits()
            && config.image_mean.map(f32::to_bits) == expected.image_mean.map(f32::to_bits)
            && config.image_std.map(f32::to_bits) == expected.image_std.map(f32::to_bits),
        "Projector preprocessing differs from the compiled pinned OrcaRouter vision configuration"
    );
    Ok(())
}

pub(crate) fn checked_token_ids(ids: &[i32]) -> Result<Vec<usize>> {
    ids.iter()
        .copied()
        .map(|id| usize::try_from(id).map_err(|_| eyre!("Prompt contains a negative token ID")))
        .collect()
}

fn image_grid(width: usize, height: usize, config: &VisionConfig) -> Result<(usize, usize)> {
    let (width, height) = calc_size_preserved_ratio(
        width,
        height,
        config.align_size(),
        config.min_pixels,
        config.max_pixels,
    );
    let tokens_w = width / config.align_size();
    let tokens_h = height / config.align_size();
    ensure!(
        tokens_w > 0 && tokens_h > 0,
        "Projector preprocessing produced an empty image grid"
    );
    Ok((tokens_w, tokens_h))
}

enum PrefillPart<'a> {
    Tokens(Vec<i32>),
    Image {
        input: &'a GgufImageInput,
        tokens_w: usize,
        tokens_h: usize,
    },
}

/// Host replay record. Encoded images survive suspension, so replay does not re-run the tower.
pub(crate) enum PreparedPart {
    Tokens(Vec<i32>),
    Image {
        embeddings: Vec<f32>,
        tokens_w: usize,
        tokens_h: usize,
    },
}

pub(crate) struct VisionOwner {
    options: Option<GgufProjectorOptions>,
    device_id: i32,
    embedding_length: u32,
    tower: Option<VisionTower>,
    /// Preserve ordinary-write exclusion from verification through all lazy tower use.
    projector_file: Option<File>,
}

impl VisionOwner {
    pub(crate) fn new(
        options: Option<GgufProjectorOptions>,
        device_id: i32,
        embedding_length: u32,
    ) -> Self {
        Self {
            options,
            device_id,
            embedding_length,
            tower: None,
            projector_file: None,
        }
    }

    pub(crate) fn vision_allocation_forecast(&self) -> Option<u64> {
        self.options.as_ref().map(|options| {
            options
                .expected_bytes
                .saturating_mul(2)
                .saturating_add(512 << 20)
        })
    }
    pub(crate) fn cuda_device_bytes(&self) -> usize {
        self.tower
            .as_ref()
            .map_or(0, VisionTower::cuda_device_bytes)
    }
    pub(crate) fn configure(&mut self, options: GgufProjectorOptions) -> Result<()> {
        options.validate()?;
        if self.tower.is_some() {
            let current = self
                .options
                .as_ref()
                .ok_or_else(|| eyre!("Loaded vision tower lost its artifact identity"))?;
            ensure!(
                current.expected_bytes == options.expected_bytes
                    && current
                        .expected_sha256
                        .eq_ignore_ascii_case(&options.expected_sha256),
                "Cannot change the projector identity of a loaded vision tower"
            );
            return Ok(());
        }
        self.options = Some(options);
        Ok(())
    }

    fn load(&mut self, job: &GenerateJob, started: Instant) -> Result<()> {
        if self.tower.is_some() {
            return Ok(());
        }
        let options = self.options.as_ref().ok_or_else(|| {
            eyre!(
                "Selected model has no verified vision projector; prepare its matching mmproj first"
            )
        })?;
        options.validate()?;
        check(&job.options, &job.stop, started)?;
        let _span =
            tracing::debug_span!("gguf_vision_load", projector_bytes = options.expected_bytes)
                .entered();
        let mut file = open_model_for_verification(&options.path)?;
        ensure!(
            file.metadata()?.len() == options.expected_bytes,
            "Projector size differs from the frozen identity"
        );
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 1024 * 1024];
        loop {
            check(&job.options, &job.stop, started)?;
            let count = file
                .read(&mut buffer)
                .wrap_err("Reading vision projector failed")?;
            if count == 0 {
                break;
            }
            hasher.update(&buffer[..count]);
        }
        let digest = format!("{:x}", hasher.finalize());
        ensure!(
            digest.eq_ignore_ascii_case(&options.expected_sha256),
            "Projector SHA-256 differs from the frozen identity"
        );
        check(&job.options, &job.stop, started)?;
        let path = options
            .path
            .to_str()
            .ok_or_else(|| eyre!("Projector path is not UTF-8"))?;
        let tower =
            VisionTower::load_on_cuda(path, VisionExecutionConfig::default(), self.device_id, 1)
                .map_err(makepad_error)?;
        check(&job.options, &job.stop, started)?;
        validate_vision_config(&tower.config, self.embedding_length as usize)?;
        tracing::debug!(device = %tower.device_description(), projection_dim = tower.config.proj_dim, graph_cache_cap = 1, "Resident Qwen vision tower prepared");
        self.projector_file = Some(file);
        self.tower = Some(tower);
        Ok(())
    }

    pub(crate) fn prepare_parts(
        &mut self,
        session: &LlamaSession,
        parts: &[GgufPromptPart],
        job: &GenerateJob,
        started: Instant,
    ) -> Result<(Vec<PreparedPart>, Vec<usize>, usize)> {
        validate_parts(parts, &job.options)?;
        let images = parts
            .iter()
            .any(|part| matches!(part, GgufPromptPart::Image(_)));
        if !images {
            let text = parts
                .iter()
                .filter_map(|part| match part {
                    GgufPromptPart::Text(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect::<String>();
            let ids = session
                .vocab()
                .tokenize(&text, false, true)
                .map_err(makepad_error)?;
            let unsigned = checked_token_ids(&ids)?;
            ensure!(
                !ids.is_empty(),
                "Rendered prompt tokenized to an empty sequence"
            );
            validate_prompt_identity(&unsigned, job.options.expected_prompt_token_ids.as_deref())?;
            return Ok((vec![PreparedPart::Tokens(ids)], unsigned, 0));
        }
        let config = match &self.tower {
            Some(tower) => tower.config.clone(),
            None => self.options.as_ref().ok_or_else(|| eyre!("Selected model has no verified vision projector; prepare its matching mmproj first"))?.pinned_config()?,
        };
        let pad = session
            .vocab()
            .token_id("<|image_pad|>")
            .ok_or_else(|| eyre!("Selected model vocabulary has no image pad token"))?;
        let mut text_ids = Vec::new();
        let mut prompt_ids = Vec::new();
        let mut staged = Vec::new();
        let mut image_token_count = 0;
        for part in parts {
            match part {
                GgufPromptPart::Text(text) => {
                    let ids = session
                        .vocab()
                        .tokenize(text, false, true)
                        .map_err(makepad_error)?;
                    let unsigned = checked_token_ids(&ids)?;
                    text_ids.extend_from_slice(&unsigned);
                    prompt_ids.extend_from_slice(&unsigned);
                    staged.push(PrefillPart::Tokens(ids));
                }
                GgufPromptPart::Image(input) => {
                    let (tokens_w, tokens_h) = image_grid(input.width, input.height, &config)?;
                    let count = tokens_w
                        .checked_mul(tokens_h)
                        .ok_or_else(|| eyre!("Image position overflow"))?;
                    image_token_count += count;
                    prompt_ids.extend(std::iter::repeat_n(
                        usize::try_from(pad).map_err(|_| eyre!("Negative image pad token"))?,
                        count,
                    ));
                    staged.push(PrefillPart::Image {
                        input,
                        tokens_w,
                        tokens_h,
                    });
                }
            }
        }
        validate_prompt_identity(&text_ids, job.options.expected_prompt_token_ids.as_deref())?;
        // The separately encoded identity is verified before loading or using vision weights.
        self.load(job, started)?;
        let mut prepared = Vec::new();
        for part in staged {
            check(&job.options, &job.stop, started)?;
            match part {
                PrefillPart::Tokens(ids) => prepared.push(PreparedPart::Tokens(ids)),
                PrefillPart::Image {
                    input,
                    tokens_w,
                    tokens_h,
                } => {
                    let image = preprocess_rgb8(&input.rgb, input.width, input.height, &config)
                        .map_err(makepad_error)?;
                    ensure!(
                        image.tokens_w() == tokens_w && image.tokens_h() == tokens_h,
                        "Image preflight grid differs from preprocessing"
                    );
                    check(&job.options, &job.stop, started)?;
                    let embeddings = self
                        .tower
                        .as_mut()
                        .ok_or_else(|| eyre!("Vision tower disappeared"))?
                        .encode(&image)
                        .map_err(makepad_error)?;
                    check(&job.options, &job.stop, started)?;
                    prepared.push(PreparedPart::Image {
                        embeddings,
                        tokens_w,
                        tokens_h,
                    });
                }
            }
        }
        Ok((prepared, prompt_ids, image_token_count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> GgufImageInput {
        GgufImageInput {
            rgb: vec![0; 12],
            width: 2,
            height: 2,
        }
    }

    #[test]
    fn rejects_unframed_and_invalid_images_before_runtime_access() {
        assert!(
            validate_parts(
                &[GgufPromptPart::Image(image())],
                &GgufGenerationOptions::default()
            )
            .is_err()
        );
        let parts = vec![
            GgufPromptPart::Text(VISION_START.into()),
            GgufPromptPart::Image(image()),
            GgufPromptPart::Text(VISION_END.into()),
        ];
        assert!(validate_parts(&parts, &GgufGenerationOptions::default()).is_ok());
        assert!(
            validate_rgb(&GgufImageInput {
                rgb: vec![],
                width: usize::MAX,
                height: 2
            })
            .is_err()
        );
        assert!(
            validate_rgb(&GgufImageInput {
                rgb: vec![0; 3],
                width: 1,
                height: 1
            })
            .is_err()
        );
    }

    #[test]
    fn projector_requires_real_identity_before_file_access() {
        let options = GgufProjectorOptions {
            path: "missing.gguf".into(),
            expected_sha256: ORCA_PROJECTOR_SHA256.into(),
            expected_bytes: ORCA_PROJECTOR_BYTES,
        };
        assert!(options.validate().is_ok());
        let bad = GgufProjectorOptions {
            expected_sha256: "not-a-digest".into(),
            ..options
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn configuring_pending_projector_does_not_read_the_artifact() {
        let mut owner = VisionOwner::new(None, 0, 5120);
        let options = GgufProjectorOptions {
            path: "missing.gguf".into(),
            expected_sha256: ORCA_PROJECTOR_SHA256.into(),
            expected_bytes: ORCA_PROJECTOR_BYTES,
        };
        owner.configure(options.clone()).unwrap();
        assert!(owner.tower.is_none());
        assert_eq!(owner.options.as_ref().unwrap().path, options.path);
        owner
            .configure(GgufProjectorOptions {
                path: "also-missing.gguf".into(),
                ..options
            })
            .unwrap();
        assert!(owner.tower.is_none());
    }

    #[test]
    fn context_preflight_never_opens_missing_projector_and_rejects_unpinned_identity() {
        let projector = GgufProjectorOptions {
            path: "nonexistent-projector.gguf".into(),
            expected_sha256: ORCA_PROJECTOR_SHA256.into(),
            expected_bytes: ORCA_PROJECTOR_BYTES,
        };
        assert_eq!(
            projector
                .image_token_count_for_dimensions(512, 512)
                .unwrap(),
            256
        );
        let unpinned = GgufProjectorOptions {
            expected_sha256: "a".repeat(64),
            ..projector
        };
        assert!(unpinned.image_token_count_for_dimensions(512, 512).is_err());
    }

    #[test]
    fn verified_projector_configuration_must_match_all_compiled_preprocessing_values() {
        let config = pinned_projector_config();
        assert!(validate_vision_config(&config, 5120).is_ok());
        assert!(validate_vision_config(&config, 4096).is_err());
        let mut drifted = config.clone();
        drifted.min_pixels += 1024;
        assert!(validate_vision_config(&drifted, 5120).is_err());
        let mut drifted = config.clone();
        drifted.image_mean[1] = 0.6;
        assert!(validate_vision_config(&drifted, 5120).is_err());
        let mut drifted = config;
        drifted.eps = 1e-5;
        assert!(validate_vision_config(&drifted, 5120).is_err());
    }

    #[test]
    fn image_grid_counts_merged_positions_instead_of_rgb_pixels() {
        let config = VisionConfig {
            image_size: 384,
            patch_size: 16,
            n_embd: 1152,
            n_ffn: 4304,
            n_layers: 27,
            n_heads: 16,
            proj_dim: 5120,
            n_merge: 2,
            eps: 1e-6,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            min_pixels: 8 * 32 * 32,
            max_pixels: 4096 * 32 * 32,
        };
        assert_eq!(image_grid(512, 512, &config).unwrap(), (16, 16));
        let minimum = image_grid(2, 2, &config).unwrap();
        assert!(minimum.0 * minimum.1 >= 8);
    }
}
