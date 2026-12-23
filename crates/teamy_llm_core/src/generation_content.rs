//! Ordered generation inputs. Acquisition and image decoding happen outside these contracts.
use arbitrary::Arbitrary;
use facet::Facet;

pub const MAX_GENERATION_IMAGE_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_GENERATION_TOTAL_IMAGE_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_GENERATION_IMAGES: usize = 4;
pub const MAX_GENERATION_TEXT_BYTES: usize = 2 * 1024 * 1024;

#[repr(u8)]
#[derive(Clone, Debug, PartialEq, Eq, Facet, Arbitrary)]
#[facet(tag = "kind", rename_all = "kebab-case")]
pub enum GenerateContentPart {
    Text {
        text: String,
    },
    /// Encoded PNG/JPEG. No path is sent to the resident service.
    Image {
        data: Vec<u8>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Facet, Arbitrary)]
#[facet(rename_all = "kebab-case", deny_unknown_fields)]
pub struct GenerateContent {
    pub version: u32,
    pub parts: Vec<GenerateContentPart>,
}

impl GenerateContent {
    pub fn validate(&self) -> Result<(), String> {
        if self.version != 1 {
            return Err("Unsupported generation content version; expected 1".into());
        }
        if self.parts.is_empty() || self.parts.len() > 1024 {
            return Err("Generation content requires 1–1024 ordered parts".into());
        }
        let mut text_bytes = 0usize;
        let mut image_bytes = 0usize;
        let mut images = 0usize;
        for part in &self.parts {
            match part {
                GenerateContentPart::Text { text } => {
                    text_bytes = text_bytes
                        .checked_add(text.len())
                        .ok_or("Text size overflow")?;
                }
                GenerateContentPart::Image { data } => {
                    images += 1;
                    if data.is_empty() || data.len() > MAX_GENERATION_IMAGE_BYTES {
                        return Err(
                            "Each image must contain 1 byte through 8 MiB of encoded PNG/JPEG"
                                .into(),
                        );
                    }
                    image_bytes = image_bytes
                        .checked_add(data.len())
                        .ok_or("Image size overflow")?;
                }
            }
        }
        if images > MAX_GENERATION_IMAGES || image_bytes > MAX_GENERATION_TOTAL_IMAGE_BYTES {
            return Err(
                "Generation accepts at most 4 images and 16 MiB of encoded images per request"
                    .into(),
            );
        }
        if text_bytes > MAX_GENERATION_TEXT_BYTES || (images == 0 && text_bytes == 0) {
            return Err(
                "Generation text must be nonempty unless images are present, and at most 2 MiB"
                    .into(),
            );
        }
        Ok(())
    }

    #[must_use]
    pub fn contains_images(&self) -> bool {
        self.parts
            .iter()
            .any(|part| matches!(part, GenerateContentPart::Image { .. }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_and_empty_content_fail_before_a_provider() {
        for content in [
            GenerateContent {
                version: 2,
                parts: vec![GenerateContentPart::Text {
                    text: "hello".into(),
                }],
            },
            GenerateContent {
                version: 1,
                parts: vec![],
            },
        ] {
            assert!(content.validate().is_err());
        }
    }

    #[test]
    fn image_limits_apply_to_every_occurrence() {
        let content = GenerateContent {
            version: 1,
            parts: vec![GenerateContentPart::Image { data: vec![1] }; MAX_GENERATION_IMAGES + 1],
        };
        assert!(content.validate().is_err());
        let content = GenerateContent {
            version: 1,
            parts: vec![GenerateContentPart::Image { data: vec![] }],
        };
        assert!(content.validate().is_err());
    }

    #[test]
    fn ordered_images_and_literal_text_are_valid_data() {
        let content = GenerateContent {
            version: 1,
            parts: vec![
                GenerateContentPart::Text {
                    text: "{% image \"literal.png\" %}".into(),
                },
                GenerateContentPart::Image { data: vec![1] },
            ],
        };
        assert!(content.validate().is_ok());
        assert!(content.contains_images());
    }
}
