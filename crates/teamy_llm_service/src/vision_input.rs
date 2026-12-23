//! Decode bounded, ordered generation content without filesystem or network acquisition.
//! Paths stay in the CLI; the resident service receives encoded PNG/JPEG bytes.

use std::io::Cursor;

use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};
use teamy_cancellation::CancellationToken;
use teamy_llm_core::{GenerateContent, GenerateContentPart, ServiceError, ServiceErrorKind};
use teamy_llm_makepad_gguf::{GgufImageInput, GgufPromptPart};

const MAX_IMAGE_DIMENSION: u32 = 4096;
const MAX_DECODED_RGB_BYTES: usize = 64 * 1024 * 1024;
const MAX_DECODER_ALLOC_BYTES: u64 = 64 * 1024 * 1024;

pub(crate) fn decode_content(
    content: &GenerateContent,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<GgufPromptPart>, ServiceError> {
    check_cancelled(cancel)?;
    content.validate().map_err(invalid_request)?;
    let mut parts = Vec::with_capacity(content.parts.len());
    let mut rgb_bytes = 0usize;
    let mut image_index = 0usize;
    for part in &content.parts {
        check_cancelled(cancel)?;
        match part {
            GenerateContentPart::Text { text } => {
                parts.push(GgufPromptPart::Text(text.clone()));
            }
            GenerateContentPart::Image { data } => {
                let _span = tracing::debug_span!(
                    "llm_decode_image",
                    image_index,
                    encoded_bytes = data.len()
                )
                .entered();
                let image = decode_image(data, &mut rgb_bytes, cancel)?;
                tracing::debug!(
                    width = image.width,
                    height = image.height,
                    rgb_bytes = image.rgb.len(),
                    total_rgb_bytes = rgb_bytes,
                    "Decoded ordered prompt image"
                );
                parts.push(GgufPromptPart::Image(image));
                image_index += 1;
            }
        }
    }
    check_cancelled(cancel)?;
    Ok(parts)
}

fn decode_image(
    data: &[u8],
    rgb_bytes: &mut usize,
    cancel: Option<&CancellationToken>,
) -> Result<GgufImageInput, ServiceError> {
    let format = image::guess_format(data)
        .map_err(|error| invalid_request(format!("Cannot identify encoded image: {error}")))?;
    if !matches!(format, ImageFormat::Png | ImageFormat::Jpeg) {
        return Err(invalid_request("Prompt images must be encoded PNG or JPEG"));
    }
    let mut reader = ImageReader::with_format(Cursor::new(data), format);
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
    limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
    limits.max_alloc = Some(MAX_DECODER_ALLOC_BYTES);
    reader.limits(limits);
    let decoder = reader.into_decoder();
    check_cancelled(cancel)?;
    let decoder =
        decoder.map_err(|error| invalid_request(format!("Cannot read image metadata: {error}")))?;
    let (width, height) = decoder.dimensions();
    let expected_rgb_bytes = reserve_rgb_budget(width, height, rgb_bytes)?;
    if decoder.total_bytes() > MAX_DECODER_ALLOC_BYTES {
        return Err(invalid_request(
            "Image decoder output exceeds the 64 MiB allocation limit",
        ));
    }
    check_cancelled(cancel)?;
    let decoded = DynamicImage::from_decoder(decoder);
    // Image decoders do not expose cancellation inside every CPU operation. Bound their work
    // before decoding, then observe cancellation immediately afterward, including error paths.
    check_cancelled(cancel)?;
    let decoded =
        decoded.map_err(|error| invalid_request(format!("Cannot decode prompt image: {error}")))?;
    let rgb = decoded.into_rgb8().into_raw();
    check_cancelled(cancel)?;
    if rgb.len() != expected_rgb_bytes {
        return Err(invalid_request(
            "Decoded RGB image size differs from its declared dimensions",
        ));
    }
    Ok(GgufImageInput {
        width: usize::try_from(width).map_err(|_| invalid_request("Image width overflow"))?,
        height: usize::try_from(height).map_err(|_| invalid_request("Image height overflow"))?,
        rgb,
    })
}

fn reserve_rgb_budget(width: u32, height: u32, total: &mut usize) -> Result<usize, ServiceError> {
    if !(2..=MAX_IMAGE_DIMENSION).contains(&width) || !(2..=MAX_IMAGE_DIMENSION).contains(&height) {
        return Err(invalid_request(
            "Image width and height must each be 2–4096 pixels",
        ));
    }
    let bytes = usize::try_from(width)
        .ok()
        .and_then(|width| {
            usize::try_from(height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| invalid_request("Decoded RGB image size overflow"))?;
    let next = total
        .checked_add(bytes)
        .filter(|next| *next <= MAX_DECODED_RGB_BYTES)
        .ok_or_else(|| {
            invalid_request("Decoded prompt images exceed the cumulative 64 MiB RGB limit")
        })?;
    *total = next;
    Ok(bytes)
}

fn invalid_request(message: impl Into<String>) -> ServiceError {
    ServiceError::new(ServiceErrorKind::InvalidRequest, message)
}

fn check_cancelled(cancel: Option<&CancellationToken>) -> Result<(), ServiceError> {
    let Some(cancel) = cancel else {
        return Ok(());
    };
    crate::bail_if_cancelled(cancel)
        .map_err(|error| ServiceError::new(ServiceErrorKind::Cancelled, error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageEncoder;

    fn png(width: u32, height: u32, pixel: [u8; 3]) -> Vec<u8> {
        let pixels = pixel.repeat(usize::try_from(width * height).unwrap());
        let mut encoded = Vec::new();
        image::codecs::png::PngEncoder::new(&mut encoded)
            .write_image(&pixels, width, height, image::ColorType::Rgb8.into())
            .unwrap();
        encoded
    }

    fn content(parts: Vec<GenerateContentPart>) -> GenerateContent {
        GenerateContent { version: 1, parts }
    }

    #[test]
    fn png_pixels_and_text_remain_in_their_original_sequence_positions() {
        let input = content(vec![
            GenerateContentPart::Text {
                text: "before {% image \"literal.png\" %}".into(),
            },
            GenerateContentPart::Image {
                data: png(2, 3, [255, 0, 0]),
            },
            GenerateContentPart::Text {
                text: "between".into(),
            },
            GenerateContentPart::Image {
                data: png(3, 2, [0, 0, 255]),
            },
            GenerateContentPart::Text {
                text: "after".into(),
            },
        ]);
        let parts = decode_content(&input, None).unwrap();
        assert_eq!(parts.len(), 5);
        assert!(
            matches!(&parts[0], GgufPromptPart::Text(text) if text == "before {% image \"literal.png\" %}")
        );
        assert!(matches!(&parts[2], GgufPromptPart::Text(text) if text == "between"));
        assert!(matches!(&parts[4], GgufPromptPart::Text(text) if text == "after"));
        let GgufPromptPart::Image(first) = &parts[1] else {
            panic!("first image");
        };
        assert_eq!((first.width, first.height), (2, 3));
        assert_eq!(first.rgb, [255, 0, 0].repeat(6));
        let GgufPromptPart::Image(second) = &parts[3] else {
            panic!("second image");
        };
        assert_eq!((second.width, second.height), (3, 2));
        assert_eq!(second.rgb, [0, 0, 255].repeat(6));
    }

    #[test]
    fn jpeg_is_detected_from_encoded_bytes_and_decoded_to_rgb() {
        let mut data = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut data, 95)
            .encode(
                &[200, 50, 20].repeat(4),
                2,
                2,
                image::ColorType::Rgb8.into(),
            )
            .unwrap();
        let parts =
            decode_content(&content(vec![GenerateContentPart::Image { data }]), None).unwrap();
        let GgufPromptPart::Image(image) = &parts[0] else {
            panic!("JPEG image");
        };
        assert_eq!((image.width, image.height, image.rgb.len()), (2, 2, 12));
        assert!(
            image
                .rgb
                .as_chunks::<3>()
                .0
                .iter()
                .all(|pixel| pixel[0] > pixel[1] && pixel[1] > pixel[2])
        );
    }

    #[test]
    fn malformed_unsupported_and_out_of_bounds_images_are_invalid_requests() {
        for data in [
            b"GIF89aunsupported".to_vec(),
            b"\x89PNG\r\n\x1a\ntruncated".to_vec(),
            png(1, 2, [0, 0, 0]),
            png(4097, 2, [0, 0, 0]),
        ] {
            let error = decode_content(&content(vec![GenerateContentPart::Image { data }]), None)
                .unwrap_err();
            assert_eq!(error.kind, ServiceErrorKind::InvalidRequest);
        }
    }

    #[test]
    fn cumulative_rgb_budget_is_checked_before_allocating_the_next_image() {
        let mut total = 0;
        assert_eq!(
            reserve_rgb_budget(4096, 4096, &mut total).unwrap(),
            48 * 1024 * 1024
        );
        let original = total;
        assert_eq!(
            reserve_rgb_budget(4096, 4096, &mut total).unwrap_err().kind,
            ServiceErrorKind::InvalidRequest
        );
        assert_eq!(total, original);
        assert_eq!(reserve_rgb_budget(2, 2, &mut total).unwrap(), 12);
    }

    #[test]
    fn cancellation_and_contract_validation_precede_image_decoding() {
        let cancel = CancellationToken::new();
        cancel.request_cancel("cancel before decoding");
        let malformed = content(vec![GenerateContentPart::Image {
            data: b"not an image".to_vec(),
        }]);
        assert_eq!(
            decode_content(&malformed, Some(&cancel)).unwrap_err().kind,
            ServiceErrorKind::Cancelled
        );
        let invalid_version = GenerateContent {
            version: 2,
            parts: malformed.parts,
        };
        assert_eq!(
            decode_content(&invalid_version, None).unwrap_err().kind,
            ServiceErrorKind::InvalidRequest
        );
    }
}
