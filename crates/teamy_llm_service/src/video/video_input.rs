use super::{CancelResponse, VideoCanvases, VideoClip, VideoFrame, VideoQuestion};
use super::{ResponseId, ServiceError, VideoConfig, invalid};
use base64::{Engine, engine::general_purpose::STANDARD};

/// One bounded Vox item. Bytes are inline so a client can never request a
/// path, a stream URL or a mount on the service host.
#[derive(Clone, facet::Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum VideoInput {
    Frame(VideoFrame),
    Clip(VideoClip),
    /// One I+P pair, 16-pixel patches with row-major [source frame, y, x].
    Canvases(VideoCanvases),
    Question(VideoQuestion),
    Cancel(CancelResponse),
    /// Drain existing responses and clear the conversation, retaining the model.
    Reset,
}

impl VideoInput {
    // The pinned Vox stream transport admits 16 MiB messages. Reserve space
    // for Base64, the question, canvas coordinates and transport metadata.
    pub const MEDIA_BYTES: usize = 8 << 20;
    pub const RECORD_BYTES: usize = 15 << 20;

    fn media(encoded: &str, clip: bool) -> Result<usize, ServiceError> {
        if encoded.len() > Self::MEDIA_BYTES.div_ceil(3) * 4 {
            return Err(invalid("video input exceeds 8 MiB of inline media"));
        }
        let bytes = STANDARD
            .decode(encoded)
            .map_err(|error| invalid(format!("invalid media base64: {error}")))?;
        if clip {
            if bytes.get(4..8) != Some(b"ftyp") {
                return Err(invalid("expected a self-contained H.264 MP4 clip"));
            }
        } else if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") && !bytes.starts_with(b"\xff\xd8\xff") {
            return Err(invalid("expected a PNG or JPEG observation"));
        }
        Ok(bytes.len())
    }

    /// Check at both the CLI and the effect boundary. The guest checks the
    /// decoded pixels, exact token counts, timing and checkpoint merge layout.
    pub fn validate(&self, config: VideoConfig) -> Result<(), ServiceError> {
        let (at, bytes, prompt) = match self {
            Self::Frame(VideoFrame {
                at_ms,
                image,
                question,
            }) => (*at_ms, Self::media(image, false)?, question.as_deref()),
            Self::Clip(VideoClip {
                at_ms,
                mp4,
                every_ms,
                phase_ms,
                question,
            }) => {
                if *every_ms == 0 || phase_ms >= every_ms {
                    return Err(invalid(
                        "clip phase must be less than a positive sampling interval",
                    ));
                }
                (*at_ms, Self::media(mp4, true)?, question.as_deref())
            }
            Self::Canvases(VideoCanvases {
                at_ms,
                fps,
                images,
                positions,
                question,
            }) => {
                if config.frames / 2 < 2 {
                    return Err(invalid(
                        "I+P compaction requires a window of at least four frames",
                    ));
                }
                if !(1..=240).contains(fps) {
                    return Err(invalid("expected a codec source rate of 1 to 240 fps"));
                }
                let [anchor, peak] = images.as_slice() else {
                    return Err(invalid("expected one I and one P canvas"));
                };
                if positions.is_empty()
                    || !positions.len().is_multiple_of(6 * 9)
                    || positions.len() > 2 * 3 * 258048 / (16 * 16)
                {
                    return Err(invalid("invalid count of I+P source patch coordinates"));
                }
                let size = Self::media(anchor, false)? + Self::media(peak, false)?;
                (*at_ms, size, question.as_deref())
            }
            Self::Question(VideoQuestion { at_ms, text }) => (*at_ms, 0, Some(text.as_str())),
            Self::Cancel(CancelResponse {
                response: ResponseId(0),
            }) => return Err(invalid("response numbers start at one")),
            Self::Cancel(_) | Self::Reset => return Ok(()),
        };
        at.validate()?;
        if bytes > Self::MEDIA_BYTES {
            return Err(invalid("video input exceeds 8 MiB of inline media"));
        }
        if prompt.is_some_and(|text| text.trim().is_empty()) {
            return Err(invalid("a video question cannot be blank"));
        }
        Ok(())
    }
}
