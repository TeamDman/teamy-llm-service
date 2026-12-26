use super::{ServiceError, invalid};

/// Per-session KV budget. Old visuals are compacted, never counted against
/// lifetime admission. One OV response reserves a control token plus its body.
#[derive(Clone, Copy, Debug, Eq, PartialEq, facet::Facet)]
pub struct VideoConfig {
    pub context_tokens: u32,
    pub answer_tokens: u32,
    pub frames: u32,
}

impl Default for VideoConfig {
    fn default() -> Self {
        Self {
            context_tokens: 4096,
            answer_tokens: 64,
            frames: 8,
        }
    }
}

impl VideoConfig {
    pub fn validate(self) -> Result<(), ServiceError> {
        if self.context_tokens > 4096 {
            return Err(invalid(
                "OneVision BF16 pilot supports up to 4096 context tokens",
            ));
        }
        if self.answer_tokens == 0 || self.answer_tokens.saturating_add(1) >= self.context_tokens {
            return Err(invalid(
                "reserve a positive answer, one control token and room for input",
            ));
        }
        if self.frames < 2 {
            return Err(invalid(
                "at least two frames are needed for half-window replay",
            ));
        }
        Ok(())
    }
}
