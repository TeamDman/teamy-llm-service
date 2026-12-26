use super::{ObservationTime, ResponseId, VideoBackendFailure, VideoControl, VideoRejection};

/// Branch deltas can interleave with later observations. The answer text is
/// the upstream finalized text. A cancelled branch has no answer event.
#[derive(Clone, Debug, Eq, PartialEq, facet::Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum VideoEvent {
    Ready {
        load_us: u64,
        stage_us: u64,
        allocated_mib: u64,
    },
    Observed {
        at_ms: ObservationTime,
        control: VideoControl,
        response: Option<ResponseId>,
        source_tokens: u32,
        visual_tokens: u32,
        elapsed_us: u64,
    },
    Delta {
        response: ResponseId,
        text: String,
    },
    Answer {
        response: ResponseId,
        text: String,
        output_tokens: u32,
        /// Time between first and last generated body token on the worker.
        decode_us: u64,
        truncated: bool,
    },
    Cancelled {
        response: ResponseId,
        reason: String,
    },
    CancelResult {
        response: ResponseId,
        accepted: bool,
    },
    Compacted {
        at_ms: ObservationTime,
        frames: u32,
    },
    Reset {
        peak_mib: u64,
        reserved_mib: u64,
    },
    /// Sanitized worker failure. This can occur before Ready.
    Failed {
        reason: VideoBackendFailure,
    },
    /// A post-admission input failed validation. The session will fail
    /// without a Finished event. Discard any partial result.
    Rejected {
        reason: VideoRejection,
    },
    Finished {
        peak_mib: u64,
        reserved_mib: u64,
    },
}
