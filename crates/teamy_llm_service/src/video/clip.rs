use super::ObservationTime;

#[derive(Clone, facet::Facet)]
#[facet(deny_unknown_fields)]
pub struct VideoClip {
    pub at_ms: ObservationTime,
    pub mp4: String,
    pub every_ms: u32,
    pub phase_ms: u32,
    pub question: Option<String>,
}
