use super::ObservationTime;

#[derive(Clone, facet::Facet)]
#[facet(deny_unknown_fields)]
pub struct VideoFrame {
    pub at_ms: ObservationTime,
    pub image: String,
    pub question: Option<String>,
}
