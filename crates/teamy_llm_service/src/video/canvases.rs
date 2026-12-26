use super::ObservationTime;

#[derive(Clone, facet::Facet)]
#[facet(deny_unknown_fields)]
pub struct VideoCanvases {
    pub at_ms: ObservationTime,
    pub fps: u32,
    pub images: Vec<String>,
    pub positions: Vec<u32>,
    pub question: Option<String>,
}
