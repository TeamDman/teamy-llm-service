use super::ObservationTime;

#[derive(Clone, facet::Facet)]
#[facet(deny_unknown_fields)]
pub struct VideoQuestion {
    pub at_ms: ObservationTime,
    pub text: String,
}
