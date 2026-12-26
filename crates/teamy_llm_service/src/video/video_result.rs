/// Completion is returned only after the sidecar exits and the last event drains.
#[derive(Default, Clone, Debug, Eq, PartialEq, facet::Facet)]
pub struct VideoResult {
    pub observations: u64,
    pub answers: u64,
    pub cancelled: u64,
}
