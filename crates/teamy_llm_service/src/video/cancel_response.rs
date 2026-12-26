use super::ResponseId;

#[derive(Clone, facet::Facet)]
#[facet(deny_unknown_fields)]
pub struct CancelResponse {
    pub response: ResponseId,
}
