#[derive(facet::Facet)]
pub(super) struct Asset {
    pub path: String,
    pub size: u64,
    pub sha256: String,
    #[facet(default)]
    pub url: Option<String>,
}
