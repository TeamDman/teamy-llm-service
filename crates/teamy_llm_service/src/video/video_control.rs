/// The reference renderer can explicitly stay silent after an observation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, facet::Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum VideoControl {
    Silence,
    Response,
}
