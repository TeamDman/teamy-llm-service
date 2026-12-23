use facet::Facet;

/// Empty argument record for CTMP commands that accept no parameters.
#[derive(Debug, Default, Clone, PartialEq, Eq, Facet)]
pub struct CtmpEmptyArgs {}
