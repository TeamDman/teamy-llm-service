/// A branch number assigned by this call. Context resets do not recycle IDs.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, facet::Facet)]
#[facet(transparent)]
pub struct ResponseId(pub u64);
