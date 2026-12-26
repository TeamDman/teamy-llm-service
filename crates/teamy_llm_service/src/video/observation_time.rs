/// Milliseconds since this observation sequence began, independent of arrival time.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, facet::Facet)]
#[facet(transparent)]
pub struct ObservationTime(pub u64);

impl ObservationTime {
    pub(crate) fn validate(self) -> Result<(), super::ServiceError> {
        // Both the OV clock and the JSON ABI convert to IEEE-754 doubles.
        if self.0 > (1_u64 << 53) - 1 {
            return Err(super::invalid(
                "timestamp cannot be represented as exact milliseconds",
            ));
        }
        Ok(())
    }
}
