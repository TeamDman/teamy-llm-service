//! Only this runner's successful Podman create can supply an ID for teardown.
use eyre::{Result, ensure};

pub(in crate::video) struct ContainerId(String);

impl ContainerId {
    pub(super) fn from_create(id: String) -> Result<Self> {
        ensure!(
            id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()),
            "Podman did not return a full container ID"
        );
        Ok(Self(id))
    }

    pub(in crate::video) fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for ContainerId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_full_ids_can_be_used_for_worker_teardown() -> Result<()> {
        let full = "ab12".repeat(16);
        assert_eq!(ContainerId::from_create(full.clone())?.as_str(), full);
        for other in [
            "teamy-ov25-1-0".into(),
            "a".repeat(12),
            "z".repeat(64),
            format!("{full}\n{full}"),
        ] {
            assert!(ContainerId::from_create(other).is_err());
        }
        Ok(())
    }
}
