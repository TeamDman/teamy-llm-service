//! Explicit local-versus-daemon selection using Figue's optional-value flag.
use eyre::{Result, ensure};
use facet::Facet;
use figue as args;

#[derive(Clone, Debug, Default, PartialEq, Eq, Facet)]
pub struct DaemonArgs {
    /// Use the running local daemon; optionally provide its local:// endpoint.
    /// A bare flag before prompt text needs --: --daemon -- "Question".
    #[facet(args::named)]
    pub daemon: Option<Option<String>>,
    /// Explicitly use in-process inference (the default). Conflicts with --daemon.
    #[facet(args::named, default)]
    pub no_daemon: bool,
}
impl DaemonArgs {
    pub fn endpoint(&self) -> Result<Option<String>> {
        ensure!(
            !(self.daemon.is_some() && self.no_daemon),
            "--daemon and --no-daemon cannot be combined"
        );
        let Some(endpoint) = &self.daemon else {
            return Ok(None);
        };
        let endpoint = endpoint
            .clone()
            .unwrap_or_else(crate::cli::serve::default_local_address);
        crate::cli::serve::validate_local_address(&endpoint)?;
        Ok(Some(endpoint))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_local_default_and_conflict_are_validated_without_io() {
        assert!(DaemonArgs::default().endpoint().unwrap().is_none());
        assert!(
            DaemonArgs {
                no_daemon: true,
                ..Default::default()
            }
            .endpoint()
            .unwrap()
            .is_none()
        );
        assert_eq!(
            DaemonArgs {
                daemon: Some(None),
                no_daemon: false
            }
            .endpoint()
            .unwrap(),
            Some(crate::cli::serve::default_local_address())
        );
        assert!(
            DaemonArgs {
                daemon: Some(None),
                no_daemon: true
            }
            .endpoint()
            .is_err()
        );
        assert!(
            DaemonArgs {
                daemon: Some(Some(String::new())),
                no_daemon: false
            }
            .endpoint()
            .is_err()
        );
    }
}
