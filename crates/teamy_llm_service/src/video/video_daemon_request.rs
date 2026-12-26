use super::{VideoConfig, VideoInput};

/// The cache and runtime come from the local server. Start must be first
/// and may occur exactly once, even after a context reset.
#[derive(facet::Facet)]
#[repr(u8)]
pub enum VideoDaemonRequest {
    Start {
        config: VideoConfig,
        log_filter: String,
    },
    Input(VideoInput),
}

#[cfg(feature = "vox")]
impl VideoDaemonRequest {
    pub(crate) async fn receive(
        source: &mut vox::Rx<Self>,
    ) -> Result<Option<Self>, super::ServiceError> {
        let Some(item) = source.recv().await.map_err(|error| {
            super::ServiceError::new(
                super::ServiceErrorKind::Cancelled,
                format!("video stream disconnected: {error}"),
            )
        })?
        else {
            return Ok(None);
        };
        let mut value = None;
        drop(item.map(|item| value = Some(item)));
        value.map(Some).ok_or_else(|| {
            super::ServiceError::new(
                super::ServiceErrorKind::Internal,
                "missing video input projection",
            )
        })
    }
}
