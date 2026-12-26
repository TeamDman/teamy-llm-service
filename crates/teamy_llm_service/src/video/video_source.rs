use super::VideoInput;
use eyre::Result;

pub(crate) enum VideoSource {
    Local(tokio::sync::mpsc::Receiver<VideoInput>),
    #[cfg(feature = "vox")]
    Daemon(vox::Rx<super::VideoDaemonRequest>),
}

impl VideoSource {
    pub async fn recv(&mut self) -> Result<Option<VideoInput>> {
        match self {
            Self::Local(source) => Ok(source.recv().await),
            #[cfg(feature = "vox")]
            Self::Daemon(source) => match super::VideoDaemonRequest::receive(source).await? {
                Some(super::VideoDaemonRequest::Input(value)) => Ok(Some(value)),
                Some(super::VideoDaemonRequest::Start { .. }) => {
                    Err(super::invalid("duplicate video Start").into())
                }
                None => Ok(None),
            },
        }
    }
}
