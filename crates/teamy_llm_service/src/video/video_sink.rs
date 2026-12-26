use super::VideoEvent;
use eyre::{Result, WrapErr};

pub(crate) enum VideoSink {
    Local(tokio::sync::mpsc::Sender<VideoEvent>),
    #[cfg(feature = "vox")]
    Daemon(vox::Tx<VideoEvent>),
}

impl VideoSink {
    pub async fn closed(&self) {
        match self {
            Self::Local(sink) => sink.closed().await,
            #[cfg(feature = "vox")]
            Self::Daemon(sink) => sink.closed().await,
        }
    }

    pub async fn send(&self, event: VideoEvent) -> Result<()> {
        match self {
            Self::Local(sink) => sink
                .send(event)
                .await
                .wrap_err("video event receiver closed"),
            #[cfg(feature = "vox")]
            Self::Daemon(sink) => sink
                .send(event)
                .await
                .wrap_err("sending video event over Vox"),
        }
    }

    pub async fn finish(self) -> Result<()> {
        match self {
            Self::Local(_) => Ok(()),
            #[cfg(feature = "vox")]
            Self::Daemon(sink) => sink
                .close(Default::default())
                .await
                .wrap_err("closing video event channel"),
        }
    }
}
