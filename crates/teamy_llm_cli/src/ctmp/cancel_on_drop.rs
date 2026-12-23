use teamy_cancellation::CancellationToken;
use tokio::task::JoinHandle;

/// Cancels an active invocation token and stops its control-watcher task on drop.
pub(crate) struct CancelOnDrop {
    token: Option<CancellationToken>,
    watcher: Option<JoinHandle<()>>,
}

impl CancelOnDrop {
    pub(crate) fn new(token: CancellationToken, watcher: JoinHandle<()>) -> Self {
        Self {
            token: Some(token),
            watcher: Some(watcher),
        }
    }

    pub(crate) fn disarm(&mut self) {
        self.token = None;
        if let Some(watcher) = self.watcher.take() {
            watcher.abort();
        }
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(token) = self.token.take() {
            token.request_cancel("CTMP invocation dropped");
        }
        if let Some(watcher) = self.watcher.take() {
            watcher.abort();
        }
    }
}
