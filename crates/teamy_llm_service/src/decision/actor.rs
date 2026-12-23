//! One bounded numerical owner. Julia tensors stay on their loading thread.
use std::sync::{Arc, Mutex, RwLock, TryLockError, mpsc};
use std::time::Duration;

use teamy_cancellation::CancellationToken;
use teamy_llm_burn_qwen35::paths::AppHome;
use teamy_llm_core::{ServiceError, ServiceErrorKind};
use tokio::sync::oneshot;

use super::{DecideOutput, DecisionConfig, DecisionEngine, MAX_REQUEST_BYTES};

const QUEUE_CAPACITY: usize = 8;
const POLL_INTERVAL: Duration = Duration::from_millis(25);

trait Evaluator {
    fn evaluate_json(
        &mut self,
        request: &[u8],
        cancellation: CancellationToken,
    ) -> eyre::Result<DecideOutput>;
}

impl Evaluator for DecisionEngine {
    fn evaluate_json(
        &mut self,
        request: &[u8],
        cancellation: CancellationToken,
    ) -> eyre::Result<DecideOutput> {
        DecisionEngine::evaluate_json(self, request, cancellation)
    }
}

type EngineFactory =
    dyn Fn(&DecisionConfig, &AppHome) -> eyre::Result<Box<dyn Evaluator>> + Send + Sync;

struct Job {
    config: DecisionConfig,
    request: String,
    cancellation: CancellationToken,
    reply: oneshot::Sender<Result<DecideOutput, ServiceError>>,
    dispatch: tracing::Dispatch,
    span: tracing::Span,
}

struct Inner {
    app_home: AppHome,
    gpu_queue: Arc<RwLock<()>>,
    sender: Mutex<Option<mpsc::SyncSender<Job>>>,
    shutdown: CancellationToken,
    active: Arc<Mutex<Option<CancellationToken>>>,
    factory: Arc<EngineFactory>,
    resident_info: Arc<Mutex<Option<crate::runtime_status::ResidentModel>>>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        // A never-started lazy owner has no lifecycle to cancel or log.
        if self.sender.get_mut().is_ok_and(|sender| sender.is_none()) {
            return;
        }
        self.shutdown.request_cancel("decision owner dropped");
        if let Ok(active) = self.active.lock()
            && let Some(token) = active.as_ref()
        {
            token.request_cancel("decision owner dropped");
        }
    }
}

/// Lazy, bounded, sequential resident Julia owner shared by service clones.
/// An evaluated engine is discarded on cancellation or failure while the GPU
/// queue is held. Cancellation before evaluation preserves untouched residency.
#[derive(Clone)]
pub struct DecisionActor(Arc<Inner>);

impl DecisionActor {
    #[must_use]
    pub fn new(app_home: AppHome, gpu_queue: Arc<RwLock<()>>) -> Self {
        Self::with_factory(
            app_home,
            gpu_queue,
            Arc::new(|config, app_home| {
                Ok(Box::new(DecisionEngine::new_in(
                    config.clone(),
                    app_home.clone(),
                )?))
            }),
        )
    }

    fn with_factory(
        app_home: AppHome,
        gpu_queue: Arc<RwLock<()>>,
        factory: Arc<EngineFactory>,
    ) -> Self {
        Self(Arc::new(Inner {
            app_home,
            gpu_queue,
            sender: Mutex::new(None),
            shutdown: CancellationToken::new(),
            active: Arc::new(Mutex::new(None)),
            factory,
            resident_info: Arc::new(Mutex::new(None)),
        }))
    }

    fn sender(&self) -> Result<mpsc::SyncSender<Job>, ServiceError> {
        let mut stored = self
            .0
            .sender
            .lock()
            .map_err(|_| internal("decision owner mutex poisoned"))?;
        if let Some(sender) = stored.as_ref() {
            return Ok(sender.clone());
        }
        let (sender, receiver) = mpsc::sync_channel(QUEUE_CAPACITY);
        let app_home = self.0.app_home.clone();
        let gpu_queue = self.0.gpu_queue.clone();
        let shutdown = self.0.shutdown.clone();
        let active = self.0.active.clone();
        let factory = self.0.factory.clone();
        let resident_info = self.0.resident_info.clone();
        std::thread::Builder::new()
            .name("teamy-julia-owner".into())
            .spawn(move || {
                run_owner(
                    receiver,
                    app_home,
                    gpu_queue,
                    shutdown,
                    active,
                    factory,
                    resident_info,
                )
            })
            .map_err(|error| internal(format!("cannot start decision owner: {error}")))?;
        *stored = Some(sender.clone());
        Ok(sender)
    }

    pub fn resident_model(&self) -> Option<crate::runtime_status::ResidentModel> {
        self.0
            .resident_info
            .lock()
            .ok()
            .and_then(|model| model.clone())
    }
    pub async fn evaluate_json(
        &self,
        config: DecisionConfig,
        request: String,
        cancellation: CancellationToken,
    ) -> Result<DecideOutput, ServiceError> {
        config
            .validate_for_ipc()
            .map_err(|error| invalid(error.to_string()))?;
        if request.len() > MAX_REQUEST_BYTES {
            return Err(invalid("request exceeds 2 MiB limit"));
        }
        // Reject malformed requests and unsupported images without allocating a
        // numerical owner or waiting behind unrelated GPU work.
        super::validate_request(&config, request.as_bytes())
            .map_err(|error| invalid(error.to_string()))?;
        check_cancelled(&cancellation)?;
        let sender = self.sender()?;
        let (reply, receiver) = oneshot::channel();
        let mut job = Job {
            config,
            request,
            cancellation: cancellation.clone(),
            reply,
            dispatch: tracing::dispatcher::get_default(Clone::clone),
            span: tracing::Span::current(),
        };
        let mut guard = CancelOnDrop {
            token: cancellation.clone(),
            armed: true,
        };
        loop {
            check_cancelled(&cancellation)?;
            match sender.try_send(job) {
                Ok(()) => break,
                Err(mpsc::TrySendError::Full(returned)) => job = returned,
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    return Err(internal("decision owner disconnected"));
                }
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
        // Await cooperative completion after cancellation: the worker owns
        // numerical state until its executing kernel and checks have finished.
        let result = receiver
            .await
            .map_err(|_| internal("decision owner stopped without a result"))?;
        guard.armed = false;
        result
    }
}

fn run_owner(
    receiver: mpsc::Receiver<Job>,
    app_home: AppHome,
    gpu_queue: Arc<RwLock<()>>,
    shutdown: CancellationToken,
    active: Arc<Mutex<Option<CancellationToken>>>,
    factory: Arc<EngineFactory>,
    resident_info: Arc<Mutex<Option<crate::runtime_status::ResidentModel>>>,
) {
    let mut resident: Option<(DecisionConfig, Box<dyn Evaluator>)> = None;
    while !shutdown.is_cancelled() {
        let job = match receiver.recv_timeout(POLL_INTERVAL) {
            Ok(job) => job,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        if let Ok(mut active) = active.lock() {
            *active = Some(job.cancellation.clone());
        }
        let result = tracing::dispatcher::with_default(&job.dispatch, || {
            job.span.in_scope(|| {
                evaluate_job(
                    &job,
                    &app_home,
                    &gpu_queue,
                    &shutdown,
                    factory.as_ref(),
                    &mut resident,
                )
            })
        });
        if let Ok(mut info) = resident_info.lock() {
            *info = if resident.is_some() {
                result
                    .as_ref()
                    .ok()
                    .map(|output| crate::runtime_status::ResidentModel {
                        model: output.model.clone(),
                        backend: format!("julia-{}", output.provider),
                        device: output.device.clone(),
                        allocation_bytes: None,
                    })
            } else {
                None
            };
        }
        let _ = job.reply.send(result);
        if let Ok(mut active) = active.lock() {
            *active = None;
        }
    }
    // Queued callers must receive a cancellation result instead of hanging
    // while their reply handles remain retained in this channel.
    for job in receiver.try_iter() {
        job.cancellation.request_cancel("decision owner stopped");
        let _ = job.reply.send(Err(cancelled("decision owner stopped")));
    }
}

fn evaluate_job(
    job: &Job,
    app_home: &AppHome,
    gpu_queue: &RwLock<()>,
    shutdown: &CancellationToken,
    factory: &EngineFactory,
    resident: &mut Option<(DecisionConfig, Box<dyn Evaluator>)>,
) -> Result<DecideOutput, ServiceError> {
    let _gpu_guard = {
        let _span = tracing::debug_span!("julia_wait_gpu_queue").entered();
        loop {
            check_cancelled(&job.cancellation)?;
            check_cancelled(shutdown)?;
            match gpu_queue.try_write() {
                Ok(guard) => break guard,
                Err(TryLockError::WouldBlock) => std::thread::sleep(POLL_INTERVAL),
                Err(TryLockError::Poisoned(_)) => return Err(internal("GPU queue mutex poisoned")),
            }
        }
    };
    if resident
        .as_ref()
        .is_none_or(|(config, _)| config != &job.config)
    {
        *resident = None;
        let engine = factory(&job.config, app_home).map_err(|error| invalid(error.to_string()))?;
        *resident = Some((job.config.clone(), engine));
    }
    let result = resident
        .as_mut()
        .expect("resident decision engine")
        .1
        .evaluate_json(job.request.as_bytes(), job.cancellation.clone())
        .map_err(|error| {
            if job.cancellation.is_cancelled() {
                cancelled(error.to_string())
            } else {
                ServiceError::new(ServiceErrorKind::BackendUnavailable, error.to_string())
            }
        });
    if result.is_err() || job.cancellation.is_cancelled() {
        // GPU tensors and their allocator state must be dropped before another
        // provider acquires the queue, and inside this request's tracing scope.
        *resident = None;
    }
    result
}

struct CancelOnDrop {
    token: CancellationToken,
    armed: bool,
}
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.token.request_cancel("decision caller disconnected");
        }
    }
}

fn check_cancelled(token: &CancellationToken) -> Result<(), ServiceError> {
    crate::bail_if_cancelled(token).map_err(|error| cancelled(error.to_string()))
}
fn invalid(message: impl Into<String>) -> ServiceError {
    ServiceError::new(ServiceErrorKind::InvalidRequest, message)
}
fn internal(message: impl Into<String>) -> ServiceError {
    ServiceError::new(ServiceErrorKind::Internal, message)
}
fn cancelled(message: impl Into<String>) -> ServiceError {
    ServiceError::new(ServiceErrorKind::Cancelled, message)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{config, output, request};
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct Fixture {
        calls: usize,
        entered: Arc<AtomicBool>,
        threads: Arc<Mutex<Vec<std::thread::ThreadId>>>,
    }
    impl Evaluator for Fixture {
        fn evaluate_json(
            &mut self,
            bytes: &[u8],
            token: CancellationToken,
        ) -> eyre::Result<DecideOutput> {
            self.threads
                .lock()
                .unwrap()
                .push(std::thread::current().id());
            let parsed = super::super::decode_request(bytes)?;
            if parsed.input.text.as_deref() == Some("block") {
                self.entered.store(true, Ordering::SeqCst);
                loop {
                    crate::bail_if_cancelled(&token)?;
                    std::thread::sleep(POLL_INTERVAL);
                }
            }
            self.calls += 1;
            Ok(output(if self.calls == 1 { 1.0 } else { 0.0 }))
        }
    }
    type FixtureParts = (
        DecisionActor,
        Arc<AtomicUsize>,
        Arc<AtomicBool>,
        Arc<Mutex<Vec<std::thread::ThreadId>>>,
    );
    fn fixture() -> FixtureParts {
        let builds = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(AtomicBool::new(false));
        let threads = Arc::new(Mutex::new(Vec::new()));
        let factory: Arc<EngineFactory> = {
            let builds = builds.clone();
            let entered = entered.clone();
            let threads = threads.clone();
            Arc::new(move |_, _| {
                builds.fetch_add(1, Ordering::SeqCst);
                threads.lock().unwrap().push(std::thread::current().id());
                Ok(Box::new(Fixture {
                    calls: 0,
                    entered: entered.clone(),
                    threads: threads.clone(),
                }))
            })
        };
        let actor = DecisionActor::with_factory(
            AppHome(std::path::PathBuf::from("unused")),
            Arc::new(RwLock::new(())),
            factory,
        );
        (actor, builds, entered, threads)
    }

    struct DropProbe {
        fixture: Fixture,
        queue: Arc<RwLock<()>>,
        drops: Arc<AtomicUsize>,
        unlocked_drop: Arc<AtomicBool>,
    }

    impl Evaluator for DropProbe {
        fn evaluate_json(
            &mut self,
            bytes: &[u8],
            token: CancellationToken,
        ) -> eyre::Result<DecideOutput> {
            if super::super::decode_request(bytes)?.input.text.as_deref() == Some("fail") {
                eyre::bail!("decision fixture failed");
            }
            self.fixture.evaluate_json(bytes, token)
        }
    }

    impl Drop for DropProbe {
        fn drop(&mut self) {
            if !matches!(self.queue.try_write(), Err(TryLockError::WouldBlock)) {
                self.unlocked_drop.store(true, Ordering::SeqCst);
            }
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn drop_fixture() -> (FixtureParts, Arc<AtomicUsize>, Arc<AtomicBool>) {
        let builds = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(AtomicBool::new(false));
        let threads = Arc::new(Mutex::new(Vec::new()));
        let queue = Arc::new(RwLock::new(()));
        let drops = Arc::new(AtomicUsize::new(0));
        let unlocked_drop = Arc::new(AtomicBool::new(false));
        let factory: Arc<EngineFactory> = {
            let builds = builds.clone();
            let entered = entered.clone();
            let threads = threads.clone();
            let queue = queue.clone();
            let drops = drops.clone();
            let unlocked_drop = unlocked_drop.clone();
            Arc::new(move |_, _| {
                builds.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(DropProbe {
                    fixture: Fixture {
                        calls: 0,
                        entered: entered.clone(),
                        threads: threads.clone(),
                    },
                    queue: queue.clone(),
                    drops: drops.clone(),
                    unlocked_drop: unlocked_drop.clone(),
                }))
            })
        };
        let actor = DecisionActor::with_factory(
            AppHome(std::path::PathBuf::from("unused")),
            queue,
            factory,
        );
        ((actor, builds, entered, threads), drops, unlocked_drop)
    }

    #[tokio::test]
    async fn evaluated_engine_teardown_holds_the_shared_gpu_queue() {
        for input in ["fail", "block"] {
            let ((actor, _, entered, _), drops, unlocked_drop) = drop_fixture();
            let token = CancellationToken::new();
            let call = tokio::spawn({
                let actor = actor.clone();
                let token = token.clone();
                async move { actor.evaluate_json(config(), request(input), token).await }
            });
            if input == "block" {
                let started = tokio::time::timeout(Duration::from_secs(2), async {
                    while !entered.load(Ordering::SeqCst) {
                        tokio::time::sleep(POLL_INTERVAL).await;
                    }
                })
                .await;
                token.request_cancel("drop probe cancellation");
                started.unwrap();
            }
            let error = tokio::time::timeout(Duration::from_secs(2), call)
                .await
                .unwrap()
                .unwrap()
                .unwrap_err();
            assert_eq!(
                error.kind,
                if input == "block" {
                    ServiceErrorKind::Cancelled
                } else {
                    ServiceErrorKind::BackendUnavailable
                }
            );
            assert_eq!(drops.load(Ordering::SeqCst), 1);
            assert!(
                !unlocked_drop.load(Ordering::SeqCst),
                "numerical teardown released the GPU queue too early"
            );
        }
    }

    #[tokio::test]
    async fn queued_cancellation_preserves_untouched_residency() {
        let ((actor, builds, _, _), drops, unlocked_drop) = drop_fixture();
        actor
            .evaluate_json(config(), request("warm"), CancellationToken::new())
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while actor.0.active.lock().unwrap().is_some() {
                tokio::time::sleep(POLL_INTERVAL).await;
            }
        })
        .await
        .unwrap();
        let queue = actor.0.gpu_queue.clone();
        let (ready_tx, ready_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _held = queue.write().unwrap();
            ready_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        });
        ready_rx.recv().unwrap();
        let token = CancellationToken::new();
        let call = tokio::spawn({
            let actor = actor.clone();
            let token = token.clone();
            async move {
                actor
                    .evaluate_json(config(), request("queued"), token)
                    .await
            }
        });
        let started = tokio::time::timeout(Duration::from_secs(2), async {
            while actor.0.active.lock().unwrap().is_none() {
                tokio::time::sleep(POLL_INTERVAL).await;
            }
        })
        .await;
        token.request_cancel("queued drop probe cancellation");
        let cancelled = tokio::time::timeout(Duration::from_secs(2), call).await;
        // Release the other provider's GPU lease before assertions, including
        // when a regression made this cancelled request wait for that lease.
        release_tx.send(()).unwrap();
        holder.join().unwrap();
        started.unwrap();
        let error = cancelled.unwrap().unwrap().unwrap_err();
        assert_eq!(error.kind, ServiceErrorKind::Cancelled);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert!(!unlocked_drop.load(Ordering::SeqCst));
        let next = actor
            .evaluate_json(config(), request("next"), CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(next.load_ms, 0.0);
        assert_eq!(builds.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn same_config_reuses_one_engine_on_one_numerical_thread() {
        let (actor, builds, _, threads) = fixture();
        let first = actor
            .evaluate_json(config(), request("one"), CancellationToken::new())
            .await
            .unwrap();
        let second = actor
            .evaluate_json(config(), request("two"), CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(first.load_ms, 1.0);
        assert_eq!(second.load_ms, 0.0);
        assert_eq!(builds.load(Ordering::SeqCst), 1);
        {
            let recorded = threads.lock().unwrap();
            assert_eq!(recorded.len(), 3);
            assert!(recorded.iter().all(|thread| *thread == recorded[0]));
            assert_ne!(recorded[0], std::thread::current().id());
        }
        let mut changed = config();
        changed.max_tokens = 512;
        actor
            .evaluate_json(changed, request("three"), CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(builds.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn cancellation_discards_engine_and_next_request_recovers() {
        let (actor, builds, entered, _) = fixture();
        let token = CancellationToken::new();
        let call = tokio::spawn({
            let actor = actor.clone();
            let token = token.clone();
            async move { actor.evaluate_json(config(), request("block"), token).await }
        });
        tokio::time::timeout(Duration::from_secs(2), async {
            while !entered.load(Ordering::SeqCst) {
                tokio::time::sleep(POLL_INTERVAL).await;
            }
        })
        .await
        .unwrap();
        token.request_cancel("fixture cancellation");
        let error = tokio::time::timeout(Duration::from_secs(2), call)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert_eq!(error.kind, ServiceErrorKind::Cancelled);
        let recovered = actor
            .evaluate_json(config(), request("next"), CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(recovered.load_ms, 1.0);
        assert_eq!(builds.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn dropping_caller_cancels_work_and_preserves_later_calls() {
        let (actor, builds, entered, _) = fixture();
        let token = CancellationToken::new();
        let call = tokio::spawn({
            let actor = actor.clone();
            let token = token.clone();
            async move { actor.evaluate_json(config(), request("block"), token).await }
        });
        tokio::time::timeout(Duration::from_secs(2), async {
            while !entered.load(Ordering::SeqCst) {
                tokio::time::sleep(POLL_INTERVAL).await;
            }
        })
        .await
        .unwrap();
        call.abort();
        let _ = call.await;
        assert!(token.is_cancelled());
        tokio::time::timeout(
            Duration::from_secs(2),
            actor.evaluate_json(config(), request("next"), CancellationToken::new()),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(builds.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn queued_cancellation_does_not_wait_for_the_gpu_lock() {
        let (actor, builds, _, _) = fixture();
        let queue = actor.0.gpu_queue.clone();
        let (ready_tx, ready_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _held = queue.write().unwrap();
            ready_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        });
        ready_rx.recv().unwrap();
        let token = CancellationToken::new();
        let call = tokio::spawn({
            let actor = actor.clone();
            let token = token.clone();
            async move {
                actor
                    .evaluate_json(config(), request("queued"), token)
                    .await
            }
        });
        tokio::time::sleep(POLL_INTERVAL * 2).await;
        token.request_cancel("queued fixture cancellation");
        let error = tokio::time::timeout(Duration::from_secs(2), call)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert_eq!(error.kind, ServiceErrorKind::Cancelled);
        assert_eq!(builds.load(Ordering::SeqCst), 0);
        release_tx.send(()).unwrap();
        holder.join().unwrap();
    }

    #[tokio::test]
    async fn malformed_request_does_not_create_an_owner() {
        let (actor, builds, _, _) = fixture();
        let error = actor
            .evaluate_json(config(), "not JSON".into(), CancellationToken::new())
            .await
            .unwrap_err();
        assert_eq!(error.kind, ServiceErrorKind::InvalidRequest);
        assert_eq!(builds.load(Ordering::SeqCst), 0);
        assert!(actor.0.sender.lock().unwrap().is_none());
    }
}
