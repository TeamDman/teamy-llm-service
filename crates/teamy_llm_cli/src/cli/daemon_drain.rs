//! Require a daemon reply and diagnostic EOF, in either arrival order.
//! Terminal grace starts after the first terminal signal, not during inference.
use std::future::Future;
use std::time::Duration;

use eyre::{Result, WrapErr, bail};
use teamy_cancellation::CancellationToken;

#[derive(Clone, Copy)]
struct Timing {
    terminal_drain: Duration,
    cancellation_send: Duration,
}

pub(crate) async fn drain_reply_and_logs<T, F, L, C>(
    reply: F,
    logs: L,
    cancel: C,
    token: &CancellationToken,
) -> Result<T>
where
    F: Future<Output = Result<T>>,
    L: Future<Output = Result<()>>,
    C: Future<Output = Result<()>>,
{
    drain_with_timing(
        reply,
        logs,
        cancel,
        token,
        Timing {
            terminal_drain: Duration::from_secs(5),
            cancellation_send: Duration::from_secs(2),
        },
    )
    .await
}

async fn drain_with_timing<T, F, L, C>(
    reply: F,
    logs: L,
    cancel: C,
    token: &CancellationToken,
    timing: Timing,
) -> Result<T>
where
    F: Future<Output = Result<T>>,
    L: Future<Output = Result<()>>,
    C: Future<Output = Result<()>>,
{
    tokio::pin!(reply, logs, cancel);
    let mut reply_result = None;
    let mut logs_result = None;
    let mut cancel_requested = false;
    let mut cancel_completed = false;
    let mut deadline = None;
    let mut cancel_deadline = None;
    loop {
        if reply_result.is_some() && logs_result.is_some() {
            crate::bail_if_cancelled(token)?;
            // Preserve a numerical/RPC failure if both channels report errors.
            let value = reply_result.take().expect("terminal reply")?;
            logs_result.take().expect("terminal diagnostics")?;
            return Ok(value);
        }
        let placeholder = tokio::time::Instant::now() + Duration::from_secs(24 * 60 * 60);
        let terminal_until = deadline.unwrap_or(placeholder);
        let cancellation_until = cancel_deadline.unwrap_or(placeholder);
        tokio::select! {
            result = &mut reply, if reply_result.is_none() => {
                reply_result = Some(result);
                deadline.get_or_insert_with(|| tokio::time::Instant::now() + timing.terminal_drain);
            }
            result = &mut logs, if logs_result.is_none() => {
                logs_result = Some(result);
                deadline.get_or_insert_with(|| tokio::time::Instant::now() + timing.terminal_drain);
            }
            _ = super::prompt::streaming::wait_cancelled(token), if !cancel_requested => {
                cancel_requested = true;
                let now = tokio::time::Instant::now();
                deadline.get_or_insert(now + timing.terminal_drain);
                cancel_deadline = Some(now + timing.cancellation_send);
            }
            result = &mut cancel, if cancel_requested && !cancel_completed => {
                result.wrap_err("cannot request daemon cancellation")?;
                cancel_completed = true;
                cancel_deadline = None;
            }
            _ = tokio::time::sleep_until(cancellation_until), if cancel_deadline.is_some() => {
                crate::bail_if_cancelled(token).wrap_err("daemon cancellation channel timed out")?;
                bail!("daemon cancellation channel timed out");
            }
            _ = tokio::time::sleep_until(terminal_until), if deadline.is_some() => {
                crate::bail_if_cancelled(token)?;
                if let Some(Err(error)) = reply_result {
                    return Err(error.wrap_err("daemon diagnostics did not close after the failed RPC"));
                }
                if let Some(Err(error)) = logs_result {
                    return Err(error.wrap_err("daemon reply did not arrive after diagnostic failure"));
                }
                bail!("daemon did not deliver both its terminal reply and diagnostic closure");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    fn timing() -> Timing {
        Timing {
            terminal_drain: Duration::from_millis(60),
            cancellation_send: Duration::from_millis(30),
        }
    }

    #[tokio::test]
    async fn early_reply_waits_for_all_late_diagnostics() {
        let count = Arc::new(AtomicUsize::new(0));
        let observed = count.clone();
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let producer = tokio::spawn(async move {
            for number in 0..40 {
                tx.send(number).await.unwrap();
            }
        });
        let result = drain_with_timing(
            async { Ok(42) },
            async move {
                while rx.recv().await.is_some() {
                    observed.fetch_add(1, Ordering::SeqCst);
                }
                Ok(())
            },
            std::future::pending(),
            &CancellationToken::new(),
            Timing {
                terminal_drain: Duration::from_secs(2),
                ..timing()
            },
        )
        .await
        .unwrap();
        producer.await.unwrap();
        assert_eq!(result, 42);
        assert_eq!(count.load(Ordering::SeqCst), 40);
    }

    #[tokio::test]
    async fn diagnostic_eof_first_still_waits_for_the_reply() {
        let result = drain_with_timing(
            async {
                tokio::task::yield_now().await;
                tokio::time::sleep(Duration::from_millis(5)).await;
                Ok(7)
            },
            async { Ok(()) },
            std::future::pending(),
            &CancellationToken::new(),
            timing(),
        )
        .await
        .unwrap();
        assert_eq!(result, 7);
    }

    #[tokio::test]
    async fn missing_reply_or_log_closure_has_a_bounded_terminal_grace() {
        let token = CancellationToken::new();
        let no_reply = tokio::time::timeout(
            Duration::from_secs(2),
            drain_with_timing::<usize, _, _, _>(
                std::future::pending(),
                async { Ok(()) },
                std::future::pending(),
                &token,
                timing(),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(no_reply.to_string().contains("terminal reply"));
        let no_logs = tokio::time::timeout(
            Duration::from_secs(2),
            drain_with_timing(
                async { Ok(1) },
                std::future::pending(),
                std::future::pending(),
                &token,
                timing(),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(no_logs.to_string().contains("diagnostic closure"));
    }

    #[tokio::test]
    async fn cancellation_keeps_polling_reply_so_the_control_channel_can_bind() {
        let token = CancellationToken::new();
        token.request_cancel("fixture cancelled");
        let (bound_tx, bound_rx) = tokio::sync::oneshot::channel();
        let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel();
        let error = drain_with_timing(
            async {
                bound_tx.send(()).unwrap();
                cancel_rx.await.unwrap();
                Ok(1)
            },
            async { Ok(()) },
            async {
                bound_rx.await.unwrap();
                cancel_tx.send(()).unwrap();
                Ok(())
            },
            &token,
            Timing {
                terminal_drain: Duration::from_secs(2),
                cancellation_send: Duration::from_secs(1),
            },
        )
        .await
        .unwrap_err();
        assert!(error.to_string().to_lowercase().contains("cancel"));
    }

    #[tokio::test]
    async fn a_blocked_cancellation_channel_is_bounded() {
        let token = CancellationToken::new();
        token.request_cancel("fixture cancelled");
        let error = tokio::time::timeout(
            Duration::from_secs(2),
            drain_with_timing::<usize, _, _, _>(
                std::future::pending(),
                std::future::pending(),
                std::future::pending(),
                &token,
                timing(),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(format!("{error:#}").contains("cancellation channel timed out"));
    }

    #[tokio::test]
    async fn a_successful_reply_does_not_mask_cancellation() {
        let token = CancellationToken::new();
        token.request_cancel("fixture cancelled");
        let result = drain_with_timing(
            async { Ok(1) },
            async { Ok(()) },
            async { Ok(()) },
            &token,
            timing(),
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn primary_rpc_error_survives_a_simultaneous_diagnostic_error() {
        let error = drain_with_timing::<usize, _, _, _>(
            async { Err(eyre::eyre!("numerical failure")) },
            async { Err(eyre::eyre!("log failure")) },
            std::future::pending(),
            &CancellationToken::new(),
            timing(),
        )
        .await
        .unwrap_err();
        assert_eq!(error.to_string(), "numerical failure");
    }
}
