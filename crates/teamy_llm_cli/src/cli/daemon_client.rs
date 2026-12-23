//! Common explicit daemon clients; connection errors never fall back locally.
use eyre::{Result, WrapErr};
use std::time::Duration;
use teamy_cancellation::CancellationToken;
use teamy_llm_core::{
    GenerateEvent, GenerateRequest, GenerateResult, RemoteLogEvent, ServiceError,
};
use teamy_llm_service::{
    ModelDefaultInfo,
    decision::{DecideOutput, DecisionConfig},
    vox_api::TeamyLlmClient,
};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

pub(crate) async fn receive_logs(
    mut logs: vox::Rx<RemoteLogEvent>,
    on_log: &mut impl FnMut(&RemoteLogEvent) -> Result<()>,
) -> Result<()> {
    while let Some(event) = logs
        .recv()
        .await
        .wrap_err("daemon diagnostic stream failed")?
    {
        let mut owned = None;
        drop(event.map(|event| owned = Some(event)));
        let event = owned.expect("owned wire projection");
        event
            .validate()
            .map_err(|message| eyre::eyre!("{message}"))?;
        on_log(&event)?;
    }
    Ok(())
}

pub(crate) async fn generate_remote(
    address: &str,
    request: GenerateRequest,
    cancellation: CancellationToken,
    observe: &mut impl FnMut(GenerateEvent) -> Result<(), ServiceError>,
    on_log: &mut impl FnMut(&RemoteLogEvent) -> Result<()>,
) -> Result<GenerateResult> {
    crate::cli::prompt::streaming::generate_resident(
        address,
        request,
        &cancellation,
        &mut |event| observe(event).map_err(Into::into),
        on_log,
    )
    .await
}

pub(crate) async fn default_model_remote(
    address: &str,
    cancellation: CancellationToken,
) -> Result<ModelDefaultInfo> {
    crate::cli::serve::validate_local_address(address)?;
    crate::bail_if_cancelled(&cancellation)?;
    let connection = tokio::select! {
        result = vox::connect(address).channel_capacity(16).connect_timeout(CONNECT_TIMEOUT) => result.wrap_err("cannot connect to daemon; no local fallback was attempted")?,
        _ = crate::cli::prompt::streaming::wait_cancelled(&cancellation) => { crate::bail_if_cancelled(&cancellation)?; unreachable!("cancelled") }
    };
    let result = async {
        let client: TeamyLlmClient = tokio::time::timeout(CONNECT_TIMEOUT, connection.open_lane()).await.wrap_err("daemon lane negotiation timed out")??;
        tokio::select! {
            result = tokio::time::timeout(CONNECT_TIMEOUT, client.default_model()) => result.wrap_err("daemon default selection timed out")?.map_err(|error| eyre::eyre!("daemon default selection failed: {error}")),
            _ = crate::cli::prompt::streaming::wait_cancelled(&cancellation) => { crate::bail_if_cancelled(&cancellation)?; unreachable!("cancelled") }
        }
    }.await;
    let shutdown = connection.shutdown();
    if result.is_ok() {
        shutdown.wrap_err("cannot close daemon connection")?;
    }
    result
}

pub(crate) async fn decide_remote(
    address: &str,
    config: DecisionConfig,
    request_json: String,
    cancellation: CancellationToken,
    on_log: &mut impl FnMut(&RemoteLogEvent) -> Result<()>,
) -> Result<DecideOutput> {
    crate::cli::serve::validate_local_address(address)?;
    config.validate()?;
    crate::bail_if_cancelled(&cancellation)?;
    let connection = tokio::select! {
        result = vox::connect(address).channel_capacity(16).connect_timeout(CONNECT_TIMEOUT) => result.wrap_err("cannot connect to daemon; no local fallback was attempted")?,
        _ = crate::cli::prompt::streaming::wait_cancelled(&cancellation) => { crate::bail_if_cancelled(&cancellation)?; unreachable!("cancelled") }
    };
    let result = async {
        let client: TeamyLlmClient = tokio::time::timeout(CONNECT_TIMEOUT, connection.open_lane())
            .await
            .wrap_err("daemon lane negotiation timed out")??;
        let (logs_tx, logs_rx) = vox::channel::<RemoteLogEvent>();
        let (cancel_tx, cancel_rx) = vox::channel::<()>();
        let reply = async {
            client
                .decide(
                    teamy_llm_service::vox_api::DecideDaemonRequest {
                        config,
                        request_json,
                        log_filter: crate::logging::effective_filter(),
                    },
                    cancel_rx,
                    logs_tx,
                )
                .await
                .map_err(|error| eyre::eyre!("daemon decision failed: {error}"))
        };
        let cancel = async {
            cancel_tx
                .send(())
                .await
                .wrap_err("cannot request daemon decision cancellation")
        };
        crate::cli::daemon_drain::drain_reply_and_logs(
            reply,
            receive_logs(logs_rx, on_log),
            cancel,
            &cancellation,
        )
        .await
    }
    .await;
    let shutdown = connection.shutdown();
    if result.is_ok() {
        shutdown.wrap_err("cannot close daemon connection")?;
    }
    result
}
