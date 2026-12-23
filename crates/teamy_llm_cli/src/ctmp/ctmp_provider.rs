use std::future::Future;
use std::future::ready;
use std::sync::Arc;
use std::time::Instant;

use cloud_terrastodon_ctmp::{
    CtmpCallRequest, CtmpControlMessage, CtmpStreamEvent, Manifest, ModelBackendChatFrame,
    ModelBackendChatRequest, ModelBackendInfo, ModelBackendListResponse, ModelBackendMessage,
    ModelBackendRole, ModelBackendUsage,
};
use cloud_terrastodon_ctmp_vox::{CtmpService, Rx, Tx, dispatch};
use eyre::{Result, WrapErr, eyre};
use teamy_cancellation::CancellationToken;
use teamy_llm_core::{GenerateEvent, ModelSelector, ServiceError, ServiceErrorKind};
use teamy_llm_service::TeamyLlmService;
use tokio::sync::mpsc::{self, Receiver, Sender};

use super::cancel_on_drop::CancelOnDrop;
use super::ctmp_chat_outcome::CtmpChatOutcome;
use super::ctmp_chat_translation::{TranslatedChatTurn, parse_assistant_output};
use super::ctmp_tokens_args::CtmpTokensArgs;

const CHAT_EVENT_BRIDGE_CAPACITY: usize = 16;
const PROVIDER_LABEL: &str = "Teamy LLM";

/// Resident CTMP v3 service provider sharing one [`TeamyLlmService`] instance
/// across invocations so loaded model weights and `TokenizerCache` remain warm.
#[derive(Clone)]
pub struct CtmpProvider {
    manifest: Arc<Manifest>,
    description: String,
    service: TeamyLlmService,
}

impl CtmpProvider {
    /// Construct a CTMP provider from its validated manifest and resident service.
    pub fn new(manifest: Arc<Manifest>, service: TeamyLlmService) -> Result<Self> {
        let description = manifest.encode()?;
        Ok(Self {
            manifest,
            description,
            service,
        })
    }
}

impl CtmpService for CtmpProvider {
    fn describe(&self) -> impl Future<Output = String> {
        ready(self.description.clone())
    }

    async fn invoke(
        &self,
        request: CtmpCallRequest,
        events: Tx<CtmpStreamEvent>,
        control: Rx<CtmpControlMessage>,
    ) -> bool {
        let Some(root_mod) = self.manifest.mods.first() else {
            tracing::error!("CTMP provider manifest contains no mod descriptor");
            return false;
        };
        let service = self.service.clone();
        dispatch(
            root_mod,
            request,
            events,
            control,
            move |request, events, controls| invoke_command(service, request, events, controls),
        )
        .await
    }
}

fn spawn_control_watcher(
    mut controls: Receiver<CtmpControlMessage>,
    token: CancellationToken,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        while let Some(control) = controls.recv().await {
            if matches!(control, CtmpControlMessage::Cancel { .. }) {
                token.request_cancel("CTMP operation cancelled by caller");
                return;
            }
        }
        token.request_cancel("CTMP control channel closed");
    })
}

async fn invoke_command(
    service: TeamyLlmService,
    request: CtmpCallRequest,
    events: Sender<CtmpStreamEvent>,
    controls: Receiver<CtmpControlMessage>,
) -> Result<Option<String>> {
    let path: Vec<&str> = request.command_path.iter().map(String::as_str).collect();
    let token = CancellationToken::new();
    let watcher = spawn_control_watcher(controls, token.clone());
    let mut guard = CancelOnDrop::new(token.clone(), watcher);

    let summary = match path.as_slice() {
        ["teamy-llm", "models"] => invoke_models(service, &events, &token).await?,
        ["teamy-llm", "chat"] => invoke_chat(service, &request, &events, &token).await?,
        ["teamy-llm", "tokens"] => invoke_tokens(&service, &request, &events, &token).await?,
        _ => return Err(eyre!("unsupported operation for this CTMP provider")),
    };

    guard.disarm();
    Ok(summary)
}

async fn invoke_models(
    service: TeamyLlmService,
    events: &Sender<CtmpStreamEvent>,
    token: &CancellationToken,
) -> Result<Option<String>> {
    crate::bail_if_cancelled(token)?;
    let models = tokio::task::spawn_blocking(move || service.list_backend_models())
        .await
        .wrap_err("model list worker failed")??;
    crate::bail_if_cancelled(token)?;
    let response = ModelBackendListResponse {
        models: models
            .into_iter()
            .map(|info| ModelBackendInfo {
                id: info.id,
                display_name: Some(info.display_name),
                provider_label: PROVIDER_LABEL.into(),
                context_window_tokens: info.context_window_tokens,
                loaded_context_tokens: info.loaded_context_tokens,
                supports_tools: info.supports_tools,
                supports_thinking: info.supports_thinking,
                supports_vision: info.supports_vision,
                family: Some(info.family),
                parameter_size: Some(info.parameter_size),
            })
            .collect(),
    };
    events
        .send(CtmpStreamEvent::Item(Ok(facet_json::to_string(&response)?)))
        .await
        .map_err(|_| eyre!("CTMP event stream closed while sending model list"))?;
    Ok(None)
}

async fn invoke_tokens(
    service: &TeamyLlmService,
    request: &CtmpCallRequest,
    events: &Sender<CtmpStreamEvent>,
    token: &CancellationToken,
) -> Result<Option<String>> {
    let args: CtmpTokensArgs = facet_json::from_str(&request.arguments_json)?;
    let report = args.execute(service, token).await?;
    events
        .send(CtmpStreamEvent::Item(Ok(facet_json::to_string(&report)?)))
        .await
        .map_err(|_| eyre!("CTMP event stream closed while sending token report"))?;
    Ok(None)
}

async fn invoke_chat(
    service: TeamyLlmService,
    request: &CtmpCallRequest,
    events: &Sender<CtmpStreamEvent>,
    token: &CancellationToken,
) -> Result<Option<String>> {
    crate::bail_if_cancelled(token)?;
    let chat_request: ModelBackendChatRequest = facet_json::from_str(&request.arguments_json)?;
    let model_name = chat_request.model.trim().to_owned();
    let selector = ModelSelector::managed(model_name);
    let supports_tools = if chat_request.tools.is_empty() {
        false
    } else {
        let probe_service = service.clone();
        let probe_selector = selector.clone();
        tokio::task::spawn_blocking(move || probe_service.model_supports_tools(&probe_selector))
            .await
            .wrap_err("model inspection worker failed")??
    };
    let translated = TranslatedChatTurn::from_request(&chat_request, supports_tools)?;
    let tools_offered = translated.tools_offered;
    let generate_request = translated.request;
    let stats_selector = translated.selector;

    stream_chat_generation(events, token, tools_offered, move |job_token, bridge_tx| {
        let started = Instant::now();
        let result = service.generate_with_cancellation(
            generate_request,
            Some(job_token),
            &mut |event| {
                bridge_tx.blocking_send(event).map_err(|_| {
                    ServiceError::new(
                        ServiceErrorKind::Cancelled,
                        "CTMP chat stream closed before generation completed",
                    )
                })
            },
        )?;
        let eval_nanos = u64::try_from(started.elapsed().as_nanos()).ok();
        let prompt_tokens =
            match service.count_tokens(&stats_selector, &result.rendered_prompt, true) {
                Ok(counted) => u64::try_from(counted.token_count).ok(),
                Err(error) => {
                    tracing::warn!(
                        error = %error,
                        "failed to count rendered prompt tokens for CTMP chat usage"
                    );
                    None
                }
            };
        let (model_maximum_context, loaded_context) =
            match service.model_context_snapshot(&stats_selector) {
                Ok(snapshot) => snapshot,
                Err(error) => {
                    tracing::warn!(
                        error = %error,
                        "failed to inspect model context snapshot for CTMP chat usage"
                    );
                    (None, None)
                }
            };
        Ok(CtmpChatOutcome {
            result,
            eval_nanos,
            prompt_tokens,
            model_maximum_context,
            loaded_context,
        })
    })
    .await
}

async fn stream_chat_generation<Generate>(
    events: &Sender<CtmpStreamEvent>,
    token: &CancellationToken,
    tools_offered: bool,
    generate: Generate,
) -> Result<Option<String>>
where
    Generate: FnOnce(
            CancellationToken,
            mpsc::Sender<GenerateEvent>,
        ) -> std::result::Result<CtmpChatOutcome, ServiceError>
        + Send
        + 'static,
{
    let (bridge_tx, mut bridge_rx) = mpsc::channel::<GenerateEvent>(CHAT_EVENT_BRIDGE_CAPACITY);
    let job_token = token.clone();
    let dispatch_subscriber = tracing::dispatcher::get_default(Clone::clone);
    let span = tracing::Span::current();

    let job = tokio::task::spawn_blocking(move || {
        tracing::dispatcher::with_default(&dispatch_subscriber, || {
            span.in_scope(|| generate(job_token, bridge_tx))
        })
    });

    let mut delivery_error: Option<eyre::Report> = None;
    loop {
        tokio::select! {
            biased;
            () = token.cancelled() => {
                bridge_rx.close();
                break;
            }
            maybe_event = bridge_rx.recv() => {
                let Some(event) = maybe_event else {
                    break;
                };
                if let GenerateEvent::Token { text, .. } = event
                    && !text.is_empty()
                {
                    let delta = ModelBackendChatFrame::Delta {
                        content: text,
                        thinking: None,
                    };
                    if events
                        .send(CtmpStreamEvent::Item(Ok(facet_json::to_string(&delta)?)))
                        .await
                        .is_err()
                    {
                        token.request_cancel("CTMP event receiver closed during chat streaming");
                        bridge_rx.close();
                        delivery_error = Some(eyre!("CTMP event stream closed during chat streaming"));
                        break;
                    }
                }
            }
        }
    }

    // Native CUDA kernels are cooperative rather than preemptible: await the
    // blocking task cleanly before completing or acknowledging cancellation.
    let outcome = job.await.wrap_err("CTMP chat generation worker failed")?;

    if let Some(error) = delivery_error {
        return Err(error);
    }
    if token.is_cancelled() {
        return Ok(None);
    }

    let outcome = outcome?;
    let generated_tokens = u64::try_from(outcome.result.generated_token_ids.len()).ok();
    let (content, thinking, tool_calls) =
        parse_assistant_output(&outcome.result.generated_text, tools_offered);
    let done_reason = if tool_calls.is_empty() {
        Some("stop".into())
    } else {
        Some("tool_calls".into())
    };
    let done = ModelBackendChatFrame::Done {
        message: Box::new(ModelBackendMessage {
            role: ModelBackendRole::Assistant,
            content,
            thinking,
            tool_calls,
            tool_call_id: None,
            tool_name: None,
            images_base64: Vec::new(),
        }),
        done_reason,
        usage: Some(ModelBackendUsage {
            prompt_tokens: outcome.prompt_tokens,
            generated_tokens,
            eval_nanos: outcome.eval_nanos,
            model_maximum_context: outcome.model_maximum_context,
            loaded_context: outcome.loaded_context,
        }),
    };
    events
        .send(CtmpStreamEvent::Item(Ok(facet_json::to_string(&done)?)))
        .await
        .map_err(|_| eyre!("CTMP event stream closed before final Done frame"))?;
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;
    use teamy_llm_core::GenerateResult;

    #[tokio::test]
    async fn chat_stream_emits_live_deltas_tool_calls_and_usage_measurements() -> Result<()> {
        let (tx, mut rx) = mpsc::channel(16);
        let token = CancellationToken::new();

        let produce = async move {
            let res = stream_chat_generation(&tx, &token, true, |_, bridge| {
                let chunks = [
                    "Inspecting ",
                    "<tool_call>\n{\"name\":\"cloud_terrastodon_shell\",\"arguments\":{\"command\":\"help\"}}\n</tool_call>",
                ];
                for (index, chunk) in chunks.iter().enumerate() {
                    bridge
                        .blocking_send(GenerateEvent::Token {
                            token_id: index + 1,
                            text: (*chunk).to_owned(),
                        })
                        .map_err(|_| ServiceError::new(ServiceErrorKind::Cancelled, "closed"))?;
                }
                Ok(CtmpChatOutcome {
                    result: GenerateResult {
                        rendered_prompt: "prompt".into(),
                        generated_token_ids: vec![1, 2],
                        generated_text: chunks.concat(),
                    },
                    eval_nanos: Some(125_000_000),
                    prompt_tokens: Some(42),
                    model_maximum_context: Some(262_144),
                    loaded_context: Some(16_384),
                })
            })
            .await;
            drop(tx);
            res
        };
        let collect = async {
            let mut frames = Vec::new();
            while let Some(event) = rx.recv().await {
                if let CtmpStreamEvent::Item(Ok(json)) = event {
                    frames.push(facet_json::from_str::<ModelBackendChatFrame>(&json)?);
                }
            }
            Ok::<_, eyre::Report>(frames)
        };

        let (summary, frames) = tokio::join!(produce, collect);
        assert!(summary?.is_none());
        let frames = frames?;
        assert_eq!(frames.len(), 3);
        assert!(matches!(
            &frames[0],
            ModelBackendChatFrame::Delta { content, thinking: None } if content == "Inspecting "
        ));
        let ModelBackendChatFrame::Done {
            message,
            done_reason,
            usage,
        } = &frames[2]
        else {
            panic!("expected final Done frame");
        };
        assert_eq!(message.role, ModelBackendRole::Assistant);
        assert_eq!(message.content, "Inspecting");
        assert_eq!(message.tool_calls.len(), 1);
        assert_eq!(message.tool_calls[0].name, "cloud_terrastodon_shell");
        assert_eq!(done_reason.as_deref(), Some("tool_calls"));
        let usage = usage.as_ref().expect("usage");
        assert_eq!(usage.prompt_tokens, Some(42));
        assert_eq!(usage.generated_tokens, Some(2));
        assert_eq!(usage.eval_nanos, Some(125_000_000));
        assert_eq!(usage.model_maximum_context, Some(262_144));
        assert_eq!(usage.loaded_context, Some(16_384));
        Ok(())
    }

    #[tokio::test]
    async fn chat_stream_honors_control_cancel_and_waits_for_blocking_job() -> Result<()> {
        let (event_tx, mut event_rx) = mpsc::channel(4);
        let (control_tx, control_rx) = mpsc::channel(4);
        let token = CancellationToken::new();
        let watcher = spawn_control_watcher(control_rx, token.clone());
        let mut guard = CancelOnDrop::new(token.clone(), watcher);
        let worker_finished = Arc::new(AtomicBool::new(false));
        let worker_flag = Arc::clone(&worker_finished);

        let stream = stream_chat_generation(&event_tx, &token, false, move |job_token, bridge| {
            let _ = bridge.blocking_send(GenerateEvent::Token {
                token_id: 1,
                text: "hello".into(),
            });
            while !job_token.is_cancelled() {
                std::thread::sleep(Duration::from_millis(5));
            }
            worker_flag.store(true, Ordering::Release);
            Err(ServiceError::new(
                ServiceErrorKind::Cancelled,
                "cancelled cooperatively",
            ))
        });

        let cancel_driver = async {
            let first = event_rx.recv().await.expect("first delta");
            assert!(matches!(first, CtmpStreamEvent::Item(Ok(_))));
            control_tx
                .send(CtmpControlMessage::Cancel {
                    reason: Some("stop".into()),
                })
                .await
                .expect("send cancel");
        };

        let (summary, ()) = tokio::join!(stream, cancel_driver);
        guard.disarm();
        assert!(summary?.is_none());
        assert!(token.is_cancelled());
        assert!(worker_finished.load(Ordering::Acquire));
        Ok(())
    }
}
