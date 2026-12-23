//! Integration tests for `teamy-llm` CTMP v3 export (`--ctmp-export`) and
//! resident Vox stdio provider (`--ctmp-serve`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use cloud_terrastodon_ctmp::{
    CtmpCallRequest, CtmpControlMessage, CtmpStreamEvent, MODEL_BACKEND_LIST_TYPE_ID, Manifest,
    ModDescriptor, ModelBackendChatRequest, ModelBackendListResponse, Output, PROTOCOL,
    validate_ctmp_payload,
};
use cloud_terrastodon_ctmp_vox::{
    CtmpClient, CtmpServiceDispatcher, StreamLink, acceptor_on, channel, initiator_on,
    memory_link_pair,
};
use cloud_terrastodon_registry::Effect;
use eyre::{Result, eyre};
use teamy_llm_burn_qwen35::model::{
    HF_CONFIG_FILE_NAME, KNOWN_LLM_MODELS, MODEL_FILE_NAME, TOKENIZER_CONFIG_FILE_NAME,
    TOKENIZER_FILE_NAME, add_registered_model_dir, managed_model_dir, write_model_metadata,
};
use teamy_llm_burn_qwen35::paths::{AppHome, CacheHome};
use teamy_llm_cli::cli::tokens::TokenCountReport;
use teamy_llm_cli::ctmp::{CtmpProvider, manifest};
use teamy_llm_service::TeamyLlmService;
use tokio::process::Command as TokioCommand;

const MAX_RECEIVE_FRAME_BYTES: u32 = 9 * 1024 * 1024;

const SYNTHETIC_BPE_TOKENIZER_JSON: &str = r#"{
    "version": "1.0",
    "truncation": null,
    "padding": null,
    "added_tokens": [
        {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
    ],
    "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
    "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
    "post_processor": {
        "type": "TemplateProcessing",
        "single": [
            {"SpecialToken": {"id": "<bos>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}}
        ],
        "pair": [
            {"SpecialToken": {"id": "<bos>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}},
            {"Sequence": {"id": "B", "type_id": 1}}
        ],
        "special_tokens": {
            "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]}
        }
    },
    "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
    "model": {
        "type": "BPE",
        "dropout": null,
        "unk_token": "<unk>",
        "continuing_subword_prefix": null,
        "end_of_word_suffix": null,
        "fuse_unk": false,
        "byte_fallback": false,
        "ignore_merges": false,
        "vocab": {
            "<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3,
            "▁": 4, "a": 5, "b": 6, "ab": 7, "▁ab": 8, "ba": 9, "▁ba": 10
        },
        "merges": [["a", "b"], ["▁", "ab"], ["b", "a"], ["▁", "ba"]]
    }
}"#;

fn write_synthetic_managed_model(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let app = AppHome(root.join("app"));
    let cache = CacheHome(root.join("cache"));
    let known = &KNOWN_LLM_MODELS[0];
    let model_dir = managed_model_dir(&cache, known.name);
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join(MODEL_FILE_NAME), b"synthetic-weights").unwrap();
    fs::write(
        model_dir.join(TOKENIZER_FILE_NAME),
        SYNTHETIC_BPE_TOKENIZER_JSON,
    )
    .unwrap();
    fs::write(model_dir.join(TOKENIZER_CONFIG_FILE_NAME), b"{}").unwrap();
    fs::write(
        model_dir.join(HF_CONFIG_FILE_NAME),
        r#"{"text_config":{"max_position_embeddings":262144}}"#,
    )
    .unwrap();
    write_model_metadata(&model_dir, known, false).unwrap();
    add_registered_model_dir(&app, &model_dir).unwrap();
    (app.0, cache.0, model_dir)
}

async fn invoke_collect(
    client: &CtmpClient,
    descriptor: &ModDescriptor,
    request: CtmpCallRequest,
) -> Result<(Vec<String>, CtmpStreamEvent)> {
    request.validate(descriptor)?;
    let (events, mut rx) = channel::<CtmpStreamEvent>();
    let (_control_tx, control_rx) = channel::<CtmpControlMessage>();
    let (ok, collected) = tokio::join!(client.invoke(request, events, control_rx), async {
        let mut items = Vec::new();
        while let Some(frame) = rx
            .recv()
            .await
            .map_err(|error| eyre!("Vox receive error: {error:?}"))?
        {
            let mut event = None;
            frame.map(|value| event = Some(value));
            let event = event.ok_or_else(|| eyre!("empty CTMP stream frame"))?;
            match event {
                CtmpStreamEvent::Item(Ok(json)) => items.push(json),
                CtmpStreamEvent::Item(Err(item_err)) => {
                    return Err(eyre!("CTMP item error: {}", item_err.message));
                }
                terminal @ (CtmpStreamEvent::Completed { .. }
                | CtmpStreamEvent::Cancelled { .. }
                | CtmpStreamEvent::Failed(_)) => return Ok((items, terminal)),
                CtmpStreamEvent::StateUpdate { .. }
                | CtmpStreamEvent::Diagnostic(_)
                | CtmpStreamEvent::Progress { .. } => {}
            }
        }
        Err(eyre!("CTMP stream closed without a terminal event"))
    });
    let acknowledged = ok.map_err(|error| eyre!("Vox invoke error: {error:?}"))?;
    assert!(acknowledged, "CTMP invoke did not acknowledge delivery");
    collected
}

#[test]
fn ctmp_export_decodes_validates_and_exposes_model_backend_routes() -> Result<()> {
    let output = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
        .arg("--ctmp-export")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()?;
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let decoded = Manifest::decode(&output.stdout)?;
    decoded.validate()?;
    assert_eq!(decoded.protocol, PROTOCOL);
    assert_eq!(decoded.mods.len(), 1);

    let descriptor = &decoded.mods[0];
    assert_eq!(descriptor.id, "teamy-llm");
    let root = &descriptor.commands[0];
    assert_eq!(root.name, "teamy-llm");
    assert_eq!(root.aliases, ["llm"]);

    let routes = descriptor
        .model_backend_routes()
        .expect("descriptor should advertise CTMP model backend routes");
    assert_eq!(routes.list_command_path, ["teamy-llm", "models"]);
    assert_eq!(routes.chat_command_path, ["teamy-llm", "chat"]);

    let tokens = root.child("tokens").expect("tokens command should exist");
    let tokens_contract = tokens.contract.as_ref().expect("tokens contract");
    assert_eq!(tokens_contract.effects, [Effect::Read]);
    assert!(matches!(tokens_contract.output, Output::Value(_)));

    Ok(())
}

#[tokio::test]
async fn ctmp_serve_over_stdio_handles_describe_models_tokens_and_chat_errors() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let (home, cache, model_dir) = write_synthetic_managed_model(temp.path());

    let standalone_dir = temp.path().join("standalone-bpe");
    fs::create_dir_all(&standalone_dir)?;
    fs::write(
        standalone_dir.join(TOKENIZER_FILE_NAME),
        SYNTHETIC_BPE_TOKENIZER_JSON,
    )?;
    let sample_file = temp.path().join("sample.txt");
    let sample_text = "ab ba\ncafé\n";
    fs::write(&sample_file, sample_text)?;

    let expected_export = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
        .arg("--ctmp-export")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()?;
    assert!(expected_export.status.success());
    let expected_export_text = String::from_utf8(expected_export.stdout)?;

    let mut child = TokioCommand::new(env!("CARGO_BIN_EXE_teamy-llm"))
        .arg("--ctmp-serve")
        .env("TEAMY_LLM_SERVICE_HOME_DIR", &home)
        .env("TEAMY_LLM_SERVICE_CACHE_DIR", &cache)
        .env_remove("RUST_LOG")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;

    let child_stdout = child.stdout.take().expect("piped child stdout");
    let child_stdin = child.stdin.take().expect("piped child stdin");
    let link =
        StreamLink::new(child_stdout, child_stdin).max_receive_frame_bytes(MAX_RECEIVE_FRAME_BYTES);

    tokio::time::timeout(Duration::from_secs(15), async {
        let client = initiator_on(link)
            .establish::<CtmpClient>()
            .await
            .map_err(|error| eyre!("Vox stdio handshake failed: {error:?}"))?;

        let described_text = client
            .describe()
            .await
            .map_err(|error| eyre!("CTMP describe failed: {error:?}"))?;
        assert_eq!(described_text, expected_export_text);

        let described_manifest = Manifest::decode(described_text.as_bytes())?;
        let descriptor = &described_manifest.mods[0];
        let routes = descriptor
            .model_backend_routes()
            .expect("model backend routes");

        // 1. List prepared models over real stdio Vox RPC.
        let (items, terminal) = invoke_collect(
            &client,
            descriptor,
            CtmpCallRequest {
                command_path: routes.list_command_path.clone(),
                arguments_json: "{}".into(),
                pipeline_input_json: None,
                streaming: false,
            },
        )
        .await?;
        assert!(matches!(terminal, CtmpStreamEvent::Completed { .. }));
        assert_eq!(items.len(), 1);
        validate_ctmp_payload(descriptor, MODEL_BACKEND_LIST_TYPE_ID, &items[0])?;
        let list: ModelBackendListResponse = facet_json::from_str(&items[0])?;
        assert_eq!(list.models.len(), 1);
        let info = &list.models[0];
        assert_eq!(info.id, KNOWN_LLM_MODELS[0].name);
        assert_eq!(
            info.display_name.as_deref(),
            Some(KNOWN_LLM_MODELS[0].display_name)
        );
        assert_eq!(info.provider_label, "Teamy LLM");
        assert_eq!(info.context_window_tokens, Some(262_144));
        assert_eq!(info.loaded_context_tokens, None);
        assert!(info.supports_tools);
        assert!(info.supports_thinking);
        assert!(!info.supports_vision);
        assert_eq!(info.family.as_deref(), Some(KNOWN_LLM_MODELS[0].family));
        assert_eq!(
            info.parameter_size.as_deref(),
            Some(KNOWN_LLM_MODELS[0].parameter_count)
        );

        // 2. Count tokens using the resident TokenizerCache (with and without special tokens).
        let tokens_output_type = match descriptor.commands[0]
            .child("tokens")
            .and_then(|cmd| cmd.contract.as_ref())
            .map(|contract| &contract.output)
        {
            Some(Output::Value(id)) => id.clone(),
            other => panic!("expected Output::Value for tokens, got {other:?}"),
        };

        let (items, terminal) = invoke_collect(
            &client,
            descriptor,
            CtmpCallRequest {
                command_path: vec!["teamy-llm".into(), "tokens".into()],
                arguments_json: r#"{"text":["ab","ba"]}"#.into(),
                pipeline_input_json: None,
                streaming: false,
            },
        )
        .await?;
        assert!(matches!(terminal, CtmpStreamEvent::Completed { .. }));
        assert_eq!(items.len(), 1);
        validate_ctmp_payload(descriptor, &tokens_output_type, &items[0])?;
        let with_special: TokenCountReport = facet_json::from_str(&items[0])?;
        assert_eq!(with_special.version, 1);
        assert_eq!(with_special.model_id, KNOWN_LLM_MODELS[0].name);
        assert_eq!(
            PathBuf::from(&with_special.tokenizer_path),
            model_dir.join(TOKENIZER_FILE_NAME)
        );
        assert!(with_special.add_special_tokens);
        assert_eq!(with_special.token_count, 3);
        assert_eq!(with_special.char_count, 5);
        assert_eq!(with_special.byte_count, 5);
        assert_eq!(with_special.line_count, 1);

        let (items, terminal) = invoke_collect(
            &client,
            descriptor,
            CtmpCallRequest {
                command_path: vec!["teamy-llm".into(), "tokens".into()],
                arguments_json: r#"{"no_special_tokens":true,"text":["ab","ba"]}"#.into(),
                pipeline_input_json: None,
                streaming: false,
            },
        )
        .await?;
        assert!(matches!(terminal, CtmpStreamEvent::Completed { .. }));
        assert_eq!(items.len(), 1);
        let without_special: TokenCountReport = facet_json::from_str(&items[0])?;
        assert!(!without_special.add_special_tokens);
        assert_eq!(without_special.token_count, 2);

        // 3. Count tokens from a UTF-8 file against a standalone tokenizer-only model_dir.
        let file_args = facet_json::to_string(&teamy_llm_cli::ctmp::CtmpTokensArgs {
            model: None,
            model_dir: Some(standalone_dir.clone()),
            file: Some(sample_file.clone()),
            no_special_tokens: false,
            text: Vec::new(),
        })?;
        let (items, terminal) = invoke_collect(
            &client,
            descriptor,
            CtmpCallRequest {
                command_path: vec!["teamy-llm".into(), "tokens".into()],
                arguments_json: file_args,
                pipeline_input_json: None,
                streaming: false,
            },
        )
        .await?;
        assert!(matches!(terminal, CtmpStreamEvent::Completed { .. }));
        assert_eq!(items.len(), 1);
        let file_report: TokenCountReport = facet_json::from_str(&items[0])?;
        assert_eq!(file_report.model_id, "standalone-bpe");
        assert_eq!(file_report.char_count, sample_text.chars().count());
        assert_eq!(file_report.byte_count, sample_text.len());
        assert_eq!(file_report.line_count, 2);

        // 4. Invalid chat request fails cleanly without killing the resident daemon.
        let invalid_chat = facet_json::to_string(&ModelBackendChatRequest {
            model: "nonexistent-model".into(),
            messages: Vec::new(),
            tools: Vec::new(),
            context_tokens: None,
        })?;
        let (items, terminal) = invoke_collect(
            &client,
            descriptor,
            CtmpCallRequest {
                command_path: routes.chat_command_path.clone(),
                arguments_json: invalid_chat,
                pipeline_input_json: None,
                streaming: true,
            },
        )
        .await?;
        assert!(items.is_empty());
        assert!(matches!(terminal, CtmpStreamEvent::Failed(_)));

        // Confirm the resident server remains healthy after a failed call.
        let (items, terminal) = invoke_collect(
            &client,
            descriptor,
            CtmpCallRequest {
                command_path: routes.list_command_path,
                arguments_json: "{}".into(),
                pipeline_input_json: None,
                streaming: false,
            },
        )
        .await?;
        assert!(matches!(terminal, CtmpStreamEvent::Completed { .. }));
        assert_eq!(items.len(), 1);

        if let Some(connection) = &client.connection {
            let _ = connection.shutdown();
        }
        drop(client);
        Ok::<(), eyre::Report>(())
    })
    .await??;

    let status = tokio::time::timeout(Duration::from_secs(5), child.wait()).await??;
    assert!(status.success(), "ctmp-serve exited with {status}");
    Ok(())
}

#[tokio::test]
async fn ctmp_provider_memory_link_serves_empty_home_and_rejects_stdin_tokens() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let service = TeamyLlmService::new(
        AppHome(temp.path().join("empty-app")),
        CacheHome(temp.path().join("empty-cache")),
    );
    let standalone_dir = temp.path().join("tok");
    fs::create_dir_all(&standalone_dir)?;
    fs::write(
        standalone_dir.join(TOKENIZER_FILE_NAME),
        SYNTHETIC_BPE_TOKENIZER_JSON,
    )?;

    let exported = Arc::new(manifest()?);
    let provider = CtmpProvider::new(Arc::clone(&exported), service)?;
    let (client_link, server_link) = memory_link_pair(32);

    let server = tokio::spawn(async move {
        let connection = acceptor_on(server_link)
            .on_lane(CtmpServiceDispatcher::new(provider))
            .establish_connection()
            .await
            .expect("memory link accept");
        connection.closed().await;
    });

    tokio::time::timeout(Duration::from_secs(10), async {
        let client = initiator_on(client_link)
            .establish::<CtmpClient>()
            .await
            .map_err(|error| eyre!("memory link establish failed: {error:?}"))?;

        let described = client
            .describe()
            .await
            .map_err(|error| eyre!("describe failed: {error:?}"))?;
        let decoded = Manifest::decode(described.as_bytes())?;
        let descriptor = &decoded.mods[0];

        let (items, terminal) = invoke_collect(
            &client,
            descriptor,
            CtmpCallRequest {
                command_path: vec!["teamy-llm".into(), "models".into()],
                arguments_json: "{}".into(),
                pipeline_input_json: None,
                streaming: false,
            },
        )
        .await?;
        assert!(matches!(terminal, CtmpStreamEvent::Completed { .. }));
        let list: ModelBackendListResponse = facet_json::from_str(&items[0])?;
        assert!(list.models.is_empty());

        // Stdin '-' must be rejected cleanly over CTMP instead of touching the Vox stream.
        let (items, terminal) = invoke_collect(
            &client,
            descriptor,
            CtmpCallRequest {
                command_path: vec!["teamy-llm".into(), "tokens".into()],
                arguments_json: r#"{"text":["-"]}"#.into(),
                pipeline_input_json: None,
                streaming: false,
            },
        )
        .await?;
        assert!(items.is_empty());
        assert!(matches!(
            terminal,
            CtmpStreamEvent::Failed(message) if message.contains("stdin")
        ));

        // Explicit standalone tokenizer directory works even with an empty AppHome/CacheHome.
        let args = facet_json::to_string(&teamy_llm_cli::ctmp::CtmpTokensArgs {
            model: None,
            model_dir: Some(standalone_dir),
            file: None,
            no_special_tokens: true,
            text: vec!["ab".into(), "ba".into()],
        })?;
        let (items, terminal) = invoke_collect(
            &client,
            descriptor,
            CtmpCallRequest {
                command_path: vec!["teamy-llm".into(), "tokens".into()],
                arguments_json: args,
                pipeline_input_json: None,
                streaming: false,
            },
        )
        .await?;
        assert!(matches!(terminal, CtmpStreamEvent::Completed { .. }));
        let report: TokenCountReport = facet_json::from_str(&items[0])?;
        assert_eq!(report.token_count, 2);
        assert!(!report.add_special_tokens);

        if let Some(connection) = &client.connection {
            let _ = connection.shutdown();
        }
        drop(client);
        Ok::<(), eyre::Report>(())
    })
    .await??;

    server.abort();
    Ok(())
}
