//! CTMP v3 manifest export and Vox RPC service provider for `teamy-llm`.

mod cancel_on_drop;
mod ctmp_chat_outcome;
mod ctmp_chat_translation;
mod ctmp_empty_args;
mod ctmp_parsed_tool_call;
mod ctmp_provider;
mod ctmp_tokens_args;

pub use ctmp_empty_args::CtmpEmptyArgs;
pub use ctmp_provider::CtmpProvider;
pub use ctmp_tokens_args::CtmpTokensArgs;

use std::collections::BTreeMap;
use std::io::{Write, stderr, stdout};
use std::sync::Arc;

use crate::cli::tokens::TokenCountReport;
use cloud_terrastodon_ctmp::{
    CTMP_VOX_TRANSPORT, Command as CtmpCommand, Contract, Manifest, ModDescriptor,
    ModelBackendChatFrame, ModelBackendChatRequest, ModelBackendListResponse, Output, PROTOCOL,
    TypeGraph,
};
use cloud_terrastodon_ctmp_vox::{CtmpServiceDispatcher, StreamLink, acceptor_on};
use cloud_terrastodon_registry::Effect;
use eyre::{Result, WrapErr, eyre};
use facet::Facet;
use teamy_llm_service::TeamyLlmService;
use tokio::runtime::Builder;

const MAX_RECEIVE_FRAME_BYTES: u32 = 9 * 1024 * 1024;

/// Return the CTMP bootstrap flag when invoked with the exact standalone flag vector.
#[must_use]
pub(crate) fn invocation_flag(arguments: &[String]) -> Option<&str> {
    match arguments {
        [flag] if matches!(flag.as_str(), "--ctmp-export" | "--ctmp-serve") => Some(flag.as_str()),
        _ => None,
    }
}

/// Build the validated CTMP v3 [`Manifest`] exposing `teamy-llm` (`models`, `chat`, `tokens`).
pub fn manifest() -> Result<Manifest> {
    let mut types = TypeGraph::new("teamy-llm");
    types.bind_model_backend()?;

    let empty_input = types.export(CtmpEmptyArgs::SHAPE)?;
    let models_output = types.export(ModelBackendListResponse::SHAPE)?;
    let chat_input = types.export(ModelBackendChatRequest::SHAPE)?;
    let chat_output = types.export(ModelBackendChatFrame::SHAPE)?;
    let tokens_input = types.export(CtmpTokensArgs::SHAPE)?;
    let tokens_output = types.export(TokenCountReport::SHAPE)?;

    let mut models = CtmpCommand::new("models", &[]);
    models.description = Some("List prepared Teamy LLM models.".into());
    models.transport = Some(CTMP_VOX_TRANSPORT.into());
    models.contract = Some(Contract {
        input: empty_input,
        output: Output::Value(models_output),
        effects: vec![Effect::Read],
    });

    let mut chat = CtmpCommand::new("chat", &[]);
    chat.description = Some("Stream a local chat completion turn.".into());
    chat.transport = Some(CTMP_VOX_TRANSPORT.into());
    chat.contract = Some(Contract {
        input: chat_input,
        output: Output::Stream(chat_output),
        effects: vec![Effect::Read],
    });

    let tokens_config = figue::builder::<CtmpTokensArgs>()?.build();
    let mut tokens = CtmpCommand::new("tokens", &[]);
    tokens.reflect::<CtmpTokensArgs>(&tokens_config.schema, &mut types)?;
    tokens.description =
        Some("Count tokens for text or a UTF-8 file without loading model weights.".into());
    tokens.transport = Some(CTMP_VOX_TRANSPORT.into());
    tokens.contract = Some(Contract {
        input: tokens_input,
        output: Output::Value(tokens_output),
        effects: vec![Effect::Read],
    });

    let mut root = CtmpCommand::new("teamy-llm", &["llm"]);
    root.description = Some("Local Rust inference and offline tokenization.".into());
    root.children = vec![models, chat, tokens];

    let descriptor = ModDescriptor {
        id: "teamy-llm".into(),
        commands: vec![root],
        things: types.finish(),
    };
    let manifest = Manifest {
        protocol: PROTOCOL,
        provider: env!("CARGO_PKG_NAME").into(),
        version: env!("CARGO_PKG_VERSION").into(),
        mods: vec![descriptor],
        dependencies: BTreeMap::new(),
    };
    manifest.validate()?;
    Ok(manifest)
}

/// Handle `--ctmp-export` or `--ctmp-serve` before normal CLI startup.
pub(crate) fn run(flag: &str) -> Result<()> {
    let manifest = Arc::new(manifest()?);
    match flag {
        "--ctmp-export" => {
            let encoded = manifest.encode()?;
            let mut out = stdout().lock();
            out.write_all(encoded.as_bytes())?;
            out.flush()?;
            Ok(())
        }
        "--ctmp-serve" => {
            let _initialized = tracing_subscriber::fmt()
                .with_writer(stderr)
                .with_ansi(false)
                .try_init();
            crate::resolve_cublas()?;
            let service = TeamyLlmService::from_default_dirs()
                .wrap_err(crate::safe_failure::SafeFailure::Configuration)?;
            let provider = CtmpProvider::new(manifest, service)?;
            Builder::new_multi_thread()
                .enable_all()
                .build()
                .wrap_err(crate::safe_failure::SafeFailure::Runtime)?
                .block_on(async {
                    let link = StreamLink::stdio().max_receive_frame_bytes(MAX_RECEIVE_FRAME_BYTES);
                    let connection = acceptor_on(link)
                        .on_lane(CtmpServiceDispatcher::new(provider))
                        .establish_connection()
                        .await
                        .map_err(|error| eyre!("CTMP connection failed: {error:?}"))?;
                    connection.closed().await;
                    Ok::<(), eyre::Report>(())
                })
        }
        _ => Err(eyre!(
            "CTMP v3 uses --ctmp-export or --ctmp-serve; reinstall the mod from this executable"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cloud_terrastodon_ctmp::{
        CtmpCallRequest, MODEL_BACKEND_CHAT_FRAME_TYPE_ID, MODEL_BACKEND_CHAT_REQUEST_TYPE_ID,
        MODEL_BACKEND_LIST_TYPE_ID, Thing,
    };

    #[test]
    fn manifest_exports_valid_v3_model_backend_and_tokens_routes() -> Result<()> {
        let exported = manifest()?;
        assert_eq!(exported.protocol, PROTOCOL);
        let encoded = exported.encode()?;
        let decoded = Manifest::decode(encoded.as_bytes())?;
        decoded.validate()?;

        let descriptor = &decoded.mods[0];
        assert_eq!(descriptor.id, "teamy-llm");
        let root = &descriptor.commands[0];
        assert_eq!(root.name, "teamy-llm");
        assert_eq!(root.aliases, ["llm"]);

        let routes = descriptor
            .model_backend_routes()
            .expect("model backend routes should be discovered");
        assert_eq!(routes.list_command_path, ["teamy-llm", "models"]);
        assert_eq!(routes.chat_command_path, ["teamy-llm", "chat"]);

        let models = root.child("models").expect("models command");
        assert_eq!(models.transport.as_deref(), Some(CTMP_VOX_TRANSPORT));
        let models_contract = models.contract.as_ref().expect("models contract");
        assert_eq!(models_contract.effects, [Effect::Read]);
        assert_eq!(
            models_contract.output,
            Output::Value(MODEL_BACKEND_LIST_TYPE_ID.into())
        );

        let chat = root.child("chat").expect("chat command");
        assert_eq!(chat.transport.as_deref(), Some(CTMP_VOX_TRANSPORT));
        let chat_contract = chat.contract.as_ref().expect("chat contract");
        assert_eq!(chat_contract.effects, [Effect::Read]);
        assert_eq!(chat_contract.input, MODEL_BACKEND_CHAT_REQUEST_TYPE_ID);
        assert_eq!(
            chat_contract.output,
            Output::Stream(MODEL_BACKEND_CHAT_FRAME_TYPE_ID.into())
        );

        let tokens = root.child("tokens").expect("tokens command");
        assert_eq!(tokens.transport.as_deref(), Some(CTMP_VOX_TRANSPORT));
        let tokens_contract = tokens.contract.as_ref().expect("tokens contract");
        assert_eq!(tokens_contract.effects, [Effect::Read]);
        assert!(matches!(tokens_contract.output, Output::Value(_)));

        let Some(Thing::Record(fields)) = descriptor.things.get(&tokens_contract.input) else {
            panic!("tokens input should be a CTMP Record");
        };
        for arg in &tokens.arguments {
            assert!(
                fields.contains_key(&arg.name),
                "reflected CLI argument {:?} missing from Thing::Record fields {:?}",
                arg.name,
                fields.keys().collect::<Vec<_>>()
            );
        }

        // Verify omitted defaulted fields validate cleanly under CTMP v3.
        CtmpCallRequest {
            command_path: vec!["teamy-llm".into(), "tokens".into()],
            arguments_json: r#"{"text":["ab","ba"]}"#.into(),
            pipeline_input_json: None,
            streaming: false,
        }
        .validate(descriptor)?;

        CtmpCallRequest {
            command_path: vec!["teamy-llm".into(), "models".into()],
            arguments_json: "{}".into(),
            pipeline_input_json: None,
            streaming: false,
        }
        .validate(descriptor)?;

        Ok(())
    }
}
