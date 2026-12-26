use super::*;
use eyre::Result;

#[test]
fn shared_json_matches_backend_fields() -> Result<()> {
    let question = VideoInput::Question(VideoQuestion {
        at_ms: ObservationTime(912),
        text: "what?".into(),
    });
    let json = facet_json::to_string(&question)?;
    assert_eq!(json, r#"{"question":{"at_ms":912,"text":"what?"}}"#);
    let event: VideoEvent = facet_json::from_str(
        r#"{"observed":{"at_ms":912,"control":"response","response":1,"source_tokens":71,"visual_tokens":48,"elapsed_us":83}}"#,
    )?;
    assert!(matches!(
        event,
        VideoEvent::Observed {
            response: Some(ResponseId(1)),
            ..
        }
    ));
    assert_eq!(facet_json::to_string(&VideoInput::Reset)?, r#""reset""#);
    assert!(
        facet_json::from_str::<VideoInput>(r#"{"frame":{"at_ms":1,"image":"a","path":"secret"}}"#)
            .is_err()
    );
    Ok(())
}

#[test]
fn require_real_media_and_a_positive_token_budget() {
    let bad = VideoConfig {
        answer_tokens: 0,
        ..VideoConfig::default()
    };
    assert!(bad.validate().is_err());
    let cfg = VideoConfig::default();
    for bad in [
        VideoInput::Frame(VideoFrame {
            at_ms: ObservationTime(0),
            image: "https://example.invalid/".into(),
            question: None,
        }),
        VideoInput::Clip(VideoClip {
            at_ms: ObservationTime(0),
            mp4: "AAAA".into(),
            every_ms: 0,
            phase_ms: 0,
            question: None,
        }),
        VideoInput::Question(VideoQuestion {
            at_ms: ObservationTime(1),
            text: " ".into(),
        }),
        VideoInput::Question(VideoQuestion {
            at_ms: ObservationTime(u64::MAX),
            text: "timestamp?".into(),
        }),
        VideoInput::Canvases(VideoCanvases {
            at_ms: ObservationTime(1000),
            fps: 0,
            images: vec![],
            positions: vec![],
            question: None,
        }),
        VideoInput::Cancel(CancelResponse {
            response: ResponseId(0),
        }),
    ] {
        assert!(bad.validate(cfg).is_err());
    }
}

#[test]
fn video_limits_cover_transport_shapes_and_replay_cost() -> Result<()> {
    let too_small = VideoConfig {
        frames: 3,
        ..VideoConfig::default()
    };
    let png_header = "iVBORw0KGgo=".to_string();
    // Pixel decoding and grid shape are checked independently inside the guest.
    let mut window = VideoCanvases {
        at_ms: ObservationTime(1000),
        fps: 12,
        images: vec![png_header.clone(), png_header],
        positions: vec![0; 54],
        question: None,
    };
    let input = VideoInput::Canvases(window.clone());
    input.validate(VideoConfig::default())?;
    assert!(input.validate(too_small).is_err());
    window.positions.pop();
    assert!(
        VideoInput::Canvases(window)
            .validate(VideoConfig::default())
            .is_err()
    );
    let invalid_config = VideoConfig {
        context_tokens: 65,
        answer_tokens: 64,
        ..VideoConfig::default()
    };
    assert!(invalid_config.validate().is_err());
    assert!(
        VideoConfig {
            frames: 1,
            ..too_small
        }
        .validate()
        .is_err()
    );
    Ok(())
}

#[tokio::test]
async fn poisoned_gpu_queue_is_an_internal_error_instead_of_transient_contention() -> Result<()> {
    use teamy_llm_burn_qwen35::paths::{AppHome, CacheHome};
    let mut service = TeamyLlmService::new(AppHome("unused".into()), CacheHome("unused".into()));
    service.onevision_cache = Some("unused".into());
    let gpu = service.gpu_queue.clone();
    let poisoned = std::panic::catch_unwind(move || {
        let Ok(_guard) = gpu.write() else { return };
        panic!("synthetic GPU queue failure");
    });
    assert!(poisoned.is_err());
    let (_tx, input) = mpsc::channel(1);
    let (events, _rx) = mpsc::channel(1);
    let error = service
        .video_session(
            VideoConfig::default(),
            input,
            events,
            CancellationToken::new(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind, ServiceErrorKind::Internal);
    assert!(error.message.contains("poisoned"));
    Ok(())
}

#[tokio::test]
async fn disabled_service_fails_before_admission_or_observation_read() -> Result<()> {
    use teamy_llm_burn_qwen35::paths::{AppHome, CacheHome};
    let service = TeamyLlmService::new(AppHome("unused".into()), CacheHome("unused".into()));
    let (_tx, input) = mpsc::channel(1);
    let (events, mut rx) = mpsc::channel(1);
    let Err(error) = service
        .video_session(
            VideoConfig::default(),
            input,
            events,
            CancellationToken::new(),
        )
        .await
    else {
        eyre::bail!("video enabled without configuration")
    };
    assert_eq!(error.kind, ServiceErrorKind::BackendUnavailable);
    assert!(error.message.contains("disabled"));
    assert!(rx.recv().await.is_none());
    Ok(())
}
