//! Synthetic failures only: managed artifacts are absent, so no model can load.
use std::process::Command;

fn failure(args: &[&str], file_filter: &str) -> (std::process::Output, String) {
    let root = tempfile::tempdir().unwrap();
    let log = root.path().join("diagnostics.ndjson");
    let output = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
        .args([
            "--log-filter",
            "off",
            "--log-format",
            "ndjson",
            "--log-file",
        ])
        .arg(&log)
        .args(["--log-file-filter", file_filter])
        .env(
            "TEAMY_LLM_SERVICE_HOME_DIR",
            root.path().join("FAKE_ENV_SECRET_HOME"),
        )
        .env(
            "TEAMY_LLM_SERVICE_CACHE_DIR",
            root.path().join("empty-cache"),
        )
        .env_remove("RUST_LOG")
        .args(args)
        .output()
        .unwrap();
    let capture = std::fs::read_to_string(&log).unwrap();
    (output, capture)
}

#[test]
fn missing_qwen_model_is_specific_redacted_and_nonzero_even_with_filters_off() {
    for file_filter in ["debug", "off"] {
        let (output, capture) = failure(
            &[
                "decide",
                "--provider",
                "qwen",
                "--prompt",
                "FAKE_ARG_SECRET",
                "--choice",
                "even",
                "--choice",
                "odd",
            ],
            file_filter,
        );
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(stderr.lines().count(), 1);
        assert!(stderr.contains("[model-not-prepared]"));
        assert!(stderr.contains("decide model list"));
        assert!(!stderr.contains("SECRET"));
        assert!(!capture.contains("SECRET"));
        if file_filter == "debug" {
            assert!(capture.contains("[model-not-prepared]"));
            assert!(capture.contains("Command finished"));
            assert!(capture.contains("\"success\":false"));
        } else {
            assert!(capture.is_empty());
        }
    }
}

#[test]
fn invalid_provider_configuration_never_implies_allocation_failure() {
    let (output, capture) = failure(
        &[
            "decide",
            "--provider",
            "qwen",
            "--device",
            "cpu",
            "--prompt",
            "FAKE_ARG_SECRET",
            "--choice",
            "even",
            "--choice",
            "odd",
        ],
        "debug",
    );
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("[invalid-input]"));
    assert!(!stderr.contains("gpu-resource-exhausted"));
    assert!(!stderr.contains("SECRET"));
    assert!(!capture.contains("SECRET"));
}

#[test]
fn video_cannot_be_enabled_with_text_prewarming() -> eyre::Result<()> {
    for selection in ["--model", "--model-dir"] {
        let (output, capture) = failure(
            &[
                "serve",
                "--onevision-cache",
                "FAKE_ARG_SECRET",
                selection,
                "FAKE_ARG_SECRET",
            ],
            "debug",
        );
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        for record in [String::from_utf8(output.stderr)?, capture] {
            assert!(record.contains("[video-resident]"), "{record}");
            assert!(!record.contains("SECRET"));
        }
    }
    Ok(())
}

#[test]
fn video_rejects_unsupported_inputs_and_redacts_caller_data() -> eyre::Result<()> {
    for (args, category) in [
        (
            vec!["--stream", "--question", "FAKE_ARG_SECRET"],
            "[invalid-input]",
        ),
        (vec!["--clip", "FAKE_ARG_SECRET.mp4"], "[invalid-input]"),
        (
            vec!["--stream", "--context-tokens", "4097"],
            "[invalid-input]",
        ),
        (vec!["--stream", "--answer-tokens", "0"], "[invalid-input]"),
        (vec!["--frame", "7=FAKE_ARG_SECRET.png"], "[video-cache]"),
    ] {
        let mut invocation = vec![
            "video",
            "--onevision-cache",
            "FAKE_ARG_SECRET_MISSING_CACHE",
        ];
        invocation.extend(args);
        let (output, capture) = failure(&invocation, "debug");
        let stderr = String::from_utf8(output.stderr)?;
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        for record in [stderr, capture] {
            assert!(record.contains(category), "{record}");
            assert!(!record.contains("SECRET"));
            assert!(!record.contains("decide --help"));
        }
    }
    Ok(())
}
