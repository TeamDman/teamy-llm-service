//! No inference: a synthetic holder blocks every owning command before initialization.
use std::fs::OpenOptions;
use std::process::{Command, Output};

#[test]
fn contention_is_essential_redacted_and_exempts_transport_and_metadata() {
    let root = tempfile::tempdir().unwrap();
    let dirs = directories_next::BaseDirs::new().unwrap();
    let path = dirs
        .data_local_dir()
        .join("teamy-llm-service")
        .join("runner.lock");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(3);
    }
    let holder = options.open(&path).unwrap();
    holder
        .try_lock()
        .expect("run this focused test sequentially with no new lock-aware runner active");
    let log = root.path().join("log.ndjson");
    let run = |args: &[&str]| -> Output {
        Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
            .args([
                "--log-filter",
                "off",
                "--log-file-filter",
                "off",
                "--log-format",
                "ndjson",
                "--log-file",
            ])
            .arg(&log)
            .args(args)
            .env(
                "TEAMY_LLM_SERVICE_HOME_DIR",
                root.path().join("FAKE_ENV_SECRET"),
            )
            .env(
                "TEAMY_LLM_SERVICE_CACHE_DIR",
                root.path().join("empty-cache"),
            )
            .env_remove("RUST_LOG")
            .env_remove("TEAMY_LLM_WORKER_DAEMON_ADDRESS")
            .output()
            .unwrap()
    };
    // Both serve endpoints and every provider fail on the same holder. No server
    // is started, no input/model is read, and no backend can reach initialization.
    let local: &[&[&str]] = &[
        &["serve"],
        &[
            "serve",
            "--address",
            r"local://\\.\pipe\teamy-lock-fixture-other",
        ],
        &["prompt", "FAKE_ARG_SECRET"],
        &[
            "decide",
            "--provider",
            "native",
            "--prompt",
            "FAKE_ARG_SECRET",
        ],
        &[
            "decide",
            "--provider",
            "onnx",
            "--prompt",
            "FAKE_ARG_SECRET",
        ],
        &[
            "decide",
            "--provider",
            "qwen",
            "--prompt",
            "FAKE_ARG_SECRET",
        ],
        &["doctor", "benchmark"],
        &["model", "prepare"],
    ];
    for args in local {
        let output = run(args);
        assert!(!output.status.success(), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(stderr.lines().count(), 1, "{args:?}: {stderr}");
        assert!(stderr.contains("[runner-busy]"), "{args:?}: {stderr}");
        assert!(stderr.contains("already running daemon"));
        assert!(!stderr.contains("SECRET"));
        assert!(std::fs::read_to_string(&log).unwrap().is_empty());
    }
    for args in [
        vec!["--help"],
        vec!["model", "list"],
        vec!["decide", "model", "list"],
        vec!["prompt", "--render-only", "--template", "text"],
    ] {
        let output = run(&args);
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let endpoint = format!(
        r"local://\\.\pipe\teamy-lock-fixture-{}",
        std::process::id()
    );
    // Absent fake endpoint: prove clients proceed without contacting the real daemon.
    for args in [
        vec!["status", "--address", &endpoint],
        vec!["prompt", "--daemon", &endpoint, "--", "text"],
        vec![
            "decide", "--daemon", &endpoint, "--prompt", "text", "--choice", "even", "--choice",
            "odd",
        ],
    ] {
        let output = run(&args);
        assert!(
            !String::from_utf8_lossy(&output.stderr).contains("[runner-busy]"),
            "{args:?}"
        );
    }
    let script = root.path().join("session.json");
    std::fs::write(
        &script,
        r#"{"version":1,"actions":[{"prompt":{"text":"FAKE_ARG_SECRET"}}]}"#,
    )
    .unwrap();
    let output = run(&[
        "interactive",
        "--model",
        "synthetic-lock-fixture",
        "--script",
        script.to_str().unwrap(),
    ]);
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(!output.status.success());
    assert!(stderr.contains("[runner-busy]"), "{stderr}");
    assert!(!stderr.contains("SECRET"));
    let output = run(&[
        "interactive",
        "--model",
        "synthetic-lock-fixture",
        "--daemon",
        &endpoint,
        "--script",
        script.to_str().unwrap(),
    ]);
    assert!(!String::from_utf8_lossy(&output.stderr).contains("[runner-busy]"));
    assert!(!String::from_utf8_lossy(&output.stdout).contains("[runner-busy]"));
    drop(holder);
    // Missing isolated artifacts fail after a released lock, rather than retaining
    // stale ownership. This still cannot load a real model.
    let output = run(&[
        "decide",
        "--provider",
        "qwen",
        "--prompt",
        "text",
        "--choice",
        "even",
        "--choice",
        "odd",
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("[model-not-prepared]"));
}
