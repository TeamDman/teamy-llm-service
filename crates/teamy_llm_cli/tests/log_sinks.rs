use facet::Facet;
use std::fs;
use std::process::Command;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

#[derive(Debug, Facet)]
struct LogLine {
    level: String,
}

fn scratch() -> std::path::PathBuf {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "teamy-log-test-{}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
}

#[test]
fn default_stderr_is_quiet_while_file_retains_dispatch_completion_and_span_timings() {
    let root = scratch();
    let file = root.join("capture.ndjson");
    let output = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
        .args([
            "--log-format",
            "ndjson",
            "--output-format",
            "json",
            "--log-file",
        ])
        .arg(&file)
        .env("TEAMY_LLM_SERVICE_HOME_DIR", root.join("synthetic-home"))
        .env("TEAMY_LLM_SERVICE_CACHE_DIR", root.join("synthetic-cache"))
        .args(["model", "default", "show"])
        .env_remove("RUST_LOG")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8(output.stderr).unwrap();
    for line in stderr.lines() {
        let record: LogLine = facet_json::from_str(line).unwrap();
        assert_ne!(record.level, "DEBUG");
    }
    assert!(stderr.is_empty(), "{stderr}");
    let file_text = fs::read_to_string(&file).unwrap();
    assert!(
        file_text
            .lines()
            .map(|line| facet_json::from_str::<LogLine>(line).unwrap())
            .any(|record| record.level == "DEBUG")
    );
    assert!(!file_text.contains('\u{1b}'));
    assert!(file_text.contains("Dispatching command"));
    assert!(file_text.contains("Command finished"));
    assert!(file_text.contains("\"success\":true"));
    assert!(file_text.contains("\"elapsed_ms\":"));
    assert!(file_text.contains("time.busy"));
    assert!(file_text.contains("time.idle"));
    assert!(!file_text.contains("Task progress"));
    assert!(!file_text.contains("teamy::progress"));
    assert!(
        !String::from_utf8(output.stdout)
            .unwrap()
            .contains("Task progress")
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn stderr_off_does_not_disable_file_and_existing_files_are_appended() {
    let root = scratch();
    fs::create_dir_all(&root).unwrap();
    let file = root.join("capture.log");
    fs::write(&file, "prior record\n").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
        .args([
            "--log-filter",
            "off",
            "--log-file-format",
            "text",
            "--log-file",
        ])
        .arg(&file)
        .env("TEAMY_LLM_SERVICE_HOME_DIR", root.join("synthetic-home"))
        .env("TEAMY_LLM_SERVICE_CACHE_DIR", root.join("synthetic-cache"))
        .args(["model", "default", "show"])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    let text = fs::read_to_string(&file).unwrap();
    assert!(text.starts_with("prior record\n"));
    assert!(text.contains("diagnostic logging initialized"));
    assert!(!text.contains('\u{1b}'));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn invalid_filters_have_no_file_effects_and_emergency_json_omits_raw_payloads() {
    let root = scratch();
    let file = root.join("SYNTHETIC_SECRET_NEVER_LOG.ndjson");
    let output = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
        .args([
            "--log-format",
            "ndjson",
            "--log-file-filter",
            "fixture=bogus",
            "--log-file",
        ])
        .arg(&file)
        .env("TEAMY_LLM_SERVICE_HOME_DIR", root.join("synthetic-home"))
        .env("TEAMY_LLM_SERVICE_CACHE_DIR", root.join("synthetic-cache"))
        .args(["model", "default", "show"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(!file.exists());
    let stderr = String::from_utf8(output.stderr).unwrap();
    for line in stderr.lines() {
        let _: LogLine = facet_json::from_str(line).unwrap();
    }
    assert!(!stderr.contains("SYNTHETIC_SECRET"));
}

#[test]
fn ndjson_parse_failures_are_safe_and_help_does_not_open_a_file() {
    let output = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
        .args(["--log-format", "ndjson", "--unknown-SYNTHETIC_SECRET"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(!stderr.contains("SYNTHETIC_SECRET"));
    for line in stderr.lines() {
        let _: LogLine = facet_json::from_str(line).unwrap();
    }
    let root = scratch();
    let file = root.join("must-not-exist.ndjson");
    let output = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
        .args(["--log-format", "ndjson", "--log-file"])
        .arg(&file)
        .arg("--help")
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(!file.exists());
}

#[test]
fn text_parse_failure_cannot_echo_sensitive_arguments() {
    let output = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
        .args(["--unknown-SYNTHETIC_SECRET"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(
        !String::from_utf8(output.stderr)
            .unwrap()
            .contains("SYNTHETIC_SECRET")
    );
}

#[test]
fn format_matrix_preserves_typed_stdout_and_independent_file_off() {
    for stderr_format in ["text", "ndjson"] {
        for file_format in ["text", "ndjson"] {
            let root = scratch();
            let file = root.join("capture.log");
            let output = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
                .args([
                    "--log-format",
                    stderr_format,
                    "--log-file-format",
                    file_format,
                    "--output-format",
                    "json",
                    "--log-file",
                ])
                .arg(&file)
                .env("TEAMY_LLM_SERVICE_HOME_DIR", root.join("home"))
                .env("TEAMY_LLM_SERVICE_CACHE_DIR", root.join("cache"))
                .args(["model", "default", "show"])
                .env_remove("RUST_LOG")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let result: teamy_llm_service::ModelDefaultInfo =
                facet_json::from_slice(&output.stdout).unwrap();
            assert_eq!(result.version, 1);
            let stderr = String::from_utf8(output.stderr).unwrap();
            let capture = fs::read_to_string(&file).unwrap();
            assert!(!capture.contains('\u{1b}'));
            if stderr_format == "ndjson" {
                for line in stderr.lines() {
                    let _: LogLine = facet_json::from_str(line).unwrap();
                }
            }
            if file_format == "ndjson" {
                for line in capture.lines() {
                    let _: LogLine = facet_json::from_str(line).unwrap();
                }
            }
            let output = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
                .args([
                    "--log-format",
                    "ndjson",
                    "--log-file-filter",
                    "off",
                    "--log-file",
                ])
                .arg(root.join("off.ndjson"))
                .env("TEAMY_LLM_SERVICE_HOME_DIR", root.join("home"))
                .env("TEAMY_LLM_SERVICE_CACHE_DIR", root.join("cache"))
                .args(["model", "default", "show"])
                .env_remove("RUST_LOG")
                .output()
                .unwrap();
            assert!(output.status.success());
            assert!(fs::read(root.join("off.ndjson")).unwrap().is_empty());
            assert!(output.stderr.is_empty());
            fs::remove_dir_all(root).unwrap();
        }
    }
}
#[test]
fn invalid_daemon_filters_have_no_file_effects() {
    for directive in ["source=invalid".to_owned(), "x".repeat(4097)] {
        let root = scratch();
        let file = root.join("SYNTHETIC_SECRET.ndjson");
        let output = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
            .args(["--log-format", "ndjson", "--daemon-log-filter"])
            .arg(directive)
            .arg("--log-file")
            .arg(&file)
            .args(["serve"])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(!file.exists());
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(!stderr.contains("SYNTHETIC_SECRET"));
        for line in stderr.lines() {
            let _: LogLine = facet_json::from_str(line).unwrap();
        }
    }
}
#[test]
fn failed_command_preserves_completion_and_safe_failure_even_with_stderr_off() {
    let root = scratch();
    let home = root.join("home");
    fs::create_dir_all(&home).unwrap();
    fs::write(
        home.join("default-model.json"),
        b"SYNTHETIC_SECRET_INVALID_JSON",
    )
    .unwrap();
    let file = root.join("failure.ndjson");
    let output = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
        .args([
            "--log-filter",
            "off",
            "--log-format",
            "ndjson",
            "--log-file",
        ])
        .arg(&file)
        .env("TEAMY_LLM_SERVICE_HOME_DIR", &home)
        .env("TEAMY_LLM_SERVICE_CACHE_DIR", root.join("cache"))
        .args(["model", "default", "show"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_eq!(stderr.lines().count(), 1);
    assert_eq!(
        facet_json::from_str::<LogLine>(stderr.trim())
            .unwrap()
            .level,
        "ERROR"
    );
    let capture = fs::read_to_string(&file).unwrap();
    assert!(capture.contains("Dispatching command"));
    assert!(capture.contains("Command finished"));
    assert!(capture.contains("\"success\":false"));
    assert!(capture.contains("\"event_kind\":\"failure\""));
    assert!(capture.contains("time.busy"));
    assert!(!capture.contains("Task progress"));
    assert!(!capture.contains("SYNTHETIC_SECRET"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn debug_stderr_reports_dispatch_and_completion_without_fake_work_or_span_close_noise() {
    for format in ["text", "ndjson"] {
        let root = scratch();
        fs::create_dir_all(&root).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_teamy-llm"))
            .args(["--debug", "--log-format", format, "--output-format", "json"])
            .env("TEAMY_LLM_SERVICE_HOME_DIR", root.join("home"))
            .env("TEAMY_LLM_SERVICE_CACHE_DIR", root.join("cache"))
            .env_remove("RUST_LOG")
            .args(["model", "default", "show"])
            .output()
            .unwrap();
        assert!(output.status.success());
        let _: teamy_llm_service::ModelDefaultInfo =
            facet_json::from_slice(&output.stdout).unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("Dispatching command"));
        assert!(stderr.contains("Command finished"));
        assert!(!stderr.contains("Task progress"));
        assert!(!stderr.contains("time.busy"));
        assert!(!stderr.contains("time.idle"));
        if format == "ndjson" {
            for line in stderr.lines() {
                let _: LogLine = facet_json::from_str(line).unwrap();
            }
        }
        fs::remove_dir_all(root).unwrap();
    }
}
