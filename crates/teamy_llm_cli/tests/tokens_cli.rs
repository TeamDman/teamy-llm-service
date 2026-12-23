//! End-to-end CLI tests for `teamy-llm tokens` using a synthetic offline BPE tokenizer.
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use teamy_llm_burn_qwen35::model::{
    HF_CONFIG_FILE_NAME, KNOWN_LLM_MODELS, MODEL_FILE_NAME, TOKENIZER_CONFIG_FILE_NAME,
    TOKENIZER_FILE_NAME, add_registered_model_dir, managed_model_dir, write_model_metadata,
};
use teamy_llm_burn_qwen35::paths::{AppHome, CacheHome};
use teamy_llm_cli::cli::tokens::TokenCountReport;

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

fn write_managed_model(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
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
    fs::write(model_dir.join(HF_CONFIG_FILE_NAME), b"{}").unwrap();
    write_model_metadata(&model_dir, known, false).unwrap();
    add_registered_model_dir(&app, &model_dir).unwrap();
    (app.0, cache.0, model_dir)
}

fn run_cli(home: &Path, cache: &Path, args: &[&str], stdin_bytes: Option<&[u8]>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_teamy-llm"));
    command
        .args(["--log-filter", "off"])
        .args(args)
        .env("TEAMY_LLM_SERVICE_HOME_DIR", home)
        .env("TEAMY_LLM_SERVICE_CACHE_DIR", cache)
        .env_remove("RUST_LOG")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if stdin_bytes.is_some() {
        command.stdin(Stdio::piped());
    } else {
        command.stdin(Stdio::null());
    }
    let mut child = command.spawn().unwrap();
    if let Some(bytes) = stdin_bytes {
        child.stdin.take().unwrap().write_all(bytes).unwrap();
    }
    child.wait_with_output().unwrap()
}

#[test]
fn positional_text_and_no_special_tokens_produce_expected_json_and_text() {
    let temp = tempfile::tempdir().unwrap();
    let (home, cache, model_dir) = write_managed_model(temp.path());

    let output = run_cli(
        &home,
        &cache,
        &["tokens", "--output-format", "json", "ab", "ba"],
        None,
    );
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: TokenCountReport =
        facet_json::from_slice(&output.stdout).expect("valid JSON TokenCountReport");
    assert_eq!(report.version, 1);
    assert_eq!(report.model_id, KNOWN_LLM_MODELS[0].name);
    assert_eq!(
        PathBuf::from(&report.tokenizer_path),
        model_dir.join(TOKENIZER_FILE_NAME)
    );
    assert!(report.add_special_tokens);
    assert_eq!(report.token_count, 3);
    assert_eq!(report.char_count, 5);
    assert_eq!(report.byte_count, 5);
    assert_eq!(report.line_count, 1);
    assert!(report.elapsed_ms >= 0.0);

    let no_special = run_cli(
        &home,
        &cache,
        &[
            "tokens",
            "--no-special-tokens",
            "--output-format",
            "json",
            "ab",
            "ba",
        ],
        None,
    );
    assert!(
        no_special.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&no_special.stderr)
    );
    let no_special_report: TokenCountReport = facet_json::from_slice(&no_special.stdout).unwrap();
    assert!(!no_special_report.add_special_tokens);
    assert_eq!(no_special_report.token_count, 2);

    let text_output = run_cli(
        &home,
        &cache,
        &["tokens", "--output-format", "text", "ab", "ba"],
        None,
    );
    assert!(
        text_output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&text_output.stderr)
    );
    let stdout = String::from_utf8(text_output.stdout).unwrap();
    assert!(stdout.starts_with("3 tokens\n"), "{stdout}");
    assert!(stdout.contains(KNOWN_LLM_MODELS[0].name), "{stdout}");
    assert!(stdout.contains("5 chars, 5 bytes, 1 line"), "{stdout}");
}

#[test]
fn file_and_stdin_inputs_work_with_explicit_model_dir() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("empty-home");
    let cache = temp.path().join("empty-cache");
    let tokenizer_dir = temp.path().join("standalone-bpe");
    fs::create_dir_all(&tokenizer_dir).unwrap();
    fs::write(
        tokenizer_dir.join(TOKENIZER_FILE_NAME),
        SYNTHETIC_BPE_TOKENIZER_JSON,
    )
    .unwrap();

    let input_file = temp.path().join("input.txt");
    let file_text = "ab ba\ncafé\n";
    fs::write(&input_file, file_text).unwrap();

    let from_file = run_cli(
        &home,
        &cache,
        &[
            "tokens",
            "--model-dir",
            tokenizer_dir.to_str().unwrap(),
            "--file",
            input_file.to_str().unwrap(),
            "--output-format",
            "json",
        ],
        None,
    );
    assert!(
        from_file.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&from_file.stderr)
    );
    let file_report: TokenCountReport = facet_json::from_slice(&from_file.stdout).unwrap();
    assert_eq!(file_report.model_id, "standalone-bpe");
    assert_eq!(
        PathBuf::from(&file_report.tokenizer_path),
        tokenizer_dir.join(TOKENIZER_FILE_NAME)
    );
    assert!(file_report.add_special_tokens);
    assert_eq!(file_report.char_count, file_text.chars().count());
    assert_eq!(file_report.byte_count, file_text.len());
    assert_eq!(file_report.line_count, 2);

    for stdin_args in [
        vec![
            "tokens",
            "--model-dir",
            tokenizer_dir.to_str().unwrap(),
            "--no-special-tokens",
            "--output-format",
            "json",
            "-",
        ],
        vec![
            "tokens",
            "--model-dir",
            tokenizer_dir.to_str().unwrap(),
            "--no-special-tokens",
            "--output-format",
            "json",
            "--",
            "-",
        ],
    ] {
        let from_stdin = run_cli(&home, &cache, &stdin_args, Some(b"ab ba"));
        assert!(
            from_stdin.status.success(),
            "args={stdin_args:?} stderr: {}",
            String::from_utf8_lossy(&from_stdin.stderr)
        );
        let stdin_report: TokenCountReport = facet_json::from_slice(&from_stdin.stdout).unwrap();
        assert!(!stdin_report.add_special_tokens);
        assert_eq!(stdin_report.token_count, 2);
        assert_eq!(stdin_report.char_count, 5);
        assert_eq!(stdin_report.byte_count, 5);
        assert_eq!(stdin_report.line_count, 1);
    }
}

#[test]
fn conflicting_and_missing_inputs_and_missing_models_fail_cleanly() {
    let temp = tempfile::tempdir().unwrap();
    let (home, cache, _) = write_managed_model(temp.path());
    let sample_file = temp.path().join("sample.txt");
    fs::write(&sample_file, "ab").unwrap();

    for invalid_args in [
        vec!["tokens"],
        vec!["tokens", "--file", sample_file.to_str().unwrap(), "ab"],
        vec![
            "tokens",
            "--model",
            KNOWN_LLM_MODELS[0].name,
            "--model-dir",
            temp.path().to_str().unwrap(),
            "ab",
        ],
    ] {
        let output = run_cli(&home, &cache, &invalid_args, None);
        assert!(!output.status.success(), "{invalid_args:?}");
        assert!(output.stdout.is_empty(), "{invalid_args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("[invalid-input]"),
            "{invalid_args:?}: {stderr}"
        );
    }

    let missing_model = run_cli(
        &temp.path().join("absent-home"),
        &temp.path().join("absent-cache"),
        &["tokens", "ab"],
        None,
    );
    assert!(!missing_model.status.success());
    assert!(missing_model.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&missing_model.stderr);
    assert!(stderr.contains("[model-not-prepared]"), "{stderr}");

    let missing_file = temp.path().join("does-not-exist.txt");
    let missing_file_out = run_cli(
        &home,
        &cache,
        &["tokens", "--file", missing_file.to_str().unwrap()],
        None,
    );
    assert!(!missing_file_out.status.success());
    assert!(missing_file_out.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&missing_file_out.stderr).contains("[invalid-input]"),
        "{}",
        String::from_utf8_lossy(&missing_file_out.stderr)
    );

    let invalid_utf8 = temp.path().join("binary.bin");
    fs::write(&invalid_utf8, [0xff_u8, 0xfe]).unwrap();
    let invalid_utf8_out = run_cli(
        &home,
        &cache,
        &["tokens", "--file", invalid_utf8.to_str().unwrap()],
        None,
    );
    assert!(!invalid_utf8_out.status.success());
    assert!(invalid_utf8_out.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&invalid_utf8_out.stderr).contains("[invalid-input]"),
        "{}",
        String::from_utf8_lossy(&invalid_utf8_out.stderr)
    );
}

#[test]
fn named_model_empty_file_and_literal_separator_work_end_to_end() {
    let temp = tempfile::tempdir().unwrap();
    let (home, cache, model_dir) = write_managed_model(temp.path());

    let empty_file = temp.path().join("empty.txt");
    fs::write(&empty_file, "").unwrap();
    let empty_out = run_cli(
        &home,
        &cache,
        &[
            "tokens",
            "--model",
            KNOWN_LLM_MODELS[0].name,
            "--no-special-tokens",
            "--file",
            empty_file.to_str().unwrap(),
        ],
        None,
    );
    assert!(
        empty_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&empty_out.stderr)
    );
    // Redirected stdout without --output-format defaults to JSON.
    let empty_report: TokenCountReport = facet_json::from_slice(&empty_out.stdout).unwrap();
    assert_eq!(empty_report.model_id, KNOWN_LLM_MODELS[0].name);
    assert_eq!(
        PathBuf::from(&empty_report.tokenizer_path),
        model_dir.join(TOKENIZER_FILE_NAME)
    );
    assert!(!empty_report.add_special_tokens);
    assert_eq!(empty_report.token_count, 0);
    assert_eq!(empty_report.char_count, 0);
    assert_eq!(empty_report.byte_count, 0);
    assert_eq!(empty_report.line_count, 0);

    let literal_out = run_cli(
        &home,
        &cache,
        &[
            "tokens",
            "--output-format",
            "json",
            "--",
            "--no-special-tokens",
        ],
        None,
    );
    assert!(
        literal_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&literal_out.stderr)
    );
    let literal_report: TokenCountReport = facet_json::from_slice(&literal_out.stdout).unwrap();
    assert!(literal_report.add_special_tokens);
    assert_eq!(literal_report.byte_count, "--no-special-tokens".len());
}
