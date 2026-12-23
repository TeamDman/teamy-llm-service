//! Input acquisition for `teamy-llm tokens`: positional text, a UTF-8 file, or solitary `-` stdin.
use std::io::Read;
use std::path::{Path, PathBuf};

use eyre::{Result, WrapErr, ensure};
use teamy_cancellation::CancellationToken;

pub(super) fn uses_stdin(arguments: &[String]) -> bool {
    arguments.len() == 1 && arguments[0] == "-"
}

pub(super) fn validate_inputs(file: Option<&Path>, text: &[String]) -> Result<()> {
    ensure!(
        file.is_none() || text.is_empty(),
        "--file cannot be combined with positional text"
    );
    ensure!(
        file.is_some() || !text.is_empty(),
        "tokens command requires positional text, '-' for stdin, or --file <path>"
    );
    ensure!(
        !file.is_some_and(|path| path.as_os_str().is_empty()),
        "--file path must not be empty"
    );
    Ok(())
}

pub(super) fn read_utf8(mut reader: impl Read) -> Result<String> {
    let mut bytes = Vec::new();
    reader
        .read_to_end(&mut bytes)
        .wrap_err("cannot read text from stdin")?;
    String::from_utf8(bytes).wrap_err("stdin text must be valid UTF-8")
}

pub(super) async fn resolve_text(
    file: Option<PathBuf>,
    text: Vec<String>,
    cancellation: &CancellationToken,
) -> Result<String> {
    crate::bail_if_cancelled(cancellation)?;
    if let Some(path) = file {
        let bytes = tokio::select! {
            result = tokio::fs::read(&path) => result
                .wrap_err_with(|| format!("cannot read input file {}", path.display()))
                .wrap_err(crate::safe_failure::SafeFailure::InvalidInput)?,
            _ = crate::cli::prompt::streaming::wait_cancelled(cancellation) => {
                crate::bail_if_cancelled(cancellation)?;
                unreachable!("cancellation waiter only completes for a cancelled token")
            }
        };
        return String::from_utf8(bytes)
            .wrap_err_with(|| format!("input file {} must be valid UTF-8", path.display()))
            .wrap_err(crate::safe_failure::SafeFailure::InvalidInput);
    }
    if !uses_stdin(&text) {
        return Ok(text.join(" "));
    }
    // A detached OS reader lets cancellation end the CLI even if a pipe's
    // producer leaves stdin open. Tokio's blocking pool waits for its tasks at
    // shutdown, so it must not own this potentially indefinite read.
    let (sender, receiver) = tokio::sync::oneshot::channel();
    std::thread::Builder::new()
        .name("llm-tokens-stdin".into())
        .spawn(move || {
            let result = read_utf8(std::io::stdin().lock());
            let _ = sender.send(result);
        })
        .wrap_err("cannot start stdin reader")?;
    tokio::select! {
        result = receiver => result
            .wrap_err("stdin reader stopped unexpectedly")?
            .wrap_err(crate::safe_failure::SafeFailure::InvalidInput),
        _ = crate::cli::prompt::streaming::wait_cancelled(cancellation) => {
            crate::bail_if_cancelled(cancellation)?;
            unreachable!("cancellation waiter only completes for a cancelled token")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_solitary_dash_selects_stdin() {
        assert!(uses_stdin(&["-".into()]));
        for arguments in [vec![], vec!["--".into()], vec!["a".into(), "-".into()]] {
            assert!(!uses_stdin(&arguments));
        }
    }

    #[test]
    fn input_validation_requires_exactly_one_source() {
        assert!(validate_inputs(None, &[]).is_err());
        assert!(validate_inputs(Some(Path::new("input.txt")), &["hello".into()]).is_err());
        assert!(validate_inputs(Some(Path::new("")), &[]).is_err());
        assert!(validate_inputs(Some(Path::new("input.txt")), &[]).is_ok());
        assert!(validate_inputs(None, &["hello".into()]).is_ok());
        assert!(validate_inputs(None, &["-".into()]).is_ok());
        assert!(validate_inputs(None, &[String::new()]).is_ok());
    }

    #[test]
    fn reader_preserves_unicode_newlines_and_rejects_invalid_utf8() {
        let sample = "  café\n日本語\r\n";
        assert_eq!(read_utf8(sample.as_bytes()).unwrap(), sample);
        assert_eq!(read_utf8(&[][..]).unwrap(), "");
        assert!(read_utf8(&[0xff, 0xfe][..]).is_err());
    }

    #[tokio::test]
    async fn resolve_text_joins_positional_and_reads_utf8_files() {
        let token = CancellationToken::new();
        assert_eq!(
            resolve_text(None, vec!["hello".into(), "-".into()], &token)
                .await
                .unwrap(),
            "hello -"
        );

        let temp = tempfile::tempdir().unwrap();
        let valid_path = temp.path().join("sample.txt");
        std::fs::write(&valid_path, "line 1\ncafé\n").unwrap();
        assert_eq!(
            resolve_text(Some(valid_path), vec![], &token)
                .await
                .unwrap(),
            "line 1\ncafé\n"
        );

        let invalid_path = temp.path().join("bad.bin");
        std::fs::write(&invalid_path, [0xff_u8, 0xfe]).unwrap();
        let error = resolve_text(Some(invalid_path), vec![], &token)
            .await
            .unwrap_err();
        assert!(format!("{error:#}").contains("valid UTF-8"));

        let missing_path = temp.path().join("missing.txt");
        let error = resolve_text(Some(missing_path), vec![], &token)
            .await
            .unwrap_err();
        assert!(format!("{error:#}").contains("cannot read input file"));
    }

    #[tokio::test]
    async fn resolve_text_honors_cancellation_before_io() {
        let token = CancellationToken::new();
        token.request_cancel("test cancel");
        let error = resolve_text(None, vec!["hello".into()], &token)
            .await
            .unwrap_err();
        assert!(error.to_string().to_lowercase().contains("cancel"));
    }
}
