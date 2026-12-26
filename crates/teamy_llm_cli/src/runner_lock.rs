//! One cooperative local runner per user, independent of provider and endpoint.
//! Keep the empty namespace file: ownership is the OS lock, never file existence.
use std::fs::{File, OpenOptions, TryLockError};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, facet::Facet)]
#[repr(u8)]
pub(crate) enum RunnerLockError {
    Busy,
    Unavailable,
}
impl RunnerLockError {
    pub(crate) fn message(self) -> &'static str {
        match self {
            Self::Busy => {
                "[runner-busy] Another local teamy-llm runner owns execution; wait for it to exit. For parallel requests, use --daemon with an already running daemon; --daemon does not start one"
            }
            Self::Unavailable => {
                "[runner-lock-unavailable] Cannot establish local runner safety; check access to the user local data directory and filesystem locking support"
            }
        }
    }
}
impl std::fmt::Display for RunnerLockError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.message())
    }
}
impl std::error::Error for RunnerLockError {}

/// The handle remains owned until command/worker teardown, including errors.
pub(crate) struct RunnerLock {
    _file: File,
}
impl RunnerLock {
    pub(crate) fn acquire() -> Result<Self, RunnerLockError> {
        let dirs = directories_next::BaseDirs::new().ok_or(RunnerLockError::Unavailable)?;
        Self::acquire_at(
            &dirs
                .data_local_dir()
                .join("teamy-llm-service")
                .join("runner.lock"),
        )
    }

    /// CUDA pools may outlive Rust model values. Keep ownership through the
    /// binary's final error/output handling and OS process teardown. Rust statics
    /// are not dropped at exit; the OS closes the handle on normal exit or crash.
    pub(crate) fn retain_until_process_exit(self) {
        static OWNER: std::sync::OnceLock<RunnerLock> = std::sync::OnceLock::new();
        let _ = OWNER.set(self);
    }
    fn acquire_at(path: &Path) -> Result<Self, RunnerLockError> {
        let parent = path.parent().ok_or(RunnerLockError::Unavailable)?;
        std::fs::create_dir_all(parent).map_err(|_| RunnerLockError::Unavailable)?;
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        // Prevent replacement of the namespace while a Windows runner owns it.
        // READ | WRITE sharing permits competing opens; deliberately omit DELETE.
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(3);
        }
        let file = options
            .open(path)
            .map_err(|_| RunnerLockError::Unavailable)?;
        match file.try_lock() {
            Ok(()) => Ok(Self { _file: file }),
            Err(TryLockError::WouldBlock) => Err(RunnerLockError::Busy),
            Err(TryLockError::Error(_)) => Err(RunnerLockError::Unavailable),
        }
    }
}

pub(crate) fn command_owns_execution(command: &crate::cli::Command) -> eyre::Result<bool> {
    use crate::cli::{Command, model::ModelCommand};
    Ok(match command {
        Command::Serve(_) => true,
        Command::Video(args) => args.endpoint()?.is_none(),
        Command::Prompt(args) => !args.render_only && args.execution.endpoint()?.is_none(),
        Command::Decide(args) => args.command.is_none() && args.execution.endpoint()?.is_none(),
        Command::Doctor(args) => args.command.is_some(),
        Command::Model(args) => matches!(args.command, ModelCommand::Prepare(_)),
        // Interactive parents only own terminal/transport; their local child locks.
        // Tokens runs offline CPU-only tokenization without touching GPU runtimes.
        Command::Interactive(_) | Command::Status(_) | Command::Stop(_) | Command::Tokens(_) => {
            false
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::process::{Command, Stdio};

    #[test]
    fn child_probe() {
        let Some(path) = std::env::var_os("TEAMY_LOCK_TEST_PATH") else {
            return;
        };
        let route = std::env::var("TEAMY_LOCK_TEST_ROUTE").unwrap_or_else(|_| "serve".into());
        let cli = crate::cli::parse([route.as_str()])
            .into_result()
            .unwrap()
            .value;
        assert!(command_owns_execution(&cli.command).unwrap());
        match RunnerLock::acquire_at(Path::new(&path)) {
            Ok(guard) => {
                guard.retain_until_process_exit();
                writeln!(std::io::stdout(), "LOCK_OWNED").unwrap();
                std::io::stdout().flush().unwrap();
                let mut byte = [0];
                std::io::stdin().read_exact(&mut byte).unwrap();
                if byte[0] == b'a' {
                    std::process::abort();
                }
            }
            Err(error) => writeln!(std::io::stdout(), "{}", error.message()).unwrap(),
        }
    }

    #[test]
    fn child_contention_and_exit_release_use_os_ownership() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("runner.lock");
        let spawn = |route: &str| {
            Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "runner_lock::tests::child_probe", "--nocapture"])
                .env("TEAMY_LOCK_TEST_PATH", &path)
                .env("TEAMY_LOCK_TEST_ROUTE", route)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .unwrap()
        };
        for finish in [b'q', b'a'] {
            let winner_route = if finish == b'q' { "serve" } else { "decide" };
            let loser_route = if finish == b'q' { "decide" } else { "serve" };
            let mut winner = spawn(winner_route);
            let mut reader = BufReader::new(winner.stdout.take().unwrap());
            let mut line = String::new();
            loop {
                assert!(reader.read_line(&mut line).unwrap() > 0);
                if line.contains("LOCK_OWNED") {
                    break;
                }
                line.clear();
            }
            for _ in 0..4 {
                let loser = spawn(loser_route).wait_with_output().unwrap();
                assert!(String::from_utf8_lossy(&loser.stdout).contains("[runner-busy]"));
            }
            #[cfg(windows)]
            assert!(std::fs::remove_file(&path).is_err());
            winner.stdin.take().unwrap().write_all(&[finish]).unwrap();
            let status = winner.wait().unwrap();
            assert_eq!(status.success(), finish == b'q');
            assert!(path.exists());
            drop(RunnerLock::acquire_at(&path).unwrap());
        }
    }

    #[test]
    fn every_cli_execution_route_has_explicit_ownership() {
        let cases: &[(&[&str], bool)] = &[
            (&["serve"], true),
            (
                &["serve", "--address", r"local://\\.\pipe\other-runner"],
                true,
            ),
            (&["prompt", "text"], true),
            (&["prompt", "--no-daemon", "text"], true),
            (&["prompt", "--render-only", "text"], false),
            (&["prompt", "--daemon", "--", "text"], false),
            (&["decide", "--provider", "native"], true),
            (&["decide", "--provider", "onnx", "--device", "cpu"], true),
            (&["decide", "--provider", "qwen"], true),
            (&["decide", "--daemon"], false),
            (&["decide", "model", "list"], false),
            (&["doctor"], false),
            (&["doctor", "benchmark"], true),
            (&["model", "prepare"], true),
            (&["model", "list"], false),
            (&["model", "show"], false),
            (&["model", "default", "show"], false),
            (&["interactive"], false),
            (&["interactive", "--daemon"], false),
            (&["status"], false),
            (&["stop"], false),
            (&["tokens", "hello"], false),
            (&["tokens", "--file", "sample.txt"], false),
        ];
        for (args, expected) in cases {
            let cli = crate::cli::parse(args.iter().copied())
                .into_result()
                .unwrap()
                .value;
            assert_eq!(
                command_owns_execution(&cli.command).unwrap(),
                *expected,
                "{args:?}"
            );
        }
    }

    #[test]
    fn unavailable_is_redacted_and_fail_closed() {
        let temp = tempfile::tempdir().unwrap();
        let secret = temp.path().join("FAKE_PATH_SECRET");
        std::fs::write(&secret, "FAKE_ENV_SECRET").unwrap();
        let error = RunnerLock::acquire_at(&secret.join("runner.lock"))
            .err()
            .unwrap();
        assert_eq!(error, RunnerLockError::Unavailable);
        assert!(!error.to_string().contains("SECRET"));
    }
}
