use std::process::Command;

#[expect(
    clippy::disallowed_macros,
    reason = "Build-script stdout is Cargo's instruction protocol, not runtime logging"
)]
fn cargo_instruction(instruction: std::fmt::Arguments<'_>) {
    println!("cargo:{instruction}");
}

fn git(args: &[&str]) -> String {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root");
    Command::new("git")
        .current_dir(root)
        .arg("-c")
        .arg(format!("safe.directory={}", root.display()))
        .args(args)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .unwrap_or_else(|| "unknown".to_owned())
}

fn main() -> std::io::Result<()> {
    cargo_instruction(format_args!("rerun-if-changed=../../.git/HEAD"));
    cargo_instruction(format_args!("rerun-if-changed=../../.git/index"));
    cargo_instruction(format_args!("rerun-if-changed=src"));
    cargo_instruction(format_args!(
        "rustc-env=GIT_REVISION={}",
        git(&["rev-parse", "HEAD"])
    ));
    cargo_instruction(format_args!(
        "rustc-env=GIT_BRANCH={}",
        git(&["branch", "--show-current"])
    ));
    let status = git(&["status", "--porcelain"]);
    cargo_instruction(format_args!(
        "rustc-env=GIT_WORKTREE_STATUS={}",
        match status.as_str() {
            "" => "clean",
            "unknown" => "unknown",
            _ => "dirty",
        }
    ));
    cargo_instruction(format_args!("rerun-if-env-changed=SOURCE_DATE_EPOCH"));
    let timestamp = std::env::var("SOURCE_DATE_EPOCH")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |duration| duration.as_secs())
        });
    cargo_instruction(format_args!("rustc-env=BUILD_TIMESTAMP_UNIX={timestamp}"));
    defer_cublas()
}

// Only the explicit CUDA build guarantees a cuBLAS import. The toolkit
// supplies the major version. Leave ordinary builds and SDKs unchanged.
fn defer_cublas() -> std::io::Result<()> {
    cargo_instruction(format_args!("rustc-check-cfg=cfg(delay_cublas)"));
    for key in ["MAKEPAD_CUDA_ROOT", "MAKEPAD_GGML_REQUIRE_CUDA"] {
        cargo_instruction(format_args!("rerun-if-env-changed={key}"));
    }
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc")
        || std::env::var("MAKEPAD_GGML_REQUIRE_CUDA").as_deref() != Ok("1")
    {
        return Ok(());
    }
    let Some(root) = std::env::var_os("MAKEPAD_CUDA_ROOT") else {
        cargo_instruction(format_args!(
            "warning=MAKEPAD_CUDA_ROOT unavailable, using eager cuBLAS linking"
        ));
        return Ok(());
    };
    let header = std::path::PathBuf::from(root).join("include/cublas_api.h");
    cargo_instruction(format_args!("rerun-if-changed={}", header.display()));
    let contents = std::fs::read_to_string(&header).map_err(|error| {
        std::io::Error::new(
            error.kind(),
            format!("Reading {}: {error}", header.display()),
        )
    })?;
    let Some(major) = contents.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        match (fields.next(), fields.next()) {
            (Some("#define"), Some("CUBLAS_VER_MAJOR")) => fields.next()?.parse::<u32>().ok(),
            _ => None,
        }
    }) else {
        cargo_instruction(format_args!(
            "warning=Unknown cuBLAS version, using eager linking"
        ));
        return Ok(());
    };
    let dll = format!("cublas64_{major}.dll");
    cargo_instruction(format_args!("rustc-cfg=delay_cublas"));
    cargo_instruction(format_args!("rustc-env=TEAMY_CUBLAS_DLL={dll}"));
    cargo_instruction(format_args!(
        "rustc-link-arg-bin=teamy-llm=/DELAYLOAD:{dll}"
    ));
    cargo_instruction(format_args!("rustc-link-lib=delayimp"));
    cc::Build::new()
        .cpp(true)
        .file("src/cublas_imports.cpp")
        .compile("teamy_cublas_imports");
    Ok(())
}
