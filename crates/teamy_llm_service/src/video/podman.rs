//! Fixed desktop sandbox. No request field can select the machine, executable,
//! image, driver mounts, entry point, or model directory.
mod container_id;
pub(super) use container_id::ContainerId;

use super::manifest::Manifest;
use eyre::{Result, WrapErr, ensure};
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

pub(super) const MACHINE: &str = "podman-machine-arch-review";
const DRIVER: &str = "/usr/lib/wsl/drivers/";
const LIBRARY: &str = "/usr/lib/wsl/lib";
const PROGRAM: &str = include_str!("../../../../python/onevision_runtime.py");

pub(super) fn hidden(executable: &str) -> Command {
    let mut command = Command::new(executable);
    #[cfg(windows)]
    command.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    command.stdin(Stdio::null()).kill_on_drop(true);
    command
}

pub(super) fn podman() -> Command {
    let mut command = hidden("podman.exe");
    command.args(["--connection", MACHINE]);
    command
}

pub(super) async fn output(cmd: &mut Command, action: &str) -> Result<String> {
    let result = tokio::time::timeout(Duration::from_secs(30), cmd.output())
        .await
        .wrap_err_with(|| format!("timeout during {action}"))?
        .wrap_err_with(|| format!("could not run {action}"))?;
    ensure!(
        result.status.success(),
        "{action} failed ({}): {}",
        result.status,
        String::from_utf8_lossy(&result.stderr).trim()
    );
    Ok(String::from_utf8(result.stdout)
        .wrap_err("invalid command output encoding")?
        .trim()
        .to_owned())
}

async fn driver() -> Result<String> {
    let found = output(
        hidden("wsl.exe").args([
            "--distribution",
            MACHINE,
            "--exec",
            "find",
            "/usr/lib/wsl/drivers",
            "-maxdepth",
            "2",
            "-name",
            "libnvdxgdmal.so.1",
        ]),
        "discover WSL CUDA driver",
    )
    .await?;
    driver_directory(&found)
}

fn driver_directory(found: &str) -> Result<String> {
    let directory = found
        .strip_prefix(DRIVER)
        .and_then(|s| s.strip_suffix("/libnvdxgdmal.so.1"))
        .filter(|s| {
            s.starts_with("nv")
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        })
        .ok_or_else(|| eyre::eyre!("expected one WSL NVIDIA driver directory"))?;
    Ok(format!("{DRIVER}{directory}"))
}

pub(super) async fn check_rootless() -> Result<()> {
    let rootless = output(
        podman().args(["info", "--format", "{{.Host.Security.Rootless}}"]),
        "check rootless Podman",
    )
    .await?;
    ensure!(rootless == "true", "OneVision requires rootless Podman");
    Ok(())
}

fn sandbox(driver: &str, mounts: &[String], image: &str) -> Command {
    let mut cmd = podman();
    // The name is for diagnostics only. Teardown uses only the full ID
    // returned by this invocation, never PID, name or a container listing.
    static SESSION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let sequence = SESSION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    cmd.arg("create").arg(format!(
        "--name=teamy-ov25-{}-{sequence}",
        std::process::id()
    ));
    cmd.args([
        "--rm",
        "--pull=never",
        "--net=none",
        "--http-proxy=false",
        "--no-hosts",
        "--cap-drop=all",
        "--security-opt=no-new-privileges",
        "--user=10001:10001",
        "--read-only",
        "--ipc=private",
        "--pids-limit=128",
        "--workdir=/tmp",
        "--memory=22g",
        "--cpus=3",
        "--tmpfs=/tmp:rw,nosuid,nodev,size=1536m",
        "--tmpfs=/staged:rw,nosuid,nodev,noexec,size=11g,mode=1777",
        "--env=HOME=/tmp",
        "--env=HF_HUB_OFFLINE=1",
        "--env=TRANSFORMERS_OFFLINE=1",
        "--env=HF_HUB_DISABLE_TELEMETRY=1",
        "--env=HF_HUB_DISABLE_PROGRESS_BARS=1",
        "--env=HF_ENABLE_PARALLEL_LOADING=false",
        "--env=OMP_NUM_THREADS=2",
        "--env=MKL_NUM_THREADS=2",
        "--env=TOKENIZERS_PARALLELISM=false",
        "--env=HF_HOME=/tmp/hf",
        "--env=HF_MODULES_CACHE=/tmp/modules",
        "--device=/dev/dxg",
    ]);
    cmd.arg(format!(
        "--env=LD_LIBRARY_PATH={LIBRARY}:{driver}:/usr/local/cuda/lib64"
    ));
    for (base, files) in [
        (
            LIBRARY,
            &[
                "libcuda.so.1",
                "libdxcore.so",
                "libnvidia-ml.so.1",
                "libnvidia-gpucomp.so",
                "nvidia-smi",
            ][..],
        ),
        (
            driver,
            &[
                "libcuda.so.1.1",
                "libnvdxgdmal.so.1",
                "libnvidia-ptxjitcompiler.so.1",
                "nvcubins.bin",
            ][..],
        ),
    ] {
        for file in files {
            cmd.arg(format!("--volume={base}/{file}:{base}/{file}:ro"));
        }
    }
    cmd.args(mounts).args([
        "-i",
        "--entrypoint=/usr/bin/python",
        image,
        "-I",
        "-B",
        "-u",
        "-c",
        PROGRAM,
    ]);
    cmd
}

pub(super) async fn prepare(manifest: &Manifest, cache: &Path) -> Result<Command> {
    let mounts = manifest.mounts(cache)?;
    check_rootless().await?;
    let image = output(
        podman().args([
            "image",
            "inspect",
            "--format",
            "{{.Id}} {{.Digest}}",
            &manifest.image,
        ]),
        "inspect pinned OneVision image",
    )
    .await?;
    ensure!(
        image == format!("{} {}", manifest.image, manifest.digest),
        "OneVision image digest does not match the pinned local runtime"
    );
    let driver = driver().await?;
    super::gpu::admit().await?;
    Ok(sandbox(&driver, &mounts, &manifest.image))
}

// Once create begins, collect the full ID even if the caller has cancelled.
// The caller must then finish or tear down this exact temporary container.
pub(super) async fn create(mut cmd: Command) -> Result<ContainerId> {
    ContainerId::from_create(output(&mut cmd, "create offline OneVision container").await?)
}

pub(super) async fn stop_owned(id: &ContainerId) -> Result<()> {
    // Match --rm even when "start --attach" never reached Running. A
    // concurrent normal exit can already have removed this ID. No volumes.
    output(
        // No state to flush on this error path. The default ten-second
        // stop grace exceeds the existing Vox cancellation drain.
        podman().args(["rm", "--force", "--ignore", "--time=0", id.as_str()]),
        "terminate owned ephemeral OneVision worker",
    )
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuse_ambiguous_or_unexpected_driver_mounts() -> Result<()> {
        let path = "/usr/lib/wsl/drivers/nv_test/libnvdxgdmal.so.1";
        assert_eq!(driver_directory(path)?, "/usr/lib/wsl/drivers/nv_test");
        assert!(driver_directory(&format!("{path}\n{path}")).is_err());
        assert!(driver_directory(&path.replace("nv_test", "nv_test:rw")).is_err());
        assert!(driver_directory(&path.replace("nv_test", "nv_test/..")).is_err());
        Ok(())
    }

    #[test]
    fn pinned_container_has_no_host_network_or_codec_worker() -> Result<()> {
        let lock = Manifest::pinned()?;
        assert!(
            lock.files
                .iter()
                .all(|a| !a.path.contains("codec_video_prep"))
        );
        let cmd = sandbox("/usr/lib/wsl/drivers/nv_test", &[], &lock.image);
        let args = cmd.as_std().get_args().collect::<Vec<_>>();
        for required in [
            "--net=none",
            "--read-only",
            "--pull=never",
            "--cap-drop=all",
            "--security-opt=no-new-privileges",
            "--user=10001:10001",
            "--device=/dev/dxg",
        ] {
            assert!(args.iter().any(|arg| *arg == required));
        }
        assert!(
            args.iter()
                .filter_map(|s| s.to_str())
                .filter(|s| s.starts_with("--volume="))
                .all(|s| s.ends_with(":ro"))
        );
        Ok(())
    }
}
