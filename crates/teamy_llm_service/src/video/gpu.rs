use super::podman::{ContainerId, hidden, output, podman};
use eyre::{Result, WrapErr, ensure};
use std::time::Duration;

async fn other_sessions(own: Option<&str>) -> Result<Vec<String>> {
    let ids = output(
        podman().args(["ps", "--quiet", "--no-trunc"]),
        "check Podman GPU sessions",
    )
    .await?;
    Ok(ids
        .lines()
        .filter(|line| Some(*line) != own)
        .map(str::to_owned)
        .collect())
}

async fn inspect_sessions(own: Option<&str>) -> Result<()> {
    let mut others = other_sessions(own).await?;
    // A CPU-only worker can exit between ps and inspect. Retry once against
    // a changed inventory, without treating a persistent failure as idle.
    for attempt in 0..=1 {
        if others.is_empty() {
            return Ok(());
        }
        let devices = output(
            podman()
                .args([
                    "inspect",
                    "--format",
                    "{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}",
                ])
                .args(&others),
            "check WSL accelerator assignments",
        )
        .await;
        let devices = match devices {
            Err(error) if attempt == 0 => {
                let next = other_sessions(own).await?;
                if next == others {
                    return Err(error);
                }
                others = next;
                continue;
            }
            result => result?,
        };
        ensure!(
            !devices.contains("/dev/dxg") && !devices.contains("nvidia"),
            "another container has GPU access"
        );
        return Ok(());
    }
    eyre::bail!("could not verify WSL accelerator assignments")
}

// --query-compute-apps reports ordinary Windows graphics clients on WDDM.
// The XML process type distinguishes dedicated compute from C+G and G.
// WSL GPU assignments are checked separately because they can be invisible here.
fn inspect_report(report: &str, before: bool) -> Result<()> {
    use xml::reader::{EventReader, XmlEvent};
    let (mut free, mut total, mut busy) = (None, None, None);
    let (mut processes, mut classified, mut listed) = (false, 0usize, 0usize);
    let mut path = Vec::new();
    let mut value = String::new();
    for item in EventReader::from_str(report) {
        match item.wrap_err("reading NVIDIA device telemetry")? {
            XmlEvent::StartElement { name, .. } => {
                match name.local_name.as_str() {
                    "processes" => processes = true,
                    "process_info" => listed += 1,
                    _ => {}
                }
                path.push(name.local_name);
                value.clear();
            }
            XmlEvent::Characters(part) | XmlEvent::CData(part) => value.push_str(&part),
            XmlEvent::EndElement { .. } => {
                if let [.., parent, key] = path.as_slice() {
                    let number = || -> Result<u64> {
                        value
                            .split_whitespace()
                            .next()
                            .ok_or_else(|| eyre::eyre!("missing GPU {key}"))?
                            .parse()
                            .wrap_err_with(|| format!("reading GPU {key}"))
                    };
                    match (parent.as_str(), key.as_str()) {
                        ("fb_memory_usage", "total") => total = Some(number()?),
                        ("fb_memory_usage", "free") => free = Some(number()?),
                        ("utilization", "gpu_util") => busy = Some(number()?),
                        ("process_info", "type") => {
                            ensure!(
                                matches!(value.trim(), "G" | "C+G"),
                                "another compute session or unknown GPU process type"
                            );
                            classified += 1;
                        }
                        (_, "processes") if !value.trim().is_empty() => {
                            eyre::bail!("unknown GPU process listing")
                        }
                        _ => {}
                    }
                }
                value.clear();
                path.pop();
            }
            _ => {}
        }
    }
    ensure!(
        processes && classified == listed,
        "incomplete GPU process classification"
    );
    let (Some(free), Some(total), Some(busy)) = (free, total, busy) else {
        eyre::bail!("incomplete NVIDIA memory or utilization report")
    };
    // Torch uses at most 70% of the GPU. Keep 4 GiB for the desktop.
    if before {
        ensure!(
            busy <= 25 && free >= total * 7 / 10 + 4096,
            "GPU busy or insufficient headroom ({free} MiB free, {busy}% busy)"
        );
    } else {
        ensure!(free >= 4096, "GPU reserve below 4096 MiB");
    }
    Ok(())
}

async fn inspect_gpu(before: bool) -> Result<()> {
    let report = output(
        hidden("nvidia-smi.exe").args(["-q", "-x", "-i", "0"]),
        "query GPU 0",
    )
    .await?;
    inspect_report(&report, before)
}

fn available_mib(meminfo: &str) -> Result<u64> {
    let available = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|value| value.trim().strip_suffix(" kB"))
        .ok_or_else(|| eyre::eyre!("missing WSL MemAvailable in kB"))?
        .trim()
        .parse::<u64>()
        .wrap_err("invalid WSL memory value")?;
    Ok(available / 1024)
}

pub(super) async fn admit() -> Result<()> {
    inspect_sessions(None).await?;
    let free = output(
        hidden("wsl.exe").args([
            "--distribution",
            super::podman::MACHINE,
            "--exec",
            "cat",
            "/proc/meminfo",
        ]),
        "inspect WSL memory",
    )
    .await?;
    let available = available_mib(&free)?;
    ensure!(
        available >= 14 * 1024,
        "need 14 GiB available for the verified staging copy and model loader, have {available} MiB"
    );
    inspect_gpu(true).await
}

pub(super) async fn monitor(id: &ContainerId) -> Result<()> {
    loop {
        tokio::time::sleep(Duration::from_secs(2)).await;
        inspect_gpu(false).await?;
        inspect_sessions(Some(id.as_str())).await?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admission_requires_available_memory_with_known_units() -> Result<()> {
        assert_eq!(
            available_mib("MemFree: 9 kB\nMemAvailable:    14336 kB\n")?,
            14
        );
        assert!(available_mib("MemFree: 12345678 kB").is_err());
        assert!(available_mib("MemAvailable: 12345678 MB").is_err());
        Ok(())
    }

    #[test]
    fn desktop_graphics_are_allowed_but_compute_and_uncertain_reports_are_blocked() {
        let desktop = r#"<!DOCTYPE nvidia_smi_log SYSTEM "nvsmi_device_v13.dtd">
            <nvidia_smi_log><gpu><fb_memory_usage><total>24564 MiB</total><free>22886 MiB</free></fb_memory_usage>
            <utilization><gpu_util>0 %</gpu_util></utilization>
            <processes><process_info><type>C+G</type></process_info></processes></gpu></nvidia_smi_log>"#;
        assert!(inspect_report(desktop, true).is_ok());
        assert!(inspect_report(&desktop.replace("C+G", "C<![CDATA[+G]]>"), true).is_ok());
        assert!(
            inspect_report(
                &desktop.replace("<process_info><type>C+G</type></process_info>", "N/A"),
                true
            )
            .is_err()
        );
        assert!(inspect_report(&desktop.replace("C+G", "C"), true).is_err());
        assert!(inspect_report(&desktop.replace("<type>C+G</type>", ""), true).is_err());
        assert!(inspect_report(&desktop.replace("22886", "4000"), false).is_err());
        assert!(inspect_report(&desktop.replace("0 %", "89 %"), true).is_err());
        assert!(inspect_report(&desktop.replace("0 %", "89 %"), false).is_ok());
    }
}
