use super::asset::Asset;
use eyre::{Result, WrapErr, ensure};
use std::path::{Component, Path};

#[derive(facet::Facet)]
pub(super) struct Manifest {
    pub image: String,
    pub tag: String,
    pub digest: String,
    pub model: String,
    pub stream: String,
    pub files: Vec<Asset>,
}

impl Manifest {
    pub fn pinned() -> Result<Self> {
        facet_json::from_str(include_str!("../../../../python/onevision.lock.json"))
            .wrap_err("invalid embedded OneVision release manifest")
    }

    pub fn mounts(&self, cache: &Path) -> Result<Vec<String>> {
        let root = wsl_path(cache)?;
        let mut args = Vec::with_capacity(self.files.len());
        for item in &self.files {
            // Mount exactly the model, stream modules and wheels in this build.
            // The CPU-only native decoder has its own, separate manifest.
            let path = cache.join(&item.path);
            let metadata = path
                .metadata()
                .wrap_err_with(|| format!("missing OneVision asset {}", item.path))?;
            ensure!(
                metadata.is_file() && metadata.len() == item.size,
                "wrong type or length for {}",
                item.path
            );
            ensure!(
                path.canonicalize()?.starts_with(cache),
                "asset escapes the configured cache: {}",
                item.path
            );
            args.push(format!("--volume={root}/{0}:/assets/{0}:ro", item.path));
        }
        Ok(args)
    }
}

fn wsl_path(path: &Path) -> Result<String> {
    use std::fmt::Write;
    ensure!(path.is_absolute(), "expected an absolute local cache path");
    let mut components = path.components();
    let Some(Component::Prefix(prefix)) = components.next() else {
        eyre::bail!("OneVision needs a local Windows drive in WSL");
    };
    use std::path::Prefix;
    let (Prefix::Disk(letter) | Prefix::VerbatimDisk(letter)) = prefix.kind() else {
        eyre::bail!("OneVision does not support network or device paths");
    };
    let mut target = format!("/mnt/{}", char::from(letter.to_ascii_lowercase()));
    for entry in components {
        if let Component::Normal(part) = entry {
            let name = part
                .to_str()
                .ok_or_else(|| eyre::eyre!("cache path must be Unicode"))?;
            ensure!(
                !name.contains([':', '\n', '\r']),
                "invalid Podman mount path"
            );
            write!(target, "/{name}")?;
        }
    }
    Ok(target)
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn only_absolute_local_cache_paths_can_be_mounted() -> Result<()> {
        assert_eq!(
            wsl_path(Path::new(r"\\?\G:\Data Sets\locked"))?,
            "/mnt/g/Data Sets/locked"
        );
        for path in [
            r"\\server\share\cache",
            r"\\.\pipe\input",
            r"relative",
            r"G:relative",
            r"G:\bad:mount",
        ] {
            assert!(wsl_path(Path::new(path)).is_err(), "{path}");
        }
        Ok(())
    }

    #[test]
    fn missing_or_wrong_size_assets_fail_before_podman() -> Result<()> {
        let root = tempfile::tempdir()?;
        let cache = root.path().canonicalize()?;
        let mut lock = Manifest::pinned()?;
        lock.files.truncate(1);
        assert!(lock.mounts(&cache).is_err());
        let target = cache.join(&lock.files[0].path);
        std::fs::create_dir_all(
            target
                .parent()
                .ok_or_else(|| eyre::eyre!("missing parent"))?,
        )?;
        std::fs::write(target, [])?;
        assert!(lock.mounts(&cache).is_err());
        Ok(())
    }
}
