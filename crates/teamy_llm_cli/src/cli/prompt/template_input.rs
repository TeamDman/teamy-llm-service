//! Explicit template input, then bounded image acquisition. Preview never opens images.
use std::path::{Path, PathBuf};

use eyre::{Result, WrapErr, ensure};
use teamy_cancellation::CancellationToken;
use teamy_llm_core::{GenerateContent, GenerateContentPart, generation_content::*};
use teamy_llm_prompt::{PromptPart, RenderedPrompt};
use tokio::io::AsyncReadExt;

pub(super) fn validate_inputs(
    plain: &[String],
    inline: Option<&str>,
    file: Option<&str>,
    variables: &[String],
    preview: bool,
) -> Result<()> {
    let inputs = usize::from(!plain.is_empty())
        + usize::from(inline.is_some())
        + usize::from(file.is_some());
    ensure!(
        inputs == 1,
        "Choose exactly one prompt input: positional text, --template, or --template-file (use - for stdin)"
    );
    ensure!(
        inline.is_some() || file.is_some() || (variables.is_empty() && !preview),
        "--var and --render-only require --template or --template-file"
    );
    Ok(())
}

pub(super) fn variables(values: &[String]) -> Result<Vec<(String, String)>> {
    values
        .iter()
        .map(|value| {
            let (name, text) = value
                .split_once('=')
                .ok_or_else(|| eyre::eyre!("--var requires name=value"))?;
            Ok((name.to_owned(), text.to_owned()))
        })
        .collect()
}

pub(super) async fn read_bounded(
    path: &Path,
    limit: usize,
    cancellation: &CancellationToken,
) -> Result<Vec<u8>> {
    crate::bail_if_cancelled(cancellation)?;
    let operation = async {
        let file = tokio::fs::File::open(path)
            .await
            .wrap_err("Cannot open prompt input file")?;
        ensure!(
            file.metadata().await?.is_file(),
            "Prompt input must be a regular file"
        );
        let mut bytes = Vec::new();
        file.take((limit + 1) as u64)
            .read_to_end(&mut bytes)
            .await
            .wrap_err("Cannot read prompt input file")?;
        ensure!(
            bytes.len() <= limit,
            "Prompt input file exceeds the {limit}-byte limit"
        );
        Ok(bytes)
    };
    tokio::select! {
        result = operation => result,
        _ = super::streaming::wait_cancelled(cancellation) => {
            crate::bail_if_cancelled(cancellation)?;
            unreachable!("Cancellation waiter completed without cancellation")
        }
    }
}

pub(crate) async fn render(
    inline: Option<String>,
    file: Option<String>,
    values: &[String],
    cancellation: &CancellationToken,
) -> Result<RenderedPrompt> {
    let variables = variables(values)?;
    let source = match (inline, file) {
        (Some(source), None) => source,
        (None, Some(file)) if file == "-" => {
            super::prompt_input::resolve_prompt(vec!["-".into()], cancellation).await?
        }
        (None, Some(file)) => String::from_utf8(
            read_bounded(
                Path::new(&file),
                teamy_llm_prompt::MAX_TEMPLATE_BYTES,
                cancellation,
            )
            .await?,
        )
        .wrap_err("Template file must be UTF-8")?,
        _ => {
            eyre::bail!("Choose exactly one template source");
        }
    };
    crate::bail_if_cancelled(cancellation)?;
    let rendered = {
        let _span =
            tracing::debug_span!("llm_template_render", template_bytes = source.len()).entered();
        teamy_llm_prompt::render_template(&source, &variables)?
    };
    crate::bail_if_cancelled(cancellation)?;
    Ok(rendered)
}

pub(crate) async fn acquire(
    rendered: RenderedPrompt,
    base_dir: &Path,
    cancellation: &CancellationToken,
) -> Result<GenerateContent> {
    // Rendering is already complete. Resolve relative paths against the captured
    // invocation directory, including when the template came from another folder.
    let mut parts = Vec::with_capacity(rendered.parts.len());
    let mut total_bytes = 0usize;
    for part in rendered.parts {
        crate::bail_if_cancelled(cancellation)?;
        parts.push(match part {
            PromptPart::Text { text } => GenerateContentPart::Text { text },
            PromptPart::Image { path } => {
                let path = resolve_image_path(base_dir, &path)?;
                let data = read_bounded(&path, MAX_GENERATION_IMAGE_BYTES, cancellation).await?;
                total_bytes += data.len();
                ensure!(
                    total_bytes <= MAX_GENERATION_TOTAL_IMAGE_BYTES,
                    "Image inputs exceed the 16 MiB total limit"
                );
                GenerateContentPart::Image { data }
            }
        });
    }
    let content = GenerateContent { version: 1, parts };
    content.validate().map_err(|message| eyre::eyre!(message))?;
    Ok(content)
}

fn resolve_image_path(base_dir: &Path, value: &str) -> Result<PathBuf> {
    ensure!(
        !value.is_empty() && !value.contains('\0'),
        "Image path must be a nonempty local path"
    );
    let path = Path::new(value);
    #[cfg(windows)]
    ensure!(
        !value.starts_with("\\\\")
            && !value.starts_with("//")
            && ((!path.has_root()
                && !matches!(
                    path.components().next(),
                    Some(std::path::Component::Prefix(_))
                ))
                || path.is_absolute()),
        "Image paths must be local absolute paths or paths relative to the invocation directory"
    );
    Ok(if path.is_absolute() {
        path.to_path_buf()
    } else {
        base_dir.join(path)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sources_are_exclusive_and_variables_are_literal() {
        assert!(validate_inputs(&["-".into()], Some("x"), None, &[], false).is_err());
        assert!(validate_inputs(&[], None, None, &[], false).is_err());
        assert!(validate_inputs(&[], None, Some("-"), &[], true).is_ok());
        assert!(validate_inputs(&["text".into()], None, None, &[], true).is_err());
        assert_eq!(
            variables(&["x=a=b".into()]).unwrap(),
            vec![("x".into(), "a=b".into())]
        );
        assert!(variables(&["bad".into()]).is_err());
    }
    #[test]
    #[cfg(windows)]
    fn drive_relative_and_network_paths_are_rejected() {
        let base = Path::new("G:/synthetic-root");
        assert!(resolve_image_path(base, "C:other.png").is_err());
        assert!(resolve_image_path(base, r"\\server\share\image.png").is_err());
        assert!(resolve_image_path(base, r"\image.png").is_err());
        assert_eq!(
            resolve_image_path(base, "image.png").unwrap(),
            base.join("image.png")
        );
        assert_eq!(
            resolve_image_path(base, "D:/image.png").unwrap(),
            PathBuf::from("D:/image.png")
        );
    }
    #[tokio::test]
    async fn preview_retains_missing_paths_and_variable_tags_remain_text() {
        let result = render(
            Some("{{ text }}{% image \"missing image.png\" %}".into()),
            None,
            &["text={% image \"other.png\" %}".into()],
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert!(!result.images_inspected);
        assert_eq!(
            result.parts,
            vec![
                PromptPart::Text {
                    text: "{% image \"other.png\" %}".into()
                },
                PromptPart::Image {
                    path: "missing image.png".into()
                }
            ]
        );
    }
}
