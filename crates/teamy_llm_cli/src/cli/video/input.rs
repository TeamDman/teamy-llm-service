use super::VideoCli;
use base64::{Engine, engine::general_purpose::STANDARD};
use eyre::{Result, WrapErr, ensure, eyre};
use std::io::{self, BufRead, Read};
use std::path::Path;
use teamy_llm_service::video::{ObservationTime, VideoClip, VideoConfig, VideoFrame, VideoInput};
use tokio::sync::mpsc;

pub(super) type Inputs = mpsc::Receiver<Result<VideoInput>>;

fn media(path: &Path) -> Result<String> {
    #[cfg(windows)]
    if let Some(std::path::Component::Prefix(prefix)) = path.components().next() {
        use std::path::Prefix;
        ensure!(
            matches!(prefix.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_)),
            "expected a local media file"
        );
    }
    let file = std::fs::File::open(path).wrap_err_with(|| format!("opening {}", path.display()))?;
    ensure!(file.metadata()?.is_file(), "media must be a regular file");
    let mut bytes = Vec::new();
    file.take(VideoInput::MEDIA_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= VideoInput::MEDIA_BYTES,
        "input exceeds 8 MiB of inline media"
    );
    Ok(STANDARD.encode(bytes))
}

fn frame(value: &str, question: Option<String>) -> Result<VideoInput> {
    let (ms, path) = value
        .split_once('=')
        .ok_or_else(|| eyre!("expected --frame MILLISECONDS=PATH"))?;
    Ok(VideoInput::Frame(VideoFrame {
        at_ms: ObservationTime(ms.parse().wrap_err("invalid --frame timestamp")?),
        image: media(Path::new(path))?,
        question,
    }))
}

fn send_lines(
    mut reader: impl BufRead,
    sink: &mpsc::Sender<Result<VideoInput>>,
    config: VideoConfig,
) -> Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        let read = reader
            .by_ref()
            .take(VideoInput::RECORD_BYTES as u64 + 1)
            .read_line(&mut line)?;
        if read == 0 {
            return Ok(());
        }
        ensure!(
            read <= VideoInput::RECORD_BYTES,
            "video input exceeds the Vox payload budget"
        );
        let input =
            facet_json::from_str::<VideoInput>(&line).wrap_err("invalid VideoInput JSON")?;
        input.validate(config)?;
        if sink.blocking_send(Ok(input)).is_err() {
            return Ok(());
        }
    }
}

// A dedicated CLI reader can block on a pipe without pinning a Tokio worker
// or preventing runtime shutdown on Ctrl+C. Capacity returns as inputs drain.
pub(super) fn read(mut options: VideoCli, config: VideoConfig) -> Result<Inputs> {
    let (tx, rx) = mpsc::channel(2);
    if let Some(path) = options.clip {
        let clip = VideoInput::Clip(VideoClip {
            at_ms: ObservationTime(
                options
                    .start_ms
                    .ok_or_else(|| eyre!("--clip requires --start-ms"))?,
            ),
            mp4: media(&path)?,
            every_ms: options.every_ms.unwrap_or(500),
            phase_ms: options.phase_ms.unwrap_or(0),
            question: options.question,
        });
        clip.validate(config)?;
        tx.try_send(Ok(clip))
            .map_err(|error| eyre!("cannot queue clip: {error}"))?;
        return Ok(rx);
    }
    let mut frames = options.frame.into_iter();
    if let Some(path) = frames.next() {
        let first = frame(
            &path,
            if frames.len() == 0 {
                options.question.take()
            } else {
                None
            },
        )?;
        first.validate(config)?;
        tx.try_send(Ok(first))
            .map_err(|error| eyre!("cannot queue frame: {error}"))?;
        if frames.len() == 0 {
            return Ok(rx);
        }
    }
    std::thread::Builder::new()
        .name("video-input".into())
        .spawn(move || {
            let result = if options.stream {
                send_lines(io::stdin().lock(), &tx, config)
            } else {
                let mut result = Ok(());
                while let Some(path) = frames.next() {
                    let question = if frames.len() == 0 {
                        options.question.take()
                    } else {
                        None
                    };
                    let item = frame(&path, question).and_then(|value| {
                        value.validate(config)?;
                        Ok(value)
                    });
                    match item {
                        Ok(value) => {
                            if tx.blocking_send(Ok(value)).is_err() {
                                return;
                            }
                        }
                        Err(error) => {
                            result = Err(error);
                            break;
                        }
                    }
                }
                result
            };
            if let Err(error) = result
                && tx.blocking_send(Err(error)).is_err()
            {
                tracing::debug!("video reader disconnected during shutdown");
            }
        })
        .wrap_err("starting video input reader")?;
    Ok(rx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_raw_paths_unknown_keys_and_bad_json_before_delivery() {
        for record in [
            r#"{"frame":{"at_ms":0,"image":"file:///not-data"}}"#,
            r#"{"question":{"at_ms":1,"text":"a","url":"https://example.invalid"}}"#,
            r#"{"clip":{"mp4":"bad"}}"#,
            r#"{"cancel":{"response":0}}"#,
            r#"{"frame":{"image":"a"}}"#,
            "{",
        ] {
            let (tx, mut rx) = mpsc::channel(1);
            assert!(send_lines(record.as_bytes(), &tx, VideoConfig::default()).is_err());
            assert!(rx.try_recv().is_err());
        }
    }

    #[test]
    fn piped_questions_and_cancel_reach_the_same_typed_boundary() -> Result<()> {
        let (tx, mut rx) = mpsc::channel(3);
        let input = b"{\"question\":{\"at_ms\":12,\"text\":\"what?\"}}\r\n{\"cancel\":{\"response\":1}}\n\"reset\"\n";
        send_lines(input.as_slice(), &tx, VideoConfig::default())?;
        assert!(matches!(rx.try_recv()??, VideoInput::Question(_)));
        assert!(matches!(rx.try_recv()??, VideoInput::Cancel(_)));
        assert!(matches!(rx.try_recv()??, VideoInput::Reset));
        Ok(())
    }
}
