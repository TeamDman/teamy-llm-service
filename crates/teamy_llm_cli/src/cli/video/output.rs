use crate::cli::output::OutputFormat;
use eyre::{Result, ensure};
use std::collections::BTreeSet;
use std::io::{self, Write};
use teamy_llm_service::video::{ResponseId, VideoControl, VideoEvent};

pub(super) struct Output {
    json: bool,
    active: Option<ResponseId>,
    streamed: BTreeSet<ResponseId>,
    finished: bool,
}

impl Output {
    pub fn new(requested: Option<OutputFormat>) -> Result<Self> {
        let format = OutputFormat::resolved(requested);
        ensure!(
            matches!(format, OutputFormat::Text | OutputFormat::Json),
            "video supports text or JSON event streams"
        );
        Ok(Self {
            json: format == OutputFormat::Json,
            active: None,
            streamed: BTreeSet::new(),
            finished: false,
        })
    }

    pub fn event(&mut self, event: VideoEvent) -> Result<()> {
        self.write(&mut io::stdout().lock(), event)
    }

    fn break_line(&mut self, out: &mut impl Write) -> io::Result<()> {
        if self.active.take().is_some() {
            writeln!(out)?;
        }
        Ok(())
    }

    fn write(&mut self, out: &mut impl Write, event: VideoEvent) -> Result<()> {
        ensure!(!self.finished, "event followed video completion");
        self.finished = matches!(event, VideoEvent::Finished { .. });
        if self.json {
            writeln!(out, "{}", facet_json::to_string(&event)?)?;
        } else {
            match event {
                VideoEvent::Ready { load_us, .. } => {
                    writeln!(out, "OneVision ready in {:.1} s", load_us as f64 / 1e6)?;
                }
                VideoEvent::Delta { response, text } => {
                    if self.active != Some(response) {
                        self.break_line(out)?;
                        write!(out, "[{}] ", response.0)?;
                        self.active = Some(response);
                    }
                    self.streamed.insert(response);
                    write!(out, "{text}")?;
                }
                VideoEvent::Answer {
                    response,
                    text,
                    truncated,
                    ..
                } => {
                    let streamed = self.streamed.remove(&response);
                    if self.active == Some(response) || !streamed || truncated {
                        self.break_line(out)?;
                    }
                    if !streamed {
                        writeln!(out, "[{}] {text}", response.0)?;
                    }
                    if truncated {
                        writeln!(out, "[{}] answer reached token budget", response.0)?;
                    }
                }
                VideoEvent::Observed {
                    at_ms,
                    control: VideoControl::Silence,
                    ..
                } => {
                    self.break_line(out)?;
                    writeln!(out, "{} ms  silent", at_ms.0)?;
                }
                VideoEvent::Cancelled { response, reason } => {
                    self.streamed.remove(&response);
                    self.break_line(out)?;
                    writeln!(out, "[{}] cancelled ({reason})", response.0)?;
                }
                VideoEvent::CancelResult {
                    response,
                    accepted: false,
                } => {
                    self.break_line(out)?;
                    writeln!(out, "[{}] response no longer active", response.0)?;
                }
                VideoEvent::Compacted { frames, .. } => {
                    self.break_line(out)?;
                    writeln!(out, "Retained {frames} visual frames")?;
                }
                VideoEvent::Reset { .. } => {
                    self.break_line(out)?;
                    writeln!(out, "Context cleared")?;
                }
                VideoEvent::Rejected { .. } | VideoEvent::Failed { .. } => self.break_line(out)?,
                _ => {}
            }
        }
        out.flush()?;
        Ok(())
    }

    pub fn complete(self) -> Result<()> {
        ensure!(self.finished, "video channel ended before its final event");
        ensure!(
            self.streamed.is_empty(),
            "video answer ended without a terminal event"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_replies_print_each_answer_once_and_break_status_lines() -> Result<()> {
        let mut result = Vec::new();
        let mut output = Output::new(Some(OutputFormat::Text))?;
        output.write(
            &mut result,
            VideoEvent::Delta {
                response: ResponseId(2),
                text: "blue".into(),
            },
        )?;
        output.write(
            &mut result,
            VideoEvent::CancelResult {
                response: ResponseId(1),
                accepted: false,
            },
        )?;
        for (id, value) in [(2, "blue"), (3, "green")] {
            output.write(
                &mut result,
                VideoEvent::Answer {
                    response: ResponseId(id),
                    text: value.into(),
                    output_tokens: 1,
                    decode_us: 0,
                    truncated: false,
                },
            )?;
        }
        output.write(
            &mut result,
            VideoEvent::Finished {
                peak_mib: 1,
                reserved_mib: 1,
            },
        )?;
        output.complete()?;
        assert_eq!(
            result,
            b"[2] blue\n[1] response no longer active\n[3] green\n"
        );
        Ok(())
    }

    #[test]
    fn truncated_transport_is_not_success() -> Result<()> {
        assert!(Output::new(Some(OutputFormat::Json))?.complete().is_err());
        Ok(())
    }
}
