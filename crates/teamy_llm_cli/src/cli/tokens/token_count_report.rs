use eyre::Result;
use facet::Facet;
use std::io::Write;
use teamy_llm_service::TokenCountResult;

/// Versioned offline token-count report supporting both structured and human text output.
#[derive(Clone, Debug, PartialEq, Facet)]
pub struct TokenCountReport {
    pub version: u32,
    pub model_id: String,
    pub tokenizer_path: String,
    pub add_special_tokens: bool,
    pub token_count: usize,
    pub char_count: usize,
    pub byte_count: usize,
    pub line_count: usize,
    pub elapsed_ms: f64,
}

impl TokenCountReport {
    #[must_use]
    pub fn from_service_result(result: TokenCountResult, elapsed_ms: f64) -> Self {
        Self {
            version: 1,
            model_id: result.model_id,
            tokenizer_path: result.tokenizer_path,
            add_special_tokens: result.add_special_tokens,
            token_count: result.token_count,
            char_count: result.char_count,
            byte_count: result.byte_count,
            line_count: result.line_count,
            elapsed_ms,
        }
    }

    /// Write a concise human-readable summary into a caller-supplied writer.
    pub fn write_text(&self, writer: &mut (impl Write + ?Sized)) -> Result<()> {
        let token_word = plural(self.token_count, "token", "tokens");
        let char_word = plural(self.char_count, "char", "chars");
        let byte_word = plural(self.byte_count, "byte", "bytes");
        let line_word = plural(self.line_count, "line", "lines");
        let special = if self.add_special_tokens {
            "included"
        } else {
            "excluded"
        };
        writeln!(writer, "{} {token_word}", self.token_count)?;
        writeln!(
            writer,
            "  model:     {}",
            sanitize_terminal_text(&self.model_id)
        )?;
        writeln!(
            writer,
            "  tokenizer: {}",
            sanitize_terminal_text(&self.tokenizer_path)
        )?;
        writeln!(writer, "  special:   {special}")?;
        writeln!(
            writer,
            "  input:     {} {char_word}, {} {byte_word}, {} {line_word}",
            self.char_count, self.byte_count, self.line_count
        )?;
        writeln!(writer, "  elapsed:   {:.2} ms", self.elapsed_ms)?;
        writer.flush()?;
        Ok(())
    }
}

fn plural<'a>(count: usize, singular: &'a str, plural: &'a str) -> &'a str {
    if count == 1 { singular } else { plural }
}

/// Escape terminal control characters while keeping ordinary path separators intact.
fn sanitize_terminal_text(value: &str) -> String {
    use std::fmt::Write as _;

    let mut sanitized = String::with_capacity(value.len());
    for ch in value.chars() {
        if ch.is_control() {
            write!(sanitized, "\\u{{{:x}}}", u32::from(ch)).expect("string write");
        } else {
            sanitized.push(ch);
        }
    }
    sanitized
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    fn sample_report() -> TokenCountReport {
        TokenCountReport {
            version: 1,
            model_id: "qwopus-3.5-9b-coder-q4-k-m".into(),
            tokenizer_path: r"C:\models\qwopus\tokenizer.json".into(),
            add_special_tokens: true,
            token_count: 3,
            char_count: 11,
            byte_count: 12,
            line_count: 2,
            elapsed_ms: 1.25,
        }
    }

    #[test]
    fn text_summary_highlights_tokens_and_preserves_windows_paths() {
        let report = sample_report();
        let mut bytes = Vec::new();
        report.write_text(&mut bytes).unwrap();
        let rendered = String::from_utf8(bytes).unwrap();
        assert!(rendered.starts_with("3 tokens\n"), "{rendered}");
        assert!(rendered.contains("model:     qwopus-3.5-9b-coder-q4-k-m"));
        assert!(rendered.contains(r"tokenizer: C:\models\qwopus\tokenizer.json"));
        assert!(rendered.contains("special:   included"));
        assert!(rendered.contains("input:     11 chars, 12 bytes, 2 lines"));
        assert!(rendered.contains("elapsed:   1.25 ms"));
    }

    #[test]
    fn text_summary_uses_singular_units_and_escapes_control_characters() {
        let mut report = sample_report();
        report.token_count = 1;
        report.char_count = 1;
        report.byte_count = 1;
        report.line_count = 1;
        report.add_special_tokens = false;
        report.model_id = "bad\x1b[31mmodel\n".into();
        let mut bytes = Vec::new();
        report.write_text(&mut bytes).unwrap();
        let rendered = String::from_utf8(bytes).unwrap();
        assert!(rendered.starts_with("1 token\n"), "{rendered}");
        assert!(rendered.contains("special:   excluded"));
        assert!(rendered.contains("input:     1 char, 1 byte, 1 line"));
        assert!(rendered.contains(r"model:     bad\u{1b}[31mmodel\u{a}"));
        assert!(!rendered.contains('\x1b'));
    }

    #[test]
    fn json_roundtrip_preserves_all_fields() {
        let report = sample_report();
        let encoded = facet_json::to_string_pretty(&report).unwrap();
        let decoded: TokenCountReport = facet_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, report);
    }

    #[test]
    fn writer_errors_propagate() {
        struct BrokenWriter {
            fail_write: bool,
        }
        impl Write for BrokenWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.fail_write {
                    Err(io::Error::other("closed"))
                } else {
                    Ok(buf.len())
                }
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::other("flush failed"))
            }
        }
        let report = sample_report();
        assert!(
            report
                .write_text(&mut BrokenWriter { fail_write: true })
                .is_err()
        );
        assert!(
            report
                .write_text(&mut BrokenWriter { fail_write: false })
                .is_err()
        );
    }
}
