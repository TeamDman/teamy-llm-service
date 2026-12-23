//! Human and tabular projections of the same ordered finite-choice result.
use crate::cli::output::{escape_cell, render_tsv};
use eyre::{Result, ensure};
use facet::Facet;
use std::io::Write;
use teamy_llm_core::finite_choice::PROBABILITY_TOLERANCE;
use teamy_llm_core::{GenerateContent, GenerateContentPart};
use teamy_llm_service::decision::{DecideOutput, DecideRequest};

#[derive(Debug)]
pub(super) struct Presentation {
    prompt: String,
    choices: Vec<(String, String)>,
}
fn content_text(content: &GenerateContent) -> String {
    content
        .parts
        .iter()
        .map(|part| match part {
            GenerateContentPart::Text { text } => text.as_str(),
            GenerateContentPart::Image { .. } => "[image]",
        })
        .collect()
}
/// Preserve prompt layout while preventing terminal controls from executing.
/// Every physical line gets the same margin, including empty/trailing lines.
fn indented_prompt(prompt: &str) -> String {
    use std::fmt::Write as _;
    let normalized = prompt.replace("\r\n", "\n");
    let mut rendered = String::new();
    for (index, line) in normalized.split('\n').enumerate() {
        if index != 0 {
            rendered.push('\n');
        }
        rendered.push_str("    ");
        for ch in line.chars() {
            match ch {
                '\t' => rendered.push(ch),
                control if control.is_control() => {
                    write!(rendered, "\\u{{{:x}}}", u32::from(control)).expect("string write");
                }
                other => rendered.push(other),
            }
        }
    }
    rendered
}
impl Presentation {
    pub(super) fn from_request(request: &DecideRequest) -> Self {
        let prompt = request.input_content.as_ref().map_or_else(
            || {
                let mut text = request.input.text.clone().unwrap_or_default();
                for _ in &request.input.visuals {
                    text.push_str(" [image]");
                }
                text
            },
            content_text,
        );
        let choices = request
            .options
            .iter()
            .map(|option| {
                let label = request
                    .option_contents
                    .iter()
                    .find(|content| content.option_id == option.id)
                    .map_or_else(
                        || {
                            let mut text = option.content.text.clone().unwrap_or_default();
                            for _ in &option.content.visuals {
                                text.push_str(" [image]");
                            }
                            text
                        },
                        |content| content_text(&content.content),
                    );
                (option.id.clone(), label)
            })
            .collect();
        Self { prompt, choices }
    }
    fn rows(&self, output: &DecideOutput) -> Result<Vec<DecisionRow>> {
        ensure!(
            (2..=20).contains(&self.choices.len())
                && output.option_count == self.choices.len()
                && output.result.scores.len() == self.choices.len(),
            "decision result must match every supplied choice"
        );
        let mut rows = Vec::new();
        for ((id, choice), score) in self.choices.iter().zip(&output.result.scores) {
            ensure!(
                id == &score.option_id,
                "decision scores must preserve input choice IDs and order"
            );
            ensure!(
                score.logit.is_finite()
                    && score.probability.is_finite()
                    && (0.0..=1.0).contains(&score.probability),
                "decision scores must be finite probabilities in [0, 1]"
            );
            rows.push(DecisionRow {
                option_id: id.clone(),
                choice: choice.clone(),
                probability: score.probability,
                logit: score.logit,
                is_best: id == &output.best_option_id,
            });
        }
        ensure!(
            (rows.iter().map(|row| row.probability).sum::<f64>() - 1.0).abs()
                <= PROBABILITY_TOLERANCE,
            "decision probabilities must sum to one"
        );
        ensure!(
            rows.iter().filter(|row| row.is_best).count() == 1,
            "best choice must match one supplied choice"
        );
        Ok(rows)
    }
    pub(super) fn write_tsv(
        &self,
        writer: &mut (impl Write + ?Sized),
        output: &DecideOutput,
    ) -> Result<()> {
        // Construct and validate all rows before writing any output.
        let rendered = render_tsv(&self.rows(output)?)?;
        writer.write_all(rendered.as_bytes())?;
        writer.flush()?;
        Ok(())
    }
    pub(super) fn write_text(
        &self,
        writer: &mut (impl Write + ?Sized),
        output: &DecideOutput,
        color: bool,
    ) -> Result<()> {
        let rows = self.rows(output)?;
        let heading = |text: &str| {
            if color {
                format!("\x1b[1;36m{text}\x1b[0m")
            } else {
                text.into()
            }
        };
        let mut text = format!(
            "{}\n{}\n\n{}\n{}\n\n{}\n",
            heading("Prompt"),
            indented_prompt(&self.prompt),
            heading("Selection criterion"),
            escape_cell(&output.question),
            heading("Normalized choice scores (not calibrated certainty)")
        );
        use std::fmt::Write as _;
        for row in &rows {
            let filled = (row.probability * 24.0).round() as usize;
            let bar = format!("{}{}", "█".repeat(filled), "░".repeat(24 - filled));
            let line = format!(
                "{}  {:6.2}%  {bar}  {}{}",
                escape_cell(&row.option_id),
                row.probability * 100.0,
                escape_cell(&row.choice),
                if row.is_best { "  ← best" } else { "" }
            );
            if color && row.is_best {
                writeln!(text, "\x1b[1;32m{line}\x1b[0m")?;
            } else {
                writeln!(text, "{line}")?;
            }
        }
        let best = rows
            .iter()
            .find(|row| row.is_best)
            .expect("validated best choice");
        let tied = rows
            .iter()
            .filter(|row| row.probability == best.probability)
            .count();
        if tied > 1 {
            writeln!(
                text,
                "Tie: {tied} choices share the best score; selected ID preserves the scorer's tie rule."
            )?;
        }
        writeln!(
            text,
            "\nModel: {} / {} / {}",
            escape_cell(&output.model),
            escape_cell(&output.provider),
            escape_cell(&output.device)
        )?;
        writer.write_all(text.as_bytes())?;
        writer.flush()?;
        Ok(())
    }
}
#[derive(Debug, Facet)]
struct DecisionRow {
    option_id: String,
    choice: String,
    probability: f64,
    logit: f64,
    is_best: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_llm_core::finite_choice::{FiniteChoiceResult, FiniteChoiceScore};
    fn fixture() -> (Presentation, DecideOutput) {
        let request: DecideRequest = facet_json::from_str(r#"{"version":1,"input":{"text":"hello\nworld","visuals":[]},"options":[{"id":"α","content":{"text":"β\tline\n\\end","visuals":[]}},{"id":"b","content":{"text":"second","visuals":[]}}]}"#).unwrap();
        let output = DecideOutput {
            version: 1,
            task: "finite-choice".into(),
            model: "fixture".into(),
            provider: "fixture".into(),
            device: "cpu".into(),
            question: "Which?".into(),
            encoding_policy: None,
            token_count: 1,
            option_count: 2,
            load_ms: 0.0,
            inference_ms: vec![1.0],
            best_option_id: "α".into(),
            result: FiniteChoiceResult {
                scores: vec![
                    FiniteChoiceScore {
                        option_id: "α".into(),
                        logit: 0.0,
                        probability: 0.5,
                    },
                    FiniteChoiceScore {
                        option_id: "b".into(),
                        logit: 0.0,
                        probability: 0.5,
                    },
                ],
            },
            encoding: None,
            onnx_audit: None,
            native_metadata: None,
            profiling_file: None,
            qwen_encoding: None,
        };
        (Presentation::from_request(&request), output)
    }
    #[test]
    fn reports_keep_order_ties_and_tty_style_without_machine_prose() {
        let (presentation, output) = fixture();
        let mut plain = Vec::new();
        presentation.write_text(&mut plain, &output, false).unwrap();
        let text = String::from_utf8(plain).unwrap();
        assert!(text.contains("Prompt\n    hello\n    world\n\nSelection criterion"));
        assert!(text.contains("Tie: 2"));
        assert!(text.contains("not calibrated certainty"));
        assert!(!text.contains('\x1b'));
        assert!(text.find("α  ").unwrap() < text.find("b  ").unwrap());
        let mut styled = Vec::new();
        presentation.write_text(&mut styled, &output, true).unwrap();
        assert!(styled.contains(&27));
        let mut tsv = Vec::new();
        presentation.write_tsv(&mut tsv, &output).unwrap();
        let tsv = String::from_utf8(tsv).unwrap();
        assert!(tsv.starts_with("option_id\tchoice\tprobability\tlogit\tis_best\n"));
        assert_eq!(tsv.lines().count(), 3);
        let cells = tsv.lines().nth(1).unwrap().split('\t').collect::<Vec<_>>();
        assert_eq!(cells[0], "α");
        assert_eq!(cells[1], "β\\tline\\n\\\\end");
        assert_eq!(cells[2].parse::<f64>().unwrap(), 0.5);
        assert_eq!(cells[3].parse::<f64>().unwrap(), 0.0);
        assert_eq!(cells[4], "true");
        assert!(!tsv.contains('\x1b'));
        assert!(!tsv.contains("Prompt"));
    }
    fn rendered_prompt(prompt: &str) -> String {
        let (mut presentation, output) = fixture();
        presentation.prompt = prompt.into();
        let mut bytes = Vec::new();
        presentation.write_text(&mut bytes, &output, false).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        text.strip_prefix("Prompt\n")
            .unwrap()
            .split_once("\n\nSelection criterion\n")
            .unwrap()
            .0
            .into()
    }
    #[test]
    fn multiline_code_preserves_indentation_blank_lines_and_line_endings() {
        let lf = "fn main() {\n    println!(\"hello\");\n\n\t// tab-indented\n}\n";
        let expected = "    fn main() {\n        println!(\"hello\");\n    \n    \t// tab-indented\n    }\n    ";
        assert_eq!(rendered_prompt(lf), expected);
        assert_eq!(rendered_prompt(&lf.replace('\n', "\r\n")), expected);
        assert_eq!(rendered_prompt("\n\n"), "    \n    \n    ");
        assert_eq!(rendered_prompt(""), "    ");
    }
    #[test]
    fn literal_escapes_stay_literal_and_prompt_cannot_inject_terminal_controls() {
        assert_eq!(rendered_prompt(r"a\nb\r\n\t\path"), r"    a\nb\r\n\t\path");
        assert_eq!(
            rendered_prompt("safe\x1b[2J\x07\x08\r\x00\x7f\u{85}\nnext"),
            "    safe\\u{1b}[2J\\u{7}\\u{8}\\u{d}\\u{0}\\u{7f}\\u{85}\n    next"
        );
        assert_eq!(rendered_prompt("α\r\n  β\nγ"), "    α\n      β\n    γ");
    }
    #[test]
    fn zero_one_precision_and_malformed_rows_validate_before_writing() {
        let (presentation, mut output) = fixture();
        for probability in [0.0, 1.0, 0.123_456_789_012_345_6] {
            output.result.scores[0].probability = probability;
            output.result.scores[1].probability = 1.0 - probability;
            output.best_option_id = if probability >= 0.5 { "α" } else { "b" }.into();
            let mut bytes = Vec::new();
            presentation.write_tsv(&mut bytes, &output).unwrap();
            let text = String::from_utf8(bytes).unwrap();
            assert_eq!(
                text.lines()
                    .nth(1)
                    .unwrap()
                    .split('\t')
                    .nth(2)
                    .unwrap()
                    .parse::<f64>()
                    .unwrap(),
                probability
            );
            let mut text = Vec::new();
            presentation.write_text(&mut text, &output, false).unwrap();
        }
        output.result.scores[1].probability = f64::NAN;
        let mut bytes = Vec::new();
        assert!(presentation.write_tsv(&mut bytes, &output).is_err());
        assert!(bytes.is_empty());
        output.result.scores[1].probability = 1.0 - output.result.scores[0].probability;
        output.result.scores.swap(0, 1);
        assert!(presentation.write_text(&mut bytes, &output, false).is_err());
        assert!(bytes.is_empty());
    }
    #[test]
    fn images_are_placeholders_without_bytes_or_paths() {
        let (mut presentation, output) = fixture();
        let content = GenerateContent {
            version: 1,
            parts: vec![
                GenerateContentPart::Text {
                    text: "Describe ".into(),
                },
                GenerateContentPart::Image {
                    data: vec![1, 2, 3],
                },
            ],
        };
        presentation.prompt = content_text(&content);
        let mut bytes = Vec::new();
        presentation.write_text(&mut bytes, &output, false).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.contains("Describe [image]"));
        assert!(!text.contains("bytes"));
        assert!(!text.contains("1,2,3"));
    }
    #[test]
    fn output_write_and_flush_errors_propagate() {
        struct Sink {
            write_fails: bool,
        }
        impl std::io::Write for Sink {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                if self.write_fails {
                    Err(std::io::Error::other("closed output"))
                } else {
                    Ok(bytes.len())
                }
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Err(std::io::Error::other("flush failed"))
            }
        }
        let (presentation, output) = fixture();
        for write_fails in [true, false] {
            assert!(
                presentation
                    .write_text(&mut Sink { write_fails }, &output, false)
                    .is_err()
            );
            assert!(
                presentation
                    .write_tsv(&mut Sink { write_fails }, &output)
                    .is_err()
            );
        }
    }
}
