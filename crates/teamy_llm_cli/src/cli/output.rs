use eyre::{Result, WrapErr};
use facet::Facet;
use facet_pretty::{ColorMode, PrettyPrinter};
use std::io::{self, IsTerminal, Write};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum OutputFormat {
    #[default]
    Text,
    Json,
    Csv,
    Tsv,
}
impl OutputFormat {
    pub fn resolved(requested: Option<Self>) -> Self {
        requested.unwrap_or(if io::stdout().is_terminal() {
            Self::Text
        } else {
            Self::Json
        })
    }
}
/// Emit strongly typed reports once. Progress and diagnostics use stderr independently.
pub fn emit_report<T: Facet<'static>>(report: &T, requested: Option<OutputFormat>) -> Result<()> {
    let terminal = io::stdout().is_terminal();
    let rendered = match OutputFormat::resolved(requested) {
        OutputFormat::Text => PrettyPrinter::new()
            .with_colors(if terminal {
                ColorMode::Always
            } else {
                ColorMode::Never
            })
            .format(report),
        OutputFormat::Json => {
            facet_json::to_string_pretty(report).wrap_err("cannot serialize JSON result")?
        }
        OutputFormat::Tsv => render_tsv(report)?,
        OutputFormat::Csv => {
            facet_csv::to_string(report).wrap_err("cannot serialize CSV result")?
        }
    };
    let mut stdout = io::stdout().lock();
    stdout.write_all(rendered.as_bytes())?;
    if !rendered.ends_with('\n') {
        stdout.write_all(b"\n")?;
    }
    stdout.flush()?;
    Ok(())
}

/// One physical line per record. Escape backslash, tab, CR, LF and controls;
/// nested values use compact JSON. Numeric fields retain round-trip precision.
pub(crate) fn escape_cell(value: &str) -> String {
    let mut escaped = String::new();
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '\t' => escaped.push_str("\\t"),
            '\r' => escaped.push_str("\\r"),
            '\n' => escaped.push_str("\\n"),
            control if control.is_control() => {
                use std::fmt::Write as _;
                write!(escaped, "\\u{{{:x}}}", u32::from(control)).expect("string write");
            }
            other => escaped.push(other),
        }
    }
    escaped
}

pub(crate) fn render_tsv<T: Facet<'static>>(report: &T) -> Result<String> {
    let peek = facet::Peek::new(report);
    let rows = if let Ok(list) = peek.into_list() {
        list.iter().collect::<Vec<_>>()
    } else {
        vec![peek]
    };
    let Some(first) = rows.first() else {
        return Ok(String::new());
    };
    let structure = first
        .into_struct()
        .wrap_err("TSV requires a record or list of records")?;
    let headers = structure
        .ty()
        .fields
        .iter()
        .map(|field| escape_cell(field.name))
        .collect::<Vec<_>>();
    let mut rendered = headers.join("\t");
    rendered.push('\n');
    for row in rows {
        let structure = row.into_struct().wrap_err("TSV requires records")?;
        let mut cells = Vec::new();
        for index in 0..structure.field_count() {
            let field = structure.field(index)?;
            cells.push(escape_cell(&if let Some(text) = field.as_str() {
                text.to_owned()
            } else {
                facet_json::peek_to_string(field).wrap_err("cannot serialize TSV field")?
            }));
        }
        rendered.push_str(&cells.join("\t"));
        rendered.push('\n');
    }
    Ok(rendered)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Debug, Facet)]
    struct Row {
        choice: String,
        probability: f64,
        best: bool,
    }
    #[test]
    fn tsv_keeps_numeric_precision_and_single_physical_rows() {
        let rows = vec![Row {
            choice: "β\tline\n\\end\r\u{1b}".into(),
            probability: 0.123_456_789_012_345_6,
            best: true,
        }];
        let text = render_tsv(&rows).unwrap();
        assert_eq!(text.lines().count(), 2);
        let cells = text.lines().nth(1).unwrap().split('\t').collect::<Vec<_>>();
        assert_eq!(cells[0], "β\\tline\\n\\\\end\\r\\u{1b}");
        assert_eq!(cells[1].parse::<f64>().unwrap(), rows[0].probability);
        assert_eq!(cells[2], "true");
        assert!(!text.contains('\u{1b}'));
    }
}
