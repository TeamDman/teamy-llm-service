//! Render user-authored Liquid into inert, ordered prompt parts.
//!
//! The renderer has no file, image, environment or network access. Image tags
//! append typed parts to the same per-render collector that receives text writes;
//! interpolated text is never parsed as another template.

use std::io::{self, Write};
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex, MutexGuard};

use eyre::{Context, ensure};
use facet::Facet;
use liquid_core::{
    Language, ParseTag, Renderable, Runtime, TagReflection, TagTokenIter, ValueView,
};

mod bounded_filter;
mod bounded_for;

pub const TEMPLATE_PROFILE: &str = "teamy-liquid-prompt-v1";
pub const RENDERED_PROMPT_VERSION: u32 = 1;
pub const MAX_TEMPLATE_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_RENDERED_TEXT_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_IMAGE_OCCURRENCES: usize = 4;
pub const MAX_IMAGE_PATH_BYTES: usize = 32 * 1024;
pub const MAX_VARIABLES: usize = 256;
pub const MAX_VARIABLE_BYTES: usize = 2 * 1024 * 1024;
/// A conservative syntax budget also counts markers in raw/comment text.
pub const MAX_TEMPLATE_MARKERS: usize = 512;
pub const MAX_BLOCK_DEPTH: usize = 32;
pub const MAX_LOOP_ITEMS: usize = 4096;
pub const MAX_LOOP_ITERATIONS: usize = 32_768;

#[repr(u8)]
#[derive(Clone, Debug, PartialEq, Eq, Facet)]
#[facet(tag = "kind", rename_all = "kebab-case")]
pub enum PromptPart {
    Text { text: String },
    Image { path: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Facet)]
#[facet(rename_all = "kebab-case")]
pub struct RenderedPrompt {
    pub version: u32,
    pub template_profile: String,
    pub parts: Vec<PromptPart>,
    pub images_inspected: bool,
}

/// Render a template once, without interpreting interpolated values or opening
/// image paths. Variable names are unique Liquid identifiers and values are text.
/// Any parsing/rendering failure discards the entire partial result.
pub fn render_template(
    source: &str,
    variables: &[(String, String)],
) -> eyre::Result<RenderedPrompt> {
    ensure!(
        source.len() <= MAX_TEMPLATE_BYTES,
        "Template exceeds the {MAX_TEMPLATE_BYTES}-byte limit"
    );
    ensure!(
        source.matches("{%").count() + source.matches("{{").count() <= MAX_TEMPLATE_MARKERS,
        "Template exceeds the {MAX_TEMPLATE_MARKERS}-marker syntax limit"
    );
    let globals = variables_object(variables)?;
    let collector = Arc::new(Mutex::new(Collector::default()));
    let parser = parser(collector.clone())
        .build()
        .wrap_err("Build the Liquid prompt profile")?;
    let template = parser
        .parse(source)
        .wrap_err("Parse the Liquid prompt template")?;
    let mut writer = PartWriter(collector.clone());
    template
        .render_to(&mut writer, &globals)
        .wrap_err("Render the Liquid prompt template")?;
    let mut output = lock_collector(&collector)?;
    output.flush_text()?;
    Ok(RenderedPrompt {
        version: RENDERED_PROMPT_VERSION,
        template_profile: TEMPLATE_PROFILE.to_owned(),
        parts: std::mem::take(&mut output.parts),
        images_inspected: false,
    })
}

fn variables_object(variables: &[(String, String)]) -> eyre::Result<liquid::Object> {
    ensure!(
        variables.len() <= MAX_VARIABLES,
        "More than {MAX_VARIABLES} template variables supplied"
    );
    let mut globals = liquid::Object::new();
    let mut bytes = 0usize;
    for (name, value) in variables {
        let mut chars = name.chars();
        let valid_start = chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
        ensure!(
            valid_start && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
            "Template variable names must be Liquid identifiers"
        );
        ensure!(
            !globals.contains_key(name.as_str()),
            "Duplicate template variable: {name}"
        );
        bytes = bytes
            .checked_add(name.len())
            .and_then(|n| n.checked_add(value.len()))
            .ok_or_else(|| eyre::eyre!("Template variable byte count overflow"))?;
        ensure!(
            bytes <= MAX_VARIABLE_BYTES,
            "Template variables exceed the {MAX_VARIABLE_BYTES}-byte limit"
        );
        globals.insert(
            name.clone().into(),
            liquid::model::Value::scalar(value.clone()),
        );
    }
    Ok(globals)
}

fn parser(collector: SharedCollector) -> liquid::ParserBuilder {
    use bounded_filter::BoundedFilterParser;
    use liquid_lib::stdlib;
    let depth = Arc::new(AtomicUsize::new(0));
    // Avoid with_stdlib: capture/ifchanged render to private buffers, while
    // include/render introduce additional templates. Neither belongs to v1.
    liquid::ParserBuilder::new()
        .tag(ImageTag {
            collector: collector.clone(),
        })
        .tag(stdlib::AssignTag)
        .block(bounded_for::BoundedBlock::new(
            stdlib::IfBlock,
            depth.clone(),
        ))
        .block(bounded_for::BoundedBlock::new(
            stdlib::UnlessBlock,
            depth.clone(),
        ))
        .block(bounded_for::BoundedBlock::new(
            stdlib::RawBlock,
            depth.clone(),
        ))
        .block(bounded_for::BoundedBlock::new(
            stdlib::CommentBlock,
            depth.clone(),
        ))
        .block(bounded_for::BoundedBlock::new(
            bounded_for::BoundedFor { collector },
            depth,
        ))
        .filter(BoundedFilterParser(stdlib::Append))
        .filter(BoundedFilterParser(stdlib::Prepend))
        .filter(BoundedFilterParser(stdlib::Capitalize))
        .filter(BoundedFilterParser(stdlib::Downcase))
        .filter(BoundedFilterParser(stdlib::Upcase))
        .filter(BoundedFilterParser(stdlib::Lstrip))
        .filter(BoundedFilterParser(stdlib::Rstrip))
        .filter(BoundedFilterParser(stdlib::Strip))
        .filter(BoundedFilterParser(stdlib::StripNewlines))
        .filter(BoundedFilterParser(stdlib::Split))
        .filter(BoundedFilterParser(stdlib::Join))
        .filter(BoundedFilterParser(stdlib::Size))
        .filter(BoundedFilterParser(stdlib::Default))
}

type SharedCollector = Arc<Mutex<Collector>>;

#[derive(Debug, Default)]
struct Collector {
    parts: Vec<PromptPart>,
    pending_text: Vec<u8>,
    text_bytes: usize,
    image_count: usize,
    loop_iterations: usize,
}

impl Collector {
    fn write_text(&mut self, bytes: &[u8]) -> io::Result<()> {
        let total = self
            .text_bytes
            .checked_add(bytes.len())
            .ok_or_else(|| limit_error("Text byte count overflow"))?;
        if total > MAX_RENDERED_TEXT_BYTES {
            return Err(limit_error("Rendered prompt exceeds the text byte limit"));
        }
        self.pending_text.extend_from_slice(bytes);
        self.text_bytes = total;
        Ok(())
    }

    fn flush_text(&mut self) -> io::Result<()> {
        if self.pending_text.is_empty() {
            return Ok(());
        }
        let text = String::from_utf8(std::mem::take(&mut self.pending_text)).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "Liquid produced invalid UTF-8")
        })?;
        self.parts.push(PromptPart::Text { text });
        Ok(())
    }

    fn image(&mut self, path: &str) -> io::Result<()> {
        if self.image_count >= MAX_IMAGE_OCCURRENCES {
            return Err(limit_error(
                "Rendered prompt exceeds the image occurrence limit",
            ));
        }
        self.flush_text()?;
        self.parts.push(PromptPart::Image {
            path: path.to_owned(),
        });
        self.image_count += 1;
        Ok(())
    }

    fn loop_iteration(&mut self) -> liquid_core::Result<()> {
        if self.loop_iterations >= MAX_LOOP_ITERATIONS {
            return Err(liquid_core::Error::with_msg(
                "Template exceeds the loop iteration budget",
            ));
        }
        self.loop_iterations += 1;
        Ok(())
    }
}

fn limit_error(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn lock_collector(collector: &SharedCollector) -> io::Result<MutexGuard<'_, Collector>> {
    collector
        .lock()
        .map_err(|_| io::Error::other("Liquid prompt collector lock poisoned"))
}

struct PartWriter(SharedCollector);

impl Write for PartWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        lock_collector(&self.0)?.write_text(bytes)?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        // A Write flush is not a prompt-part boundary. Only an image or the
        // completed template commits the buffered UTF-8 text as a typed part.
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct ImageTag {
    collector: SharedCollector,
}

impl TagReflection for ImageTag {
    fn tag(&self) -> &str {
        "image"
    }
    fn description(&self) -> &str {
        "Insert an image from a nonempty quoted local path at this position"
    }
}

impl ParseTag for ImageTag {
    fn parse(
        &self,
        mut arguments: TagTokenIter<'_>,
        _options: &Language,
    ) -> liquid_core::Result<Box<dyn Renderable>> {
        let token = arguments.expect_next("A quoted image path is required")?;
        let raw = token.as_str();
        if !(raw.starts_with('"') && raw.ends_with('"')
            || raw.starts_with('\'') && raw.ends_with('\''))
        {
            return Err(
                token.raise_custom_error("Image requires one quoted path literal, not a variable")
            );
        }
        let literal = token
            .expect_literal()
            .into_result_custom_msg("Image requires a quoted path literal")?;
        let path = literal
            .as_scalar()
            .ok_or_else(|| liquid_core::Error::with_msg("Image path must be text"))?
            .to_kstr()
            .into_owned()
            .to_string();
        if path.trim().is_empty()
            || path.len() > MAX_IMAGE_PATH_BYTES
            || path.chars().any(char::is_control)
        {
            return Err(liquid_core::Error::with_msg(
                "Image path must be nonempty, contain no control characters and fit the path byte limit",
            ));
        }
        arguments.expect_nothing()?;
        Ok(Box::new(ImagePart {
            path,
            collector: self.collector.clone(),
        }))
    }

    fn reflection(&self) -> &dyn TagReflection {
        self
    }
}

#[derive(Debug)]
struct ImagePart {
    path: String,
    collector: SharedCollector,
}

impl Renderable for ImagePart {
    fn render_to(
        &self,
        _writer: &mut dyn Write,
        _runtime: &dyn Runtime,
    ) -> liquid_core::Result<()> {
        lock_collector(&self.collector)
            .and_then(|mut collector| collector.image(&self.path))
            .map_err(|error| liquid_core::Error::with_msg(error.to_string()))
    }
}

#[cfg(test)]
mod tests;
