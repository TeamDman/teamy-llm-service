//! Liquid's normal counted range eagerly collects before applying `limit`.
//! This profile checks its size first and charges every executed loop body,
//! including bodies that write no bytes, against a per-render budget.

use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use liquid_core::parser::{BlockElement, TryMatchToken};
use liquid_core::runtime::StackFrame;
use liquid_core::{
    BlockReflection, Error, Expression, Language, Object, ParseBlock, Renderable, Result, Runtime,
    TagBlock, TagTokenIter, Template, Value, ValueView,
};
use liquid_lib::stdlib::{ForloopObject, Range, RangeExpression};

use crate::{MAX_BLOCK_DEPTH, MAX_LOOP_ITEMS, SharedCollector, lock_collector};

#[derive(Clone)]
pub(crate) struct BoundedBlock<B> {
    block: B,
    depth: Arc<AtomicUsize>,
}

impl<B> BoundedBlock<B> {
    pub(crate) fn new(block: B, depth: Arc<AtomicUsize>) -> Self {
        Self { block, depth }
    }
}

impl<B: ParseBlock + Clone + 'static> ParseBlock for BoundedBlock<B> {
    fn parse(
        &self,
        arguments: TagTokenIter<'_>,
        tokens: TagBlock<'_, '_>,
        options: &Language,
    ) -> Result<Box<dyn Renderable>> {
        let previous = self.depth.fetch_add(1, Ordering::Relaxed);
        let _guard = DepthGuard(self.depth.clone());
        if previous >= MAX_BLOCK_DEPTH {
            return Err(Error::with_msg("Template exceeds the block nesting limit"));
        }
        self.block.parse(arguments, tokens, options)
    }

    fn reflection(&self) -> &dyn BlockReflection {
        self.block.reflection()
    }
}

struct DepthGuard(Arc<AtomicUsize>);

impl Drop for DepthGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Clone, Debug)]
pub(crate) struct BoundedFor {
    pub(crate) collector: SharedCollector,
}

impl BlockReflection for BoundedFor {
    fn start_tag(&self) -> &str {
        "for"
    }
    fn end_tag(&self) -> &str {
        "endfor"
    }
    fn description(&self) -> &str {
        "Iterate in order within the prompt rendering budget"
    }
}

impl ParseBlock for BoundedFor {
    fn parse(
        &self,
        mut arguments: TagTokenIter<'_>,
        mut tokens: TagBlock<'_, '_>,
        options: &Language,
    ) -> Result<Box<dyn Renderable>> {
        let variable = arguments
            .expect_next("Loop identifier required")?
            .expect_identifier()
            .into_result()?
            .to_owned();
        if variable == "forloop" {
            return Err(Error::with_msg(
                "The loop variable cannot replace the reserved forloop metadata",
            ));
        }
        arguments
            .expect_next("Expected in")?
            .expect_str("in")
            .into_result_custom_msg("Expected in")?;
        let range = arguments.expect_next("An array or range is required")?;
        let range = match range.expect_value() {
            TryMatchToken::Matches(value) => RangeExpression::Array(value),
            TryMatchToken::Fails(token) => {
                let (start, stop) = token.expect_range().into_result()?;
                RangeExpression::Counted(start, stop)
            }
        };
        let mut limit = None;
        let mut offset = None;
        let mut reversed = false;
        while let Some(token) = arguments.next() {
            match token.as_str() {
                "limit" if limit.is_none() => limit = Some(parse_attribute(&mut arguments)?),
                "offset" if offset.is_none() => offset = Some(parse_attribute(&mut arguments)?),
                "reversed" if !reversed => reversed = true,
                _ => {
                    return Err(token
                        .raise_custom_error("Expected a unique limit, offset or reversed option"));
                }
            }
        }
        let mut body = Vec::new();
        let mut fallback = None;
        while let Some(element) = tokens.next()? {
            match element {
                BlockElement::Tag(mut tag) if tag.name() == "else" => {
                    tag.tokens().expect_nothing()?;
                    fallback = Some(Template::new(tokens.parse_all(options)?));
                    break;
                }
                element => body.push(element.parse(&mut tokens, options)?),
            }
        }
        tokens.assert_empty();
        Ok(Box::new(Loop {
            variable,
            range,
            limit,
            offset,
            reversed,
            body: Template::new(body),
            fallback,
            collector: self.collector.clone(),
        }))
    }

    fn reflection(&self) -> &dyn BlockReflection {
        self
    }
}

fn parse_attribute(arguments: &mut TagTokenIter<'_>) -> Result<Expression> {
    arguments
        .expect_next("Expected ':'")?
        .expect_str(":")
        .into_result_custom_msg("Expected ':'")?;
    arguments
        .expect_next("Expected a whole number")?
        .expect_value()
        .into_result()
}

fn nonnegative_attribute(
    expression: &Option<Expression>,
    runtime: &dyn Runtime,
) -> Result<Option<usize>> {
    expression
        .as_ref()
        .map(|expression| {
            let value = expression.evaluate(runtime)?;
            let integer = value
                .as_scalar()
                .and_then(|value| value.to_integer())
                .ok_or_else(|| {
                    Error::with_msg("Loop limit/offset must be a nonnegative whole number")
                })?;
            usize::try_from(integer).map_err(|_| {
                Error::with_msg("Loop limit/offset must be a nonnegative whole number")
            })
        })
        .transpose()
}

#[derive(Debug)]
struct Loop {
    variable: String,
    range: RangeExpression,
    limit: Option<Expression>,
    offset: Option<Expression>,
    reversed: bool,
    body: Template,
    fallback: Option<Template>,
    collector: SharedCollector,
}

impl Renderable for Loop {
    fn render_to(&self, writer: &mut dyn Write, runtime: &dyn Runtime) -> Result<()> {
        let range = self.range.evaluate(runtime)?;
        let size = match &range {
            Range::Counted(start, stop) if stop < start => 0,
            Range::Counted(start, stop) => stop
                .checked_sub(*start)
                .and_then(|size| size.checked_add(1))
                .and_then(|size| usize::try_from(size).ok())
                .ok_or_else(|| Error::with_msg("Loop range size exceeds the supported limit"))?,
            Range::Array(value) => {
                if let Some(array) = value.as_array() {
                    usize::try_from(array.size())
                        .map_err(|_| Error::with_msg("Invalid array size"))?
                } else if let Some(object) = value.as_object() {
                    usize::try_from(object.size())
                        .map_err(|_| Error::with_msg("Invalid object size"))?
                } else if value.is_nil() || value.is_state() {
                    0
                } else {
                    return Err(Error::with_msg(
                        "Loop source must be an array, object or counted range",
                    ));
                }
            }
        };
        if size > MAX_LOOP_ITEMS {
            return Err(Error::with_msg(
                "Loop source exceeds the item limit, before limit/offset are applied",
            ));
        }
        let offset = nonnegative_attribute(&self.offset, runtime)?
            .unwrap_or(0)
            .min(size);
        let count = nonnegative_attribute(&self.limit, runtime)?
            .unwrap_or(size - offset)
            .min(size - offset);
        let mut values: Vec<_> = range
            .evaluate()?
            .into_iter()
            .skip(offset)
            .take(count)
            .collect();
        if self.reversed {
            values.reverse();
        }
        if values.is_empty() {
            if let Some(fallback) = &self.fallback {
                fallback.render_to(writer, runtime)?;
            }
            return Ok(());
        }
        let parentloop = runtime
            .try_get(&[liquid_core::model::Scalar::new("forloop")])
            .map(|value| value.to_value());
        for (index, value) in values.into_iter().enumerate() {
            lock_collector(&self.collector)
                .map_err(|error| Error::with_msg(error.to_string()))?
                .loop_iteration()?;
            let mut metadata = ForloopObject::new(index, count).to_value();
            if let Value::Object(metadata) = &mut metadata {
                metadata.insert(
                    "parentloop".into(),
                    parentloop.clone().unwrap_or(Value::Nil),
                );
            }
            let mut globals = Object::new();
            globals.insert("forloop".into(), metadata);
            globals.insert(self.variable.clone().into(), value.to_value());
            let scope = StackFrame::new(runtime, &globals);
            self.body.render_to(writer, &scope)?;
        }
        Ok(())
    }
}
