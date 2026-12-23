use std::fmt;

use liquid_core::parser::FilterArguments;
use liquid_core::{
    Error, Filter, FilterReflection, ParseFilter, Result, Runtime, Value, ValueView,
};

use crate::{MAX_LOOP_ITEMS, MAX_RENDERED_TEXT_BYTES};

#[derive(Clone)]
pub(crate) struct BoundedFilterParser<F>(pub(crate) F);

impl<F: ParseFilter + Clone + 'static> ParseFilter for BoundedFilterParser<F> {
    fn parse(&self, arguments: FilterArguments<'_>) -> Result<Box<dyn Filter>> {
        Ok(Box::new(BoundedFilter(self.0.parse(arguments)?)))
    }

    fn reflection(&self) -> &dyn FilterReflection {
        self.0.reflection()
    }
}

#[derive(Debug)]
struct BoundedFilter(Box<dyn Filter>);

impl fmt::Display for BoundedFilter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self.0.as_ref(), formatter)
    }
}

impl Filter for BoundedFilter {
    fn evaluate(&self, input: &dyn ValueView, runtime: &dyn Runtime) -> Result<Value> {
        check_size(input)?;
        let value = self.0.evaluate(input, runtime)?;
        check_size(&value)?;
        Ok(value)
    }
}

fn check_size(value: &dyn ValueView) -> Result<()> {
    if let Some(array) = value.as_array() {
        if array.size() > MAX_LOOP_ITEMS as i64 {
            return Err(Error::with_msg(
                "Liquid filter exceeds the array item limit",
            ));
        }
        for child in array.values() {
            check_size(child)?;
        }
    }
    if value.to_kstr().len() > MAX_RENDERED_TEXT_BYTES {
        return Err(Error::with_msg(
            "Liquid filter exceeds the intermediate text byte limit",
        ));
    }
    Ok(())
}
