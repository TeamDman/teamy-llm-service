# Typed Liquid prompt rendering

`render_template` parses one source using `teamy-liquid-prompt-v1` and returns
version 1 `RenderedPrompt` data. It does not read images, files, environment
variables or network resources. The CLI owns template-file acquisition and the
generation adapter owns image decoding.

```liquid
{{ question }}
Before: {% image "images/before.png" %}
After: {% image "images/after image.png" %}
Describe what changed.
```

Each image uses one nonempty single- or double-quoted path literal. Backslashes
are literal, matching Liquid 0.26.11; there is no additional string unescaping.
Paths remain as supplied. Resolving a relative path and inspecting its image
belong to the consumer after successful rendering.

The image tag and text writer share a fresh typed collector for each rendering.
An image flushes preceding text and appends an `Image` part. No image sentinels
are inserted into strings, and substituted values are never parsed again.
This follows SFM's narrow, direct Liquid-value boundary rather than serializing
template variables through JSON. Facet defines the preview's public shape.

The registered profile supports `assign`, `if`/`elsif`/`else`, `unless`, `for`,
`raw`, `comment` and these filters: `append`, `prepend`, `capitalize`, `downcase`,
`upcase`, `lstrip`, `rstrip`, `strip`, `strip_newlines`, `split`, `join`, `size`,
`default`. No unknown-variable defaults are manufactured.

`capture`, `ifchanged`, partial `include`/`render`, and other standard-library
constructs are not registered. They cannot divert image-producing rendering
into a private byte buffer or load another template. Markup inside `raw` and
`comment` remains raw text or a discarded comment as normal.

Limits: 2 MiB source, text output and total variable names/values; 256 variables;
4 executed image occurrences; 32 KiB per image path; 512 Liquid opening markers
(including markers in raw/comment content); 32 block nesting levels; 4,096 items
per loop source before `limit`/`offset`; 32,768 total loop iterations per render.
`for` supports `limit`, `offset`, `reversed`, fallback `else` and nested `forloop`
metadata. Filters check intermediate value sizes, including assignments.

Rendering failure returns no partial preview. The collector is private to the
call, so concurrent or later renders cannot inherit images from failed renders.
