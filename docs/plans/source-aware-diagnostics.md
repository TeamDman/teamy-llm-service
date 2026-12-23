# Memory sizes and source-aware diagnostics

Status: complete and installed locally. Updated 5 October 2026.

The accepted scope is additive readable sizes for every memory `_bytes` field,
and a custom human tracing formatter that presents forwarded daemon records at
their original source rather than displaying the receiver's transport envelope.
Existing byte values, typed results, source filtering, NDJSON, cancellation and
terminal ownership remain their own contracts. Documentation stays local.

- [x] Add all 13 typed `_human` siblings using `humansize::BINARY`, derived from
  the same captured numbers as the exact byte values.
- [x] Add human source-aware formatting: daemon source timestamp, original
  target/message/fields, location/spans, request identity and busy/idle durations.
  Ordinary process logs identify client versus server. Typed replay remains at
  fixed tracing callsites; NDJSON retains original metadata in `daemon_*` fields.
- [x] Preserve the internal worker's compact stderr protocol, existing bounded
  human terminal writer and request-authorized filters. Pretty multiline output
  must not be silently fed into the worker's single-line parser.
- [x] Carry interactive daemon diagnostics as typed bounded worker frames and
  replay them in the parent so source metadata remain independently addressable
  in NDJSON and human logs share the direct-client formatter. Keep local/native
  child stderr on its existing compact path.
- [x] Update purpose-based local logging, resident-memory and interactive guides.
- [x] Validate formatter/source fidelity, schema coverage, redirected output,
  target-specific filters, machine-readable captures and worker compatibility.
- [x] Build/install the qualified binary and exercise current daemon output.
- [x] Rebuild local mdBook and check links; record evidence and limitations.

The new daemon memory schema is additive for JSON consumers but both ends of
typed IPC must use the rebuilt executable. Do not stop unrelated user processes
to install or qualify the change. Raw machine captures remain ignored under
`.validation/log-presentation`.

## Validation and delivery

- 136 CLI, 42 GGUF adapter and 75 service unit tests passed (253 total).
  Owned-package Clippy passed with warnings denied; the CUDA release built.
- The final live receipt is `.validation/log-presentation/20261005-125906/summary.json`.
  All 13 memory size pairs were present, weights displayed as `15.66 GiB`, and
  their exact byte counts remained unchanged during direct and interactive work.
  Direct decision stdout contained 2 normalized probabilities; prompt and both
  interactive actions completed. Human logs used original source locations,
  timestamps and span timing. Direct and interactive NDJSON retained typed
  source metadata under a target-specific filter. Final active, queued and
  suspended counts were all zero. The owned test daemon was stopped afterward.
- Live qualification exposed a clean-EOF shutdown race introduced while
  consuming typed diagnostics. The reader now closes its channel at a complete
  frame boundary, and shutdown waits for the real process exit. Three model-free
  regressions cover EOF before exit and rejection of malformed/truncated frames.
  The subsequent live interactive check exited successfully.
- Qualified and installed SHA-256:
  `887073ce21d5cfc1d53c58c99a7b393c409973f47f157b8c614d0ffe2c905e3a`.
  Installation retained a verified backup of the previous executable. The
  installed model-free memory command succeeded without loading a model.
- Local mdBook 0.5.4 built; 2,522 local references in 49 HTML documents passed.
  Logging, resident memory, interactive inference and performance guidance were
  updated locally. Nothing was committed, pushed or published in this task.

Restart an existing `teamy-llm serve` process to use the updated typed memory
schema. This qualification covers presentation, transport and the exercised
inference paths; it does not establish a new speed benchmark or qualify arbitrary
model mathematics. Native/local worker stderr still uses the compact text relay.

## Pretty styling follow-up

Status: complete and installed locally. Restore tracing-subscriber pretty colours
and emphasis in source-aware human records, then convert the trusted formatter's
SGR styling into Ratatui spans for the interactive log pane. Redirected human
logs, script mode, compact private worker stderr and NDJSON remain plain.

- [x] Reuse the existing `color_eyre::owo_colors` styles without adding a dependency.
  Escape source controls before applying formatter-owned styling.
- [x] Convert only the formatter's supported SGR vocabulary in the bounded TUI
  log pane; retain sanitization for unsupported controls and ordinary model text.
- [x] Verify styled output, source fidelity, control handling, wrapping and
  redirected/structured output; qualify and install the updated executable.
- [x] Update purpose-based local guidance and rebuild/check the book.

All 146 CLI unit tests passed, including five-level pretty styling, ANSI/plain
content equivalence, structured metadata retention, unsupported control handling
and the interactive ANSI policy. Ratatui's TestBackend verifies coloured/bold
cells after wrapping and dim/italic source labels; Unicode wrapping and plain
model-text rendering also passed. This is a cell-rendering qualification, not a
manual visual review of an interactive terminal. Owned CLI Clippy passed with
warnings denied, and the actual CUDA release built.

The follow-up live receipt is
`.validation/log-presentation/20261005-204624/summary.json`. Direct prompting,
decision probability output and both scripted interactive actions completed.
Direct and scripted human logs remained ANSI-free when redirected, source NDJSON
remained structured, all 13 memory size pairs survived, and final active, queued
and suspended counts were zero. The owned test daemon exited afterward.

Qualified and installed follow-up SHA-256:
`7f620bad1df44ab36226656585caa09e0f50e8514b8e701f192a4a2249199ee3`.
A verified backup of the previous installed executable was retained, and the
installed model-free memory command passed. The local book built with 2,524
references validated in 49 HTML documents. No dependency changes were needed;
the docs remain local and no changes were committed, pushed or published.
