# Independent diagnostic sinks

Local template-derived source adoption, validated and activated in the installed daemon.

Stderr resolves explicit --log-filter/--log-level, then --debug, then RUST_LOG, then INFO. --log-format selects text (default) or ndjson. --log-file-filter independently defaults to DEBUG, --log-file-format to ndjson. File paths are explicit and appended. All filters are validated before file effects; complete records share one mutex. --output-format still controls only results.

On serve, --daemon-log-filter is the independent capture ceiling (default DEBUG). On a client, it selects the request filter: explicit daemon filter, otherwise explicit stderr filter, otherwise DEBUG. Neither --debug nor RUST_LOG implicitly changes request selection. Source capture evaluates the request and ceiling EnvFilters independently and requires both to admit an event, including span/field conditions. A client's file cannot restore source events outside that intersection. Queues, source identity, timing, truncation and loss reporting remain bounded and unchanged.

Typed replay applies each sink's source target and original level. Transported span/field strings are retained as evidence, not recreated as live local spans; request/capture filtering is the supported place for source span/field directives. Local instrumentation retains full EnvFilter span matching. Owned worker capture uses the highest required local level so the file's DEBUG stream can survive stderr INFO; worker text lacks the daemon envelope's complete typed source context.

Human terminal ownership, source-aware formatting, ErrorLayer, native relay and stdout protocols are retained. Safe binary failure encoding never renders raw argv, panic payload or error chains; producers must still review fields. No inference, scheduling, admission, model or server endpoint changes are included.

## 9 October progress alignment

User request: bring LLM progress logs up to date with the current Rust CLI template.
The template's `docs/logging-progress.md` supersedes the earlier generic progress envelope.

- Removed INFO `Task progress` and command 0-of-1 counts, plus the unused progress module.
- Command entry and exit emit direct DEBUG events with safe command names, success,
  cancellation state and elapsed milliseconds. The command span still measures work and output.
- Automatic local stderr span-close events are disabled. Files keep independently filtered
  span timings; source capture still transports daemon timing receipts unchanged.
- Client stderr excludes transported daemon span-close receipts. Private interactive workers
  explicitly mark synthetic close records; the parent strips the transport prefix and retains
  a `worker_span_close` field so only file capture receives those receipts. An explicit target
  header avoids mistaking formatted span context for the source target; long-line chunks
  retain target, kind and level. Ordinary events mentioning “close” and diagnostic-loss warnings
  remain visible.
- Actual operation progress uses direct tracing fields at meaningful call sites. Runtime budgets
  remain separate from work progress; no new duration expectation is invented for long-lived
  serve/interactive or prompt generation.

Validation on the combined logging and concurrent command-budget source:

- `cargo test --locked --offline -p teamy_llm_cli --lib --test log_sinks`: 170 library
  tests and 9 subprocess tests passed. These exercise quiet text/NDJSON stderr, typed stdout,
  independent file timing, safe failures, source filtering, genuine worker span closes and
  continuation identity, alongside existing daemon/TUI/cancellation coverage.
- `cargo clippy --locked --offline -p teamy_llm_cli --all-targets --no-deps -- -D warnings`: passed.
- Modified Rust formatting checks passed; the CUDA wrapper is `scripts/cargo-cuda.ps1`.
- The docs book built and 2721 local references in 52 HTML documents passed link validation.

- The final CUDA release build passed. A release executable smoke check returned versioned
  JSON on stdout, no stderr records for a routine model-default query, and four file records
  retaining DEBUG dispatch/completion and span timing. Final modified-file formatting passed.

After operator approval, the running server was gracefully stopped, the installed executable
was backed up, the validated release was installed and hash-verified, and the server was
restarted with its existing arguments. The read-only status command confirmed the new build's
server identity and that the endpoint was reachable and accepting work. Private activation
receipts and startup output remain in ignored validation storage.

A follow-up collision audit identified a missing strengthening hunk in
`logging/routing_tests.rs`. It was restored byte-for-byte to its recorded pre-collision
SHA-256, and the exact `daemon_and_worker_span_timings_go_only_to_file_without_hiding_real_updates`
test passed. This covers target-only filtering and timing continuation records without a
timestamp or target in their text. Independent review confirmed the worker header regressions
and production filtering remain intact. No production source or installed server changed
during this test-only recovery.
