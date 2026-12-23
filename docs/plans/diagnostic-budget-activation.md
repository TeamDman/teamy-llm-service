# Diagnostic and completion-budget activation

The operator approved the combined current source on 10 October 2026, lifting the earlier budget hold for this candidate only. No collision snapshots are restored and logging/engine ownership is preserved.

Each command returns a CliOutput receipt after its output writer completes. The top-level command measures execution/output and emits a warning only after successful completion when elapsed duration is strictly greater than the returned threshold. Receipt metadata is never part of JSON/TSV report data; warnings do not cancel, retry, change model quality, or alter results. Structured operation progress and independent sink filters remain unchanged.

Prompt exemption follows the input reader: only a solitary positional `-`, or `--template-file -`, consumes stdin. Inline `--template -`, a dash among multiple positional words, and empty rejected input do not read stdin. Render-only finite templates have a 3-second allowance; ordinary prompts retain 30 seconds of startup allowance plus the requested timeout (or a 60-second completion expectation when omitted). This expectation is not a timeout.

Decision stdin modes are omitted `--request` without text input, `--request -`, and literal text mode `--prompt -`. These may wait for an external producer and are exempt. `--prompt-template -`, inline/file JSON, ordinary text, and dash choice labels remain finite: 30 seconds plus 10 seconds for each requested repeat. The allowance never depends on measured elapsed time.

Short metadata/control leaves return their existing finite thresholds and dispatchers preserve leaf receipts. Serve, interactive sessions and unbounded model preparation explicitly return None. Cancellation and terminal-output health checks still precede the completion warning.

Diagnostic messages use typed safe contexts and service kinds. Only reviewed pinned-backend arena/weights out-of-memory and initial VRAM-capacity errors map to GPU resource exhaustion. Other backend failures remain separate or unclassified. A daemon suggestion requires an already-running local daemon and shares its resident weights; it does not start a daemon automatically.

Activation validates parser/input semantics, boundary warnings, output serialization, source-aware logging/TUI/daemon regressions and synthetic failure redaction/nonzero exit behavior. A source hash manifest is captured before release compilation and verified again before activation. The existing daemon must be observed idle; graceful-stop receipt must also show zero outstanding work. The installed executable is backed up, candidate hash verified, and the same daemon arguments restored. No model loading is required for these checks.
