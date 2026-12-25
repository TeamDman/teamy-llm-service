# Qwen decision and generation measurements

On 2026-12-25 the Windows release CLI used an RTX 4090 (24,564 MiB, driver
617.42), Ryzen 9 5950X, Windows build 26300, Rust 1.96.0, CUDA 13.3, SM 89 and
the repository's vendored Makepad adapter. The model was
`qwen3.8-27b-uncensored-q4-k-m`, revision
`fc437a3374c9977bdc339a8ec106dcd9a0357001`, 16,810,714,496 bytes. Identity
comes from [the compiled manifest](../crates/teamy_llm_makepad_gguf/src/lib.rs)
and the existing local cache. Each numerical load still verifies all
1,002 chunks. No network inference or changes to cache receipts.

For repeated architecture decisions use the existing prewarmed named pipe
when possible. The model stays loaded, and independent CLI clients can
share work. For one local decision, the JSON line is ready before the
process exits. The owner still needs time to release resources.

## Results through the CLI

| Measurement | n per build | Before, ms | After, ms | Median change |
|---|---:|---:|---:|---:|
| One-shot decision, first JSON line | 4 | 8333.1 / 9169.5 | 4988.8 / 5102.2 | -40.1% |
| One-shot decision, complete exit | 4 | 8419.9 / 9277.7 | 7770.9 / 8224.3 | -7.7% |
| One-shot load as logged | 4 | 4271.1 / 4467.1 | 4278.5 / 4329.9 | +0.2% |
| One-shot first inference | 4 | 640.2 / 697.2 | 608.4 / 651.1 | -5.0% |
| Process to daemon ready | 2 | 5431.9 / 5489.4 | 5660.4 / 5858.8 | +4.2% |
| 76 tokens, resident scoring | 18 | 294.9 / 299.1 | 295.7 / 298.1 | +0.2% |
| 507 tokens, resident scoring | 18 | 1101.9 / 1129.5 | 1102.5 / 1134.2 | +0.1% |
| Per decision, new client (8 cases) | 32 | 416.7 / 1211.9 | 343.5 / 1137.5 | -17.6% |
| Fresh client less scoring time | 32 | 113.1 / 128.1 | 34.7 / 43.7 | -69.3% |
| Two concurrent decision clients | 12 | 718.3 / 1477.9 | 566.8 / 1272.8 | -21.1% |
| Cold model, first token | 2 | 4907.6 / 5112.6 | 5085.3 / 5275.1 | +3.6% |
| Cold model, completion | 2 | 5415.5 / 5618.7 | 5610.2 / 5797.2 | +3.6% |
| Warm first token | 14 | 188.3 / 225.1 | 165.2 / 211.1 | -12.3% |
| Warm completion | 14 | 695.1 / 731.0 | 681.2 / 720.9 | -2.0% |
| Short prompt, new pipe client | 2 | 898.1 / 916.3 | 826.8 / 858.0 | -7.9% |
| Long code prompt, new pipe client | 2 | 2010.4 / 2011.9 | 1736.9 / 1771.7 | -13.6% |
| One-token cap, new pipe client | 2 | 330.2 / 330.8 | 241.1 / 262.9 | -27.0% |
| Full eight-request doctor process | 2 | 14126.7 / 14708.4 | 14544.9 / 14899.9 | +3.0% |

Each cell gives median / nearest-rank p95 in milliseconds. Percentages use
unrounded pooled medians. For n below 20 the p95 is the sample maximum.
Two independent runs per build used original, changed, changed and
original order. The separate one-shot series repeated that sequence twice.
New processes reused the OS filesystem cache as available.
Do not extrapolate these small shared-desktop samples to a storage-cold
restart. Neither disk caches nor GPU clocks were forced.

- A fresh client includes Windows process creation, payload preparation,
  pipe transport, inference, JSON and exit. The eight synthetic fixture
  lengths are 76, 76, 76, 99, 82, 78, 507 and 211 tokens. `--repeat`
  times scoring inside the already resident service. Pair timing spans
  launching both independent clients until both return.
- `doctor benchmark` generated 24 tokens of direct output per request. Its
  timer starts after `generation_residency` (including tokenizer inspection)
  and ends when the request completes. Cold includes loading weights. Warm
  excludes repetition zero in each process. TTFT ends at the first token
  event. The CLI computes post-first-token rate as
  `(token-count - 1) / (completion - TTFT)`. An earlier event increases the
  denominator at the same completion time. The median reported rate moved from
  45.74 to 44.94 tokens/s (−1.7%). The completion and cold measurements
  do not establish a throughput or model-startup improvement. In these
  samples daemon startup and cold generation took longer, and resident
  single-request scoring was effectively unchanged.
- Separate fresh processes scored the 76-token odd/even question once.
  The first-line stopwatch ends when the complete JSON line reaches a
  reader thread. The exit stopwatch includes owner shutdown. The remaining
  median interval from answer to exit grew from 0.09 to 2.78 s as the
  answer now precedes teardown. The original and changed builds peaked at
  18,959 and 18,942 MiB on the board during these one-shot tests, with
  idle use varying from 1,256 to 1,570 MiB. Both peak working sets were
  16,884 MiB. Clients that immediately launch
  a second local runner should still wait for process exit.

In the two primary runs per build, idle device use was 1,256 MiB.
Between ready and stop, median total device use rose from 19,166 to
19,168 MiB. Peaks across the complete primary runs were 19,368 and
19,322 MiB. These board totals include desktop graphics. Median GPU
utilization in the daemon window was 95% / 79% before and 94% / 84%
after, with p95 at 100% in each run. Median graphics clocks were
2,790 MHz. Sampling was approximately every 100 ms. Across run medians
the daemon working set was 17,392 and 17,381 MiB, and private bytes
were 19,957 and 19,959 MiB. Largest process peak working sets were
17,745 and 17,651 MiB. The image control was separate and peaked at
20,986 MiB total device use.

An earlier four-run series (`mainA`, `mainB3`, `mainC`, `mainD`) used the
same default settings before the final full-tile guard. Fresh decisions
went from 435.1 to 328.4 ms (−24.5%) and pairs from 797.0 to 522.4 ms
(−34.5%). Warm first token went from 186.7 to 165.5 ms (−11.4%). Warm
completion p95 rose from 717.8 to 736.9 ms in that series. Process
scheduling, arrival skew and other desktop activity vary between runs.

## Profiling and changes

1. A fresh pipe client incurred most of its non-inference time before
   scoring. The CUDA MSVC executable now uses the toolkit's cuBLAS DLL major
   version for delayed import. Local GPU owners explicitly resolve it before
   use. Transport and registry calls need no cuBLAS initialization.
   Across ten alternating `--version` launches per build, median / p95
   fell from 133.0 / 148.8 ms to 27.2 / 32.7 ms. This uses no model.
   A missing-dependency probe with a child-only system PATH returned Windows
   error 126 for a valid local CUDA decision. Version and pipe status worked.
2. In a baseline profile the 4,604 ms model load included 1,327 ms of
   every-byte verification and 2,361 ms of upload. CPU staging took
   2,037 ms, overlapping device copies (703 ms on CUDA events).
   Local Qwen decisions now overlap the CPU tokenizer check with the existing
   GGUF preflight on the first exclusive cache miss. A malformed tokenizer or
   weight file fails before publication or eviction. The CLI writes and
   flushes the JSON result before disposing of the engine. The process keeps its
   runner lock until normal exit. A script waiting on process completion
   still pays teardown time.
3. Generation keeps the terminal prefill logits and omits discarded
   intermediate output heads on pure text. Replay and images retain their
   paths. Each nonterminal token is available as soon as the next-token
   decision is known. The decoder tail is attached to the final event.
   When every active lane hits its token cap, no kernel is dispatched just
   to select an unused successor. Strict context admission remains in force.
4. In one instrumented baseline `decide --repeat 5`, the median CUDA
   substeps after discarding the first capture were 68.50 / 67.82 ms for
   dequantization and 61.69 / 58.80 ms for quantized GEMM on the 64 / 12
   token chunks. They are nested measurements, so do not add them to graph
   totals. Equal final chunks can share weight dequantization. Each lane
   keeps its original cuBLAS column count. The scheduler leaves short MMVQ
   tails, mixed media, replay and unequal tails on their prior paths.
   It now excludes full and partial multiples of the 128-column MMQ tile. No padded tokens enter a recurrent scan.
   Changing the weight slab geometry moved a test logit by about 0.041,
   so the experiment was reverted. Upload-thread probes did not justify
   changing staging defaults. The precision, quantization, prompts and
   64-token default chunk size are unchanged.

## Concurrent controls and correctness

With no added wait the number of batched prefill steps during twelve pairs
rose from 2 to 18. This comparison also includes the client speedup.
The two per-run medians before the change were 672.7 and 849.5 ms. The
two medians after were 521.7 and 781.6 ms. Those ranges overlap. Fresh
single-client medians were 420.0 and 415.8 ms before, 346.5 and 341.8 ms
after.

A separate control compared the same client and scheduler with and without
the new partial-tail sharing, before the final full-tile guard. The 64-token
configuration never reaches a 128-column tile.
Two simultaneous odd/even decisions on a daemon with a 25 ms batch wait
took 652.2 / 1,549.9 ms before tail batching and 563.5 / 1,239.9 ms after
(nine pairs per build, −13.6% median). Batched prefill steps during those
pairs rose from 4 to 14. With the order reversed and a 100 ms wait, the
figures were 648.9 / 1,681.1 and 560.5 / 1,322.4 ms (11 pairs, −13.6%).
Batched steps rose from 11 to 22. There was a device-memory transient
before the pair series on the second candidate run. The extra waits are
experimental controls, with a latency cost for unsynchronized callers.
The default wait remains zero. The first pair can also pay cache
reconfiguration costs. The 100 ms runs still had medians of
643.6 and 560.3 ms after removing the first observation from each.

Both builds got all eight synthetic finite-choice questions right, including
17, 42 and reversed choices for 93, Rust syntax, FIFO, units, a queue
example and a 20-option case. For each of 76, 82, 99, 123, 127, 128, 129,
136 and 137 positions, the grids also checked two different inputs alone
and submitted together. Every compared label, winning option and input
encoding agreed. Maximum logit difference was zero (tolerance 10⁻⁵).
Concurrent submission does not guarantee every chunk runs in a batch.
The 25 ms runs classified a generated blue square correctly twice each
(224 × 224, 49 image tokens). These are narrow checks against expected
answers, with no evidence about broader model accuracy.

The four primary runs checked 40 decision responses each, with 150
individual option logits and probabilities per run equal to the original
at the same settings. All seven daemon generation checks agreed on
rendered prompts, IDs and text, including code, one- and two-token caps, a one-token Japanese reply
ending before the cap and concurrent one- and seven-token limits. The
25 ms control recorded a shared decode step in each build. Single-choice
input and a too-small strict context were rejected, followed by a valid
request on the same daemon. The three changed packages passed 364 release
tests, scoped Clippy and formatting. The workspace-wide formatter still
reports unrelated differences in the vendored CUDA dependency. No push,
install or replacement of installed services was performed.

## Prefill size and parity

The unguarded scheduler allowed two full chunks of 128 or 256 tokens to
share a prefill pass. That disabled the solo MMQ kernel and changed scores.
A paired request at each exact width differed from its solo run by up to
0.67158 and 1.38861 logit units, respectively. Both trials failed the
10⁻⁵ tolerance. The final guard leaves these full tiles on the solo path.
The guard also covers 128-position tails at a larger chunk size. It does
not change the vendored math.

With the guard in place, each of those two settings passed 28 comparisons
of concurrent responses against solo scores, with zero observed drift.
The extended grid adds 255, 256, 257, 264 and 265 positions to the nine
lengths above. At both settings the exact 128- and 256-position pairs
used no batched prefill steps. Other eligible tails did share steps.
Both runs observed a shared decode step for the unequal generation limits.

Changing the prefill width itself is **not score-equivalent**. Here are
three separate zero-wait daemon runs on the final build, in order 128,
256, 64, with nine repeats of each scoring prompt per width. These rows
compare settings, separately from the before/after results above.

| `--prefill-tokens` | 76 tokens, median / p95 ms | 507 tokens, median / p95 ms | Change at 507 | Max absolute logit change vs 64 | Peak board MiB |
|---:|---:|---:|---:|---:|---:|
| 64 | 293.6 / 296.4 | 1092.8 / 1128.4 | reference | 0 | 19244 |
| 128 | 171.1 / 172.6 | 356.7 / 400.6 | −67.4% | 0.366957 | 19220 |
| 256 | 172.2 / 175.5 | 312.9 / 357.7 | −71.4% | 0.636681 | 19214 |

All eight winners and all seven generated results agreed across the three
settings. Other examples could change winners or generated text. Keep 64
for comparable experiments. Evaluate an explicit larger width separately
if the workload permits numerical changes.

## Reproduction

Use a fresh PowerShell 7 session in the repository. The existing local
weights, CUDA toolkit, Visual Studio tools, Python 3.11+ and `nvidia-smi`
are required. Build once on each revision and retain the two release
executables under different names. The original comparison used
`2f01695fc777d756732f043c241fc46c6095a7a0` and the measured changes before the
last error-log formatting edit. Hashes of the timed executables are
`e83c4d2039d5ff85661f302d863b4361ac3e3002eb2f17c66ad00238a8964f03`
and `518268bd87f270ede9a555a734d74bf17e4daa747d251210bb8c42d98e8f03fe`.
The CLI embeds build metadata, so a rebuild can change the binary hash.
The final `.validation/perf-20261225-handoff.exe` (SHA-256
`1dfb058202453f8a11196ac2d0d2d0aed71bb2f02ee02b98dd66ff2c9902f42a`)
prints hexadecimal HRESULTs for missing cuBLAS. A separate correctness
run (`verifyQ`) used that binary, the updated monitor and `--local
--repeat 2 --clients 2 --pairs 1` with the primary baseline as reference.
All 56 option scores in 16 responses and all seven generated results
matched. That run is excluded from the latency measurements.

```powershell
./scripts/cargo-cuda.ps1 -CargoArguments @('build','--locked','--offline','--release','-p','teamy_llm_cli','--jobs','5')
```

The measurement host already has the binaries below. Set `$before`,
`$after` and `$python` for your local environment when reproducing.

```powershell
$env:TEAMY_LLM_SERVICE_CACHE_DIR = Join-Path $env:LOCALAPPDATA 'TeamDman\Teamy-LLM-Service\cache'
$python = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python314\python.exe'
$before = '.validation/perf-20261225-baseline.exe'
$after = '.validation/perf-20261225-guarded.exe'
$prefix = '.validation/qwen-' + [guid]::NewGuid().ToString('N')
$flags = @('--local','--generate','8','--repeat','9','--clients','16','--pairs','6')
$compare = @('--reference',"$prefix-A/report.json")
foreach ($id in 'A','B','C','D') {
    $exe = if ($id -in 'A','D') { $before } else { $after }
    $options = if ($id -eq 'A') { $flags } else { $flags + $compare }
    ./scripts/measure-inference.ps1 -Python $python -Target $exe -Label "$prefix-$id" -Script scripts/benchmark-qwen.py -ReserveMiB 4096 -Parameters $options
}
```

The [runner](../scripts/benchmark-qwen.py) uses an isolated GUID named pipe
and confirms its server PID before stopping it. The default launch uses
`serve --model qwen3.8-27b-uncensored-q4-k-m --context-tokens 2048 --strict --max-concurrent 2 --batch-wait-ms 0 --prefill-tokens 64`.
Clients use `decide --provider qwen --model qwen3.8-27b-uncensored-q4-k-m --device cuda --context-tokens 1024 --strict`.
Generation uses the same model and 1,024-position context, direct mode and
a 120 s timeout. To run without counters, inside the loop use
`& $python -I -B scripts/benchmark-qwen.py --exe $exe --out "$prefix-$id" @options`.

Run only with GPU 0 idle. The monitor rechecks for competing compute during
the run, while standalone Python checks before each local load. WDDM can
hide GPU users. Discard interrupted trials. Use a new output prefix for each
scenario. Before a load the runner requires 21,000 MiB free, at most 25%
utilization and no competing compute process. The first two thresholds
can be adjusted with `--min-free-mib` and `--max-gpu-util` for other hosts.
The separate ongoing reserve values below are specific to this host.

Use these substitutions for the other measurements. The answer and exit
series omits generation and the resident server. Save the primary
`$compare` value before changing prefixes. Append those two arguments
for each of the eight runs in that series. Use a fresh label per run.

| Scenario | Flags passed to `-Parameters` | Reserve MiB | Build order |
|---|---|---:|---|
| First JSON line and exit | `--local --no-daemon --repeat 1` | 4096 | original, final, final, original, twice |
| Decision pairs and image | `--repeat 2 --clients 0 --pairs 9 --batch-wait-ms 25 --tail-grid --vision` | 2048 | before tail change, paired tails |
| Decision pairs, reverse order | `--repeat 1 --clients 0 --pairs 11 --batch-wait-ms 100 --tail-grid` | 2048 | paired tails, before tail change |
| Extended parity grid | `--repeat 1 --clients 0 --pairs 0 --batch-wait-ms 100 --tail-grid --prefill-tokens 128` | 4096 | final, repeat with 256 |
| Prefill timing | `--repeat 9 --clients 0 --pairs 0 --prefill-tokens 128` | 4096 | final, repeat with 256, then 64 |
| Baseline CUDA events | `--local --no-daemon --repeat 5 --diagnose` | 4096 | original only |

For the two 64-token pair controls, use the first run in each grid
as the reference for its second. For each extended parity grid omit
`--reference`. Use that report as the reference for prefill timing at the
same width. For the 64-token prefill timing use the primary baseline
report. Vision needs the matching installed projector. The comparison
immediately before the tail change uses
`.validation/perf-20261225-phase4.exe` (SHA-256
`981192e96d2f87c5a1f18bce04968ba91cf9737d48495d1bad9f9f709a1be15f`).
For a fresh equivalent build, apply the measured changes except the diff
to `crates/teamy_llm_makepad_gguf/src/decision_batch.rs`. The interim
paired-tail control used
`.validation/perf-20261225-tail.exe` (SHA-256
`df3906d1d34354ef90ef2ed4ad7e6ee3ddf8f154d44fe8d2f90787fcf41bfa9f`).
At width 64 the final build has the same batching rule as that control.
Both controls include delayed cuBLAS import, early output and the generation
scheduler changes. For profiling only, start a separate shell with
`$env:TEAMY_GGUF_KERNEL_PROFILE = '1'`. The harness adds detailed logging
and `TEAMY_GGUF_HOST_SPLIT=1`. Use `local.ndjson` for the per-kernel data.
Profiling overhead is excluded from the latency table. For the process-only
control, alternate `& $exe --version` between builds, ten launches each, and
measure spawn through exit with stdout and stderr redirected.

On the measurement host the primary prefix was `.validation/perf-20261225-`
with suffixes `postA`, `postB`, `postC` and `postD2`. The one-shot series used `answerA`
through `answerH`. The controls used `gridA2` / `gridB` and `gridC` / `gridD`.
Use `mmq128post` and `mmq256post` for the extended grids, and `width128`,
`width256` and `width64` for timing.
The GPU guard interrupted earlier attempts. Their partial results were
excluded. The historical log preserves a completed generation command
even when a later daemon test in the same trial was interrupted.

Each `report.json` records actual timings and outputs. Use `decisions`
group `client` for fresh wall times and group `repeat` for `inference_ms`.
`pairs_ms` spans both subprocesses. `initial` and `final` contain reported
daemon memory and scheduling counters. Sibling `.vram.csv` and `.process.csv`
files record board totals and process samples. Earlier
[generation measurements](../PERFORMANCE_BASELINES.md) include exploratory builds.

```powershell
./scripts/cargo-cuda.ps1 -CargoArguments @('test','--release','--locked','--offline','--jobs','4','-p','teamy_llm_cli','-p','teamy_llm_makepad_gguf','-p','teamy_llm_service','--tests','--','--test-threads=1')
./scripts/cargo-cuda.ps1 -CargoArguments @('clippy','--release','--offline','--locked','--jobs','4','-p','teamy_llm_cli','-p','teamy_llm_service','-p','teamy_llm_makepad_gguf','--all-targets','--no-deps','--','-D','warnings')
cargo fmt -p teamy_llm_cli -p teamy_llm_service -p teamy_llm_makepad_gguf -- --check
```
