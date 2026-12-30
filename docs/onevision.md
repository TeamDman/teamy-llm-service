# OneVision 2.5 on Teamy's RTX 4090

Use `video` for **synthetic observations** when a question needs more than one image. The 4B checkpoint fits in BF16. It caught brief color changes that a fixed sampling schedule missed. It also gave stale and invented answers about the latest screen. Do not rely on it as an authoritative monitor. If only the current screen matters, try a reset and send just that screen with the question.

This is an opt-in Windows pilot. Existing `prompt --image`, generation, decision and model-selection defaults are unchanged. A single `video` call owns the GPU until it drains or is cancelled. Each call loads a fresh worker, including calls to a running daemon. Keep `--stream` open and use `"reset"` to clear history without reloading. There is no network listener, live capture or automatic fallback.

## Reproduce on the qualified desktop

Use PowerShell 7 in the existing checkout with Rust 1.96.0, the repository CUDA wrapper, Python 3.14 for the standard-library harness, and the existing rootless Podman 6.0.2 connection and WSL distribution `podman-machine-arch-review`. Check that other GPU work is idle and there is room for staging. An already resident GGUF/Burn runtime blocks video admission. Use a fresh runner without a prewarm selection. `serve` rejects `--onevision-cache` together with `--model` or `--model-dir` before trying to load either model.

```powershell
$python = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python314\python.exe'
$machine = 'podman-machine-arch-review'
podman --connection $machine info --format '{{.Host.Security.Rootless}}'
podman --connection $machine image inspect --format '{{.Id}} {{.Digest}}' localhost/teamy-svg-runtime:dev
podman --connection $machine ps
wsl --distribution $machine --exec grep '^MemAvailable:' /proc/meminfo
nvidia-smi -i 0
Get-PSDrive G,C
./scripts/cargo-cuda.ps1 -CargoArguments @('build','--release','--offline','--locked','-p','teamy_llm_cli','--jobs','3')
& $python -I -S -B scripts/onevision-assets.py verify --with-codec
& $python -I -S -B scripts/onevision-assets.py fixtures --with-codec
```

The approved cache on this machine already has the files. For a nondefault directory, pass `--cache $v` to both Python scripts and `--onevision-cache $v` to the runner. The benchmark's `--cache` always identifies the client-side fixtures. With `--daemon` only the server selects model storage. Only on a missing cache, `& $python -I -S -B scripts/onevision-assets.py fetch --with-codec` requests the exact public files in the lockfiles over HTTPS. The runtime set is 10,617,478,455 bytes. Fetch checks available disk, refuses conflicting files and verifies size and SHA-256 before naming each download. It preserves a corrupt `.part` for inspection and fails closed. Omit `--with-codec` throughout for ordinary screenshot and MP4 experiments without the optional native packer. The local base image is a prerequisite. The script cannot rebuild it or replace it with a public tag.

### Send observations

```powershell
$v = (Resolve-Path '.local\onevision-4b-54305f378a84').Path
$exe = '.\target\release\teamy-llm.exe'
& $exe video --onevision-cache $v --frame "350=$v\fixtures\square.png" --question "What color is the large square?" --output-format json
& $exe video --onevision-cache $v --clip "$v\fixtures\clip-37.mp4" --start-ms 0 --every-ms 500 --phase-ms 250 --question "What is the small ID number? What color circle appeared during the video?" --output-format json
& $exe video --onevision-cache $v --frame "2220=$v\fixtures\screen-2220.png" --frame "2580=$v\fixtures\screen-2580.png" --question "What changed?"
```

The placeholder in `--frame MILLISECONDS=PATH` is the event time, independent of upload or arrival time. `--start-ms` anchors the first presentation of a local H.264 MP4. The worker uses the renderer’s millisecond frame indices for both screenshot and MP4 inputs. The pinned renderer rounds frame labels to tenths of a second. The service keeps full millisecond timestamps in the events. The worker samples the first actual presentation at or after each target, skips missed targets, and reports the frame's time relative to that anchor. It attaches a batch question to the last sampled frame. A standalone question after the video may elicit explicit silence. Images must be static PNG/JPEG. Clips must have one H.264 video stream, no audio or other streams, and strictly increasing presentation times. There is an 8 MiB inline media budget per input and at most 3840 × 2160 decoded pixels per frame.

For a daemon use an unused local endpoint in one terminal. Use the client examples in another and stop only the daemon you started.

```powershell
$pipe = 'local://\\.\pipe\teamy-ov25-pilot'
& $exe serve --address $pipe --onevision-cache $v
# Second terminal, with the same $pipe, $v, $exe and $python
# Test a timer, a lost client and malformed stdin. This keeps the dedicated daemon running.
& $python -I -S -B scripts/benchmark-onevision.py --daemon $pipe --check-disconnect --timeout 15
& $exe video --daemon $pipe --frame "350=$v\fixtures\square.png" --question "What color is the square?"
& $python -I -S -B scripts/benchmark-onevision.py --daemon $pipe --checks-only --frames 4
& $exe stop --address $pipe
```

### Stream, cancel and reset

```powershell
$image = [Convert]::ToBase64String([IO.File]::ReadAllBytes("$v\fixtures\square.png"))
@(
  (@{frame=@{at_ms=350;image=$image;question='What color is the square?'}} | ConvertTo-Json -Compress)
  '"reset"'
  (@{frame=@{at_ms=0;image=$image;question='What shape do you see?'}} | ConvertTo-Json -Compress)
) | & $exe video --onevision-cache $v --stream --output-format json
```

Each stdin line is the same Facet `VideoInput` accepted by the service. A streaming client can keep writing while reading one `VideoEvent` per line from stdout. The benchmark is a working duplex client. Use nondecreasing session-relative integer milliseconds. Stop reading only after `finished` and a successful process exit. Failure can leave partial events. The CLI keeps diagnostics on stderr. The Podman attach process directs guest stderr to the null device, so an inherited diagnostic handle cannot keep a worker lease open. An invalid item can emit `rejected` after `ready`. An unrecoverable backend error can emit `failed` even before `ready`. Both require a fresh session. Check the static error category on stderr. If `[video-cleanup]` appears, shutdown could not be confirmed. Check the runner log for its full worker ID and `podman --connection $machine ps -a --no-trunc` before reusing the GPU. A disconnected or timed-out client might miss the reply. The runner logs that failure independently. Details from guest exceptions may contain media or prompts and stay private.

| Input | Behavior |
| --- | --- |
| `frame` | Supply `at_ms`, base64 `image` and optional `question`. |
| `clip` | Supply `at_ms`, base64 `mp4`, positive `every_ms`, `phase_ms` below the interval, and optional `question`. |
| `canvases` | Supply the window end `at_ms`, integer source `fps`, two equal base64 I+P images, flat row-major `positions` triples of source frame, patch y and patch x, and optional `question`. See `trial` in the harness. |
| `{"question":{"at_ms":500,"text":"What changed?"}}` | Ask at a point in the session. A silent control is a model decision. |
| `{"cancel":{"response":1}}` | Use the live ID from `observed`. Check `cancel-result` and the terminal `cancelled` or an already completed answer. |
| `"reset"` | Drain branches and clear history. Restart the clock if desired. Response IDs continue increasing. |
| EOF | Drain the session, shut down this worker and release VRAM. Ctrl+C and global `--stop-after-duration` cancel the call. |

The local service exposes `TeamyLlmService::with_onevision` and `video_session`. The existing Vox service adds `video` with typed input, event, cancellation and log channels. The first input is `VideoDaemonRequest::Start` carrying config and log filter, followed only by `Input` items. Only the operator supplies the asset root. Clients send media bytes, never server file paths or container commands.

Local CLI upload queues hold two items each, local event delivery holds 16 and the Vox client requests two credits. Input records are limited to 15 MiB within the 16 MiB transport. The worker waits for each prefill before accepting the next observation. Two response branches can be active. New branches beyond capacity cancel the oldest. Cancellations in the observation stream follow previously queued inputs, including the current clip. Whole-session cancellation uses an independent channel.

The default window is eight visual frames. Exceeding it triggers reference replay targeting half the window. The source and one control token must leave room for each answer (default 64, maximum context 4096). I+P needs at least four frames. The code also checks the actual tokenizer count on replay and rejects an overrun. The 4096-token ceiling bounds this tested BF16 profile. The checkpoint’s larger contexts remain unqualified. A branch receives a copy of the source cache. Completed, untruncated answers become memory for a later input. Cancelled and truncated answers do not. The Transformers backend interleaves prefill and token generation on one model executor. It does not run two CUDA kernels in parallel by design.

## Measurements on 2026-12-25

Windows 10.0.26300, Ryzen 9 5950X (32 logical processors), 64 GiB system memory, WSL 32 GiB, RTX 4090 (24,564 MiB), NVIDIA 617.42. Release CLI, Transformers SDPA, greedy controls and decoding, BF16 weights fully on CUDA. The 4B label covers a checkpoint with 5,253,089,792 total parameters. Three safetensors shards occupy 10,506,271,312 bytes. No vLLM or optional fused linear-attention extension was installed. The worker used the available Torch fallback.

```powershell
& $python -I -S -B scripts/benchmark-onevision.py --frames 8 --with-codec --repeats 4
& $python -I -S -B scripts/benchmark-onevision.py --frames 4 --checks-only
# Add --require-latest to return failure on a current-screen quality miss.
```

The first command used one worker from 18:42 to 18:46 Toronto time. The timing run preceded the final changes to teardown, error handling, input validation and the additional burst probe. It emitted fixture hashes, lifecycle checks, every answer and a timing summary as JSON lines. Cold process to `ready` took 59.069 s. Guest startup accounted for 53.766 s including 41.001 s staging and verifying the files. OS caches were left intact. The first square question took 3.005 s to its first fragment. The second took 0.384 s.

The benchmark used 48 warm requests across three different two-second clips, four repetitions and four modes, rotating the mode order on every pass. Each clip shows a small white ID on a quiet dark panel at 576 × 336. ID 37 flashes red at 12 fps, ID 82 flashes yellow at 24 fps and ID 54 has no circle at 12 fps. Both flashes start at 1.25 s and last 1/6 s. The generator verifies every presentation timestamp and center pixel after H.264 decoding. The sample contains only three distinct scenes and one positive flash phase.

| Mode | Source tokens | Prefill ms | First text ms | Wall ms | Decode tok/s | Flash color | Correct absence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PNG, 2 fps from zero | 483 | 1321 / 1808 | 1413 / 1901 | 3014 / 3926 | 15.02 | 0/8 | 0/4 |
| PNG, 2 fps from 250 ms | 484 | 1375 / 1708 | 1494 / 1791 | 3280 / 3873 | 13.91 | 8/8 | 0/4 |
| MP4, 2 fps from zero | 483 | 1529 / 2142 | 1614 / 2223 | 3303 / 4051 | 13.94 | 0/8 | 0/4 |
| Prepacked I+P, two windows | 469 | 776 / 1123 | 888 / 1215 | 2505 / 2793 | 14.02 | 8/8 | 4/4 |

Each latency cell shows p50 / nearest-rank p95 over 12 requests. Here p95 is the maximum. All modes read the ID correctly 12/12 and used 336 visual tokens with a 4096-token context, 48 answer tokens reserved plus one control token. There was no truncation. Decode rate is median body tokens after the first divided by worker time between first and last token. Prefill sums worker observation times, including rendering and control selection. Wall time includes upload, observation, decoding, answer and reset receipt. The two PNG schedules and I+P use precomputed inputs. Only the MP4 row includes live video decoding. CPU preparation is separate.

* Prepacked I+P lowered median prefill 41.2%, first text 37.1% and wall time 16.9% against the unshifted PNG baseline. It was quicker in all 12 matched pairs. This compares two observations to four. Shorter answers (18–22 versus 24 tokens) also contributed. It does not isolate kernel speed or establish a general quality advantage.
* The live MP4 and unshifted PNG answers matched exactly in all 12 pairs. They reported a blue circle even when no circle was present. The 250 ms phase sampled the flashes directly, but still invented a blue circle on the negative case. `trial` records raw model answers alongside simple ID and color checks.
* The standalone CPU codec call for the timing run took 448 ms on first use and 54–117 ms on the next eight calls across three clips. Regenerating the clips for the later check took 510 ms and 56–124 ms respectively with identical MP4 hashes. These times exclude sandbox startup, module imports, PNG serialization and transport. No live bitstream-to-answer latency for this strategy was measured.
* Torch allocated 10,019 MiB at readiness. Per-trial maximum allocated was 10,148 MiB for sampled frames and 10,196 MiB for I+P. The allocator reserved up to 10,594 MiB. Windows sampling (273 observations across startup, probes and teardown) saw 12,292 MiB peak device use including the desktop and 51% maximum busy. Short spikes can be missed. The post-run check showed 1,228 MiB in use.

I rechecked all four modes three times with `& $python -I -S -B scripts/benchmark-onevision.py --with-codec --frames 8 --repeats 1 --timeout 240`. All three 12-request checks matched the first repetition of the 48-request run on raw answers, observation timestamps and source, visual and output token counts. Recency remained at 3/5. The extra runs are separate from the table.

* On build `33c387064e38` the worker took 50.699 s to become ready, including 31.989 s staging. The burst delivered 13 observations, compacted once to four and saw 921 source tokens at most. Peak Torch allocation reached 10,378 MiB. The board peaked at 12,559 MiB.
* On build `73da2e5a1f70` the worker took 58.596 s to become ready, including 37.441 s staging. A screenshot completed 916 ms before the first answer ended and logical cancellation took 1.72 ms. Board usage peaked at 12,561 MiB. After exit it returned to 1,259 MiB.
* On build `41f7fa6cfd02`, the worker took 44.260 s to become ready, including 31.244 s staging. Another observation finished 672 ms before the first answer ended. Logical cancellation took 1.55 ms. The 13-screen burst peaked at 921 source tokens and 10,378 MiB Torch allocation. Board use peaked at 11,923 MiB and fell to 621 MiB. Median wall times for unshifted, shifted, MP4 and I+P were 3,088, 2,993, 2,612 and 2,255 ms. I+P won two of the three pairs against unshifted PNG and was 5 ms slower on ID 82.

### Observation and answer lifecycle

The client sent a new screenshot after the first text fragment of a blue-square answer. The new observation completed 684 ms after that fragment and 738 ms **before** the answer finished. Cancelling the second answer after its first fragment took 1.97 ms to the cancelled event. No later fragments or answer for that ID were accepted. This measures logical cancellation. An in-flight GPU kernel may still finish. The single model executor orders the next call behind it.

The burst replay used times 0, 83, 900, 913, 2220 and 2580 ms. On the last screen (92, purple), both question variants failed after the earlier observations. With an eight-frame window there was no compaction and the model returned 73 green and 67 yellow. With four frames it compacted to two at 2220 ms and returned 67 yellow twice. The isolated last frame with the same question and timestamp was correct, as were the two follow-ups after the blue-square probes. The current-screen quality gate therefore failed at 3/5 despite successful transport. Elapsed media time is independent of input cadence. This test does not demonstrate real-time capture at the source frame rate.

In a separate local release run with `--frames 4 --checks-only`, the harness kept two later inputs in flight across a 13-screen burst. Four new observations completed before the first answer ended. All 13 arrived in order. Three compactions retained two frames each, the largest source had 504 tokens and peak Torch allocation was 10,260 MiB.

I repeated the startup and cancellation tests against a dedicated named-pipe daemon on build `41f7fa6cfd02`. A competing client received `[video-busy]` in 34 ms. The following checks used `--check-disconnect --timeout 15`. The worker checks are polling bounds measured from client exit. All three clients exited with status 1.

| Trigger during staging | Client exit from launch | Worker status after exit |
| --- | ---: | --- |
| 15 s timer | 15.912 s | Gone at first check, 306 ms |
| Terminated test client | 5.401 s | Present at 434 ms, gone by 1.010 s |
| Invalid stdin at 5.565 s | 6.221 s | Gone at first check, 388 ms |

The invalid-input client printed `[invalid-input]` without echoing its marker. None of the clients emitted a readiness event. The same daemon then rejected a malformed canvas. A subsequent `--frames 4 --checks-only` run hit the 4 GiB GPU reserve during startup and was excluded. The service stopped its worker and the test daemon exited cleanly. After exit, a separate device sample still showed 15,825 MiB used and 95% utilization. After the board returned to idle, a fresh daemon passed the transport and lifecycle checks with the same settings. It was ready in 40.386 s. A later observation completed 765 ms before the first answer ended and logical cancellation took 1.70 ms. All 13 burst observations arrived in order, four before the first answer ended. Three compactions held the maximum source length to 504 tokens. Peak Torch allocation was 10,260 MiB. Recency remained 3/5. The daemon exited cleanly on `stop`.

I paired the pre-video binary from the [Qwen measurements](qwen-performance.md) with the current pilot build in both client/server orders. `status --address $pipe` reported the expected server PID each way. The new `video --daemon` command against the old daemon exited 1 in 40 ms with no stdout and no fallback. These checks did not run generation across versions. On a current daemon started without `--onevision-cache`, both single-frame and streaming calls returned `[video-disabled]`. A client supplying a cache path to that daemon received `[invalid-input]`. Each rejection returned exit 1, wrote no stdout and left `status` responsive.

The batch `--frame` example reported blue at 350 ms. The `--clip` example observed 250, 750, 1250 and 1750 ms, then returned “37 red”. The following deliberate failures each returned exit status 1 with a typed rejection and no `finished` event. They exercise the real model context, presentation clock and decoder respectively. Each starts a fresh worker.

```powershell
& $exe video --onevision-cache $v --frame "350=$v\fixtures\square.png" --question "What color is this?" --context-tokens 128 --answer-tokens 48 --output-format json
& $exe video --onevision-cache $v --frame "350=$v\fixtures\square.png" --frame "300=$v\fixtures\screen-0.png" --output-format json
'{"frame":{"at_ms":0,"image":"iVBORw0KGgo=","question":"What color?"}}' | & $exe video --onevision-cache $v --stream --output-format json
```

The rejection harness checks that the CLI exits unsuccessfully with `invalid-media`, a reviewed `[video-media]` diagnostic, no caller text in stderr, no answer and no `finished`. Each observed CLI exit code was 1. The harness exits successfully only when it verifies the expected failure.

* The truncated MP4 and future-frame cases each put 32 valid clips after the invalid record. Only `ready` and `rejected` arrived. The local MP4 check offered 289,111 bytes. The named-pipe canvas check offered 325,540 bytes with intact 3×3 blocks and source time one frame beyond the window.
* `--check-rejection last` put a duplicated patch in a valid-time canvas at EOF. The CLI accepted one preceding silent screenshot, then rejected the bad layout. Both canvas checks use the synthetic I+P fixtures.

```powershell
# Run locally with no daemon active
& $python -I -S -B scripts/benchmark-onevision.py --cache $v --timeout 150 --check-rejection mp4
& $python -I -S -B scripts/benchmark-onevision.py --cache $v --timeout 150 --check-rejection last
# Now start the opted-in daemon above in another terminal and use fixtures generated with --with-codec
& $python -I -S -B scripts/benchmark-onevision.py --cache $v --daemon $pipe --timeout 150 --check-rejection grid
```

For the Rust regression suite and lints use the following commands with no other local runner active.

```powershell
cargo fmt -p teamy_llm_service -p teamy_llm_cli -- --check
./scripts/cargo-cuda.ps1 -CargoArguments @('clippy','--release','--offline','--locked','-p','teamy_llm_cli','-p','teamy_llm_service','--all-targets','--no-deps','--jobs','3','--','-D','warnings')
./scripts/cargo-cuda.ps1 -CargoArguments @('test','--release','--locked','--offline','-p','teamy_llm_cli','-p','teamy_llm_service','-p','teamy_llm_core','-p','teamy_llm_makepad_gguf','--jobs','3','--tests','--','--test-threads=1')
```

All 408 enabled unit and integration tests in these four packages passed. The shutdown tests inject a failed worker stop without leaving a live worker behind. They verify that the reviewed cleanup diagnostic survives cancellation and an earlier rejection. Further tests cover a poisoned GPU lock, a broken upload with incomplete output, malformed events, and event-credit release when input parsing fails. The service also passed the check with Vox disabled using `./scripts/cargo-cuda.ps1 -CargoArguments @('check','--release','--offline','--locked','-p','teamy_llm_service','--no-default-features','--jobs','2')`.

### Existing Qwen callers

I repeated the [synthetic Qwen control](qwen-performance.md#reproduction) on build `33c387064e38`, using its own private daemon. All 15 decision results (56 option scores and probabilities) matched the earlier `gridA2` image control exactly. The two blue-square probes each used 49 image tokens. The 13 non-image results also matched the pre-video `verifyQ` binary’s report. All seven generated results matched both references including prompt, token IDs and text. Peak board use was 21,101 MiB on Qwen and fell to 1,257 MiB. A first attempt stopped at 3,070 MiB free under a 3,072 MiB floor and is excluded. The completed run used the existing image control’s 2,048 MiB reserve and 25 ms pairing setting.

The same control passed again on build `41f7fa6cfd02`. All 15 decisions were correct. The 56 scores and probabilities and seven generation results matched exactly. Both image probes used 49 visual tokens. Peak board use was 20,175 MiB over 325 samples, falling to 621 MiB afterwards. This run measured correctness. The concurrent pair did not record a shared prefill step, so it provides no new batching speed measurement.

On the measurement host use the existing reference, a new output label and an idle GPU. For a different host first reproduce the reference per the Qwen guide.

```powershell
$env:TEAMY_LLM_SERVICE_CACHE_DIR = Join-Path $env:LOCALAPPDATA 'TeamDman\Teamy-LLM-Service\cache'
$label = '.validation/ov25-image-' + [guid]::NewGuid().ToString('N')
$flags = @('--repeat','1','--clients','0','--pairs','1','--vision','--batch-wait-ms','25','--reference','.validation/perf-20261225-gridA2/report.json')
./scripts/measure-inference.ps1 -Python $python -Target $exe -Label $label -Script scripts/benchmark-qwen.py -ReserveMiB 2048 -Parameters $flags
```

### Evidence on the measurement host

The ignored `.validation` directory holds synthetic JSONL output. `ov25-bench2.jsonl` backs the 48-request table. `ov25-rdo6.jsonl` and `ov25-rdo7.jsonl` are the subsequent single-repetition checks, `ov25-daemon7.jsonl` records the pipe lifecycle and `ov25-badlast7.jsonl` records the final-input rejection. The latest checks on build `41f7fa6cfd02` are `ov25-daemon8.jsonl` (startup, grid rejection and the interrupted check), `ov25-recovery8.jsonl` (four-frame retry) and `ov25-rdo8.jsonl` (eight-frame repeat). The two Qwen reports are `ov25-imageQ6/report.json` and `ov25-imageQ8/report.json`. The release binary SHA-256 prefix was `33c387064e38` for the first Qwen and 12-request checks, then `73da2e5a1f70` for the next video checks. Builds embed version metadata. Rebuilding can change the executable hash.

## Runtime and source provenance

* The [upstream training framework](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5) is a source reference only. [Yuwei Niu’s 27 December 2026 explanation](https://x.com/purshow04/status/2137216953060348190) describes causal peak-canvas allocation and concurrent perception and response generation.
  * [Figure 8 of the paper](https://arxiv.org/html/2612.38897v1) reports medians over three runs on a single 80 GB A800. At 1 fps during a 2,048-token response, the 9B model’s peak frame delay fell from 25.2 s with serial processing to 187 ms with fork-and-commit. For 128-token responses, fork-and-commit had zero late frames through 15 fps. A frame counted as late if its delay exceeded one frame interval.
  * The RTX 4090 measurements above use the 4B model. To assess desktop observation, test rapidly changing synthetic screen IDs during long replies, record frame age, exercise cancellation and check current-screen accuracy alongside delay.
* [Paper](https://arxiv.org/html/2612.38897v1) and [project](https://evolvinglmms-lab.github.io/LLaVA-OneVision-2.5/) describe peak-canvas allocation and fork-and-commit. This implementation exercises the [published 4B streaming preset](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct/tree/54305f378a844a222ee0cbff9c251c5ca262951c) with the [pinned reference runtime](https://github.com/Kagura-0001/onevision-streaming/tree/09163ce900941a23f92d77f838a95e07afd1b03c). `CodecConfig(strategy="rdo", pixel_budget=258048, p_canvases=1)` produces an anchor and one packed canvas per second. The offline adaptive window allocator and throughput claims from other hardware remain unqualified.
* [Runtime lock](../python/onevision.lock.json) pins all 40 runtime files, including the checkpoint's Python code, reference sources, Transformers 5.9.0, Accelerate 1.16.0, PyAV 19.1.0 and headless OpenCV 4.11.0.86. The pre-existing local image `localhost/teamy-svg-runtime:dev` supplies Python 3.12.3, Torch 2.11.0+cu128, torchvision 0.26.0+cu128 and dependencies under `/opt/svg/vendor`. Both the service and the CPU fixture generator use the immutable image ID and check its manifest digest. The tag is only a locator.
* [Codec fixture lock](../python/onevision-codec.lock.json) isolates Python 3.11.18, NumPy 1.26.4 and the upstream-recommended TestPyPI `codec-video-prep==0.3.0` wheel. Its native `read_video_stream` entry point was absent from the [inspected main source](https://github.com/YunyaoYan/codec-video-prep/tree/181251fea3eb07938afb4134818e8b108ff2837d). [PR 7](https://github.com/YunyaoYan/codec-video-prep/pull/7) was a different build. The wheel is pinned but its native source correspondence is unverified. It runs only on generated synthetic clips in a separate offline CPU container with no GPU, model, home or project mounts. Keep it out of the service.
* Rust uses the existing locked `base64` 0.22.1 for inline media and `xml-rs` 0.8.28 to distinguish WDDM graphics clients from compute processes in NVIDIA XML. Both versions were already in the workspace lock, were not yanked and had long-lived upstream projects with substantial crates.io adoption. No Rust registry update was needed.

The service checks the rootless connection, device 0 and assigned Podman devices before admission. It reserves 4 GiB for the desktop beyond Torch's 70% ceiling, checks WSL available memory and monitors during the session. A missing or ambiguous driver directory prevents startup. The pilot requires 14 GiB of available WSL RAM for the staging copy and loader. It checks utilization up to 25% at admission and requires a 4 GiB device reserve throughout. These conservative limits apply to the qualified single-GPU desktop. Windows can miss separate WSL compute sessions, so coordinate large jobs. The GPU guest runs without networking, capabilities, host credentials, a writable image or privilege elevation. It receives only `/dev/dxg`, selected read-only driver files and individual read-only assets. Three readers hash the exact private tmpfs copies before loading. Decoding runs in the guest. The CLI uses bounded input records, loads no third-party model code on Windows and never echoes raw guest stderr.

A native Rust implementation would need checkpoint-compatible resize, 16-pixel patches and 3×3 merging, training-order positions, time labels and 3D M-RoPE. It would also need Qwen3.5 attention and recurrent state cloning, control-token selection, archive replay and branch cancellation and commit parity. Compare positions, tokens, logits, branch lifetimes and final answers against the pinned worker before changing providers.
