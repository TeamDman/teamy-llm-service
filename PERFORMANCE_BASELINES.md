# Performance baselines

This log tracks release-build generation measurements for later comparison and plotting. Append one
row for every completed benchmark run; do not overwrite earlier measurements.

| Datetime (America/Toronto) | Mode | TTFT (s) | Completion (s) | Tokens/s | Comment |
| --- | --- | ---: | ---: | ---: | --- |
| 2026-07-13T23:08:53-04:00 | direct | 43.263 | 84.837 | 4.811 | Release build, process-cold, `Why is the sky blue?`, 200-token cap, commit `5605696`. Timestamp recorded when this log was created immediately after the measurement. |
| 2026-07-13T23:08:53-04:00 | thinking | 40.846 | 82.476 | 4.804 | Release build, process-cold, `Why is the sky blue?`, 200-token cap, commit `5605696`. Timestamp recorded when this log was created immediately after the measurement. |
| 2026-07-14T00:01:53-04:00 | direct | 39.541 | 88.466 | 4.088 | Release build, process-cold, `Why is the sky blue?`, 200-token cap. CUDA lm-head argmax experiment based on `2e4b4cb`; token oracle matched but the implementation was reverted after this regression. Timestamp logged shortly after the run. |
| 2026-07-14T00:01:53-04:00 | thinking | 42.133 | 89.392 | 4.232 | Release build, process-cold, `Why is the sky blue?`, 200-token cap. CUDA lm-head argmax experiment based on `2e4b4cb`; token oracle matched but the implementation was reverted after this regression. Timestamp logged shortly after the run. |
| 2026-07-18T12:54:52-04:00 | direct | 29.873 | 62.770 | 6.079 | Release build, process-cold, `Why is the sky blue?`, 200-token cap (ended at cap), model `qwopus-3.5-9b-coder-q4-k-m`. CUDA-resident hidden-state bridge working tree based on `71faafd`; 16-token CUDA oracle matched before this run. |
| 2026-07-18T12:54:52-04:00 | thinking | 29.672 | 63.826 | 5.856 | Release build, process-cold, `Why is the sky blue?`, 200-token cap (ended at cap), model `qwopus-3.5-9b-coder-q4-k-m`. CUDA-resident hidden-state bridge working tree based on `71faafd`; 16-token CUDA oracle matched before this run. |
| 2026-07-18T13:32:35-04:00 | direct | 29.100 | 55.854 | 7.475 | Release build, process-cold, `Why is the sky blue?`, 200-token cap (ended at cap), model `qwopus-3.5-9b-coder-q4-k-m`. Fused linear-attention input-projection working tree based on `9e7f017`; 16-token CUDA oracle matched before this run. |
| 2026-07-18T13:32:35-04:00 | thinking | 36.257 | 62.829 | 7.527 | Release build, process-cold, `Why is the sky blue?`, 200-token cap (ended at cap), model `qwopus-3.5-9b-coder-q4-k-m`. Fused linear-attention input-projection working tree based on `9e7f017`; 16-token CUDA oracle matched before this run. |
| 2026-07-18T15:25:44-04:00 | direct | 36.437 | 62.653 | 7.629 | Release build, process-cold, `Why is the sky blue?`, 200-token cap (ended at cap), model `qwopus-3.5-9b-coder-q4-k-m`. Device-hidden lm-head handoff working tree based on `9161878`; 16-token CUDA oracle matched before this run. Timestamp logged after the paired runs. |
| 2026-07-18T15:25:44-04:00 | thinking | 27.405 | 53.126 | 7.776 | Release build, process-cold, `Why is the sky blue?`, 200-token cap (ended at cap), model `qwopus-3.5-9b-coder-q4-k-m`. Device-hidden lm-head handoff working tree based on `9161878`; 16-token CUDA oracle matched before this run. Timestamp logged after the paired runs. |

## Measurement conventions

- Run a release build with a fixed prompt and token cap, for example:
  `cargo run --release -p teamy_llm_cli -- benchmark --no-thinking --max-new-tokens 200 --timeout-ms 600000`
  or replace `--no-thinking` with `--thinking`.
- TTFT starts when the generation request is submitted. It includes CUDA validation, model
  initialization, prompt processing, and the first decode step.
- Completion is the time from request submission to the final generated token. Record whether the
  run ended at the token cap or EOS in the comment.
- Tokens/s is post-first-token decode throughput: generated token count divided by the duration
  from the first token to completion.
- Put the Git commit, build profile, model, prompt/token cap, cache state, and any material
  environmental change in the comment. Use ISO 8601 timestamps with the UTC offset.

## Qwen release CLI on 2026-12-25

Each row below is a completed `doctor benchmark` invocation. Time is the
first process sample for that invocation on the shared RTX 4090. The first
request in the process is followed by the stated number of resident
repeats. The exact queue prompt was “In three concise sentences, explain
why a queue can decouple two programs.” All runs used
`--model qwen3.8-27b-uncensored-q4-k-m --no-thinking --strict --context-tokens 1024 --max-new-tokens 24 --timeout-ms 120000`.
The current command reports `(token count - 1) / (completion - first token)`
for decode throughput. All runs used local weights with the normal Windows
filesystem cache. See [measurements and reproducible commands](docs/qwen-performance.md).

| Datetime (America/Toronto) | Mode | TTFT (s) | Completion (s) | Tokens/s | Comment |
| --- | --- | ---: | ---: | ---: | --- |
| 2026-12-25T05:53:33-05:00 | direct | 4.511 | 5.018 | 45.365 | Release base1 from `2f01695`, original pilot, CLI SHA-256 prefix `e83c4d2039d5`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 5 warm medians 0.191 s / 0.713 s / 44.293 tok/s. |
| 2026-12-25T06:09:44-05:00 | direct | 7.650 | 8.217 | 40.550 | Release delay from `2f01695`, DLL pilot, CLI SHA-256 prefix `eb406f5704e1`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 5 warm medians 0.203 s / 0.777 s / 41.038 tok/s. |
| 2026-12-25T06:18:23-05:00 | direct | 4.927 | 5.439 | 44.932 | Release phase1 from `2f01695`, scheduler pilot, CLI SHA-256 prefix `2029e45f6c7e`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 5 warm medians 0.192 s / 0.686 s / 46.301 tok/s. |
| 2026-12-25T06:31:09-05:00 | direct | 10.222 | 10.758 | 42.900 | Release b2 from `2f01695`, expanded fixtures, original, CLI SHA-256 prefix `e83c4d2039d5`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 7 warm medians 0.202 s / 0.744 s / 42.076 tok/s. |
| 2026-12-25T07:01:07-05:00 | direct | 5.688 | 6.185 | 46.256 | Release realA from `2f01695`, control series, original, CLI SHA-256 prefix `e83c4d2039d5`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 7 warm medians 0.187 s / 0.698 s / 45.345 tok/s. |
| 2026-12-25T07:02:34-05:00 | direct | 5.798 | 6.335 | 42.856 | Release realB from `2f01695`, before tail batching, CLI SHA-256 prefix `981192e96d2f`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 7 warm medians 0.168 s / 0.700 s / 43.259 tok/s. |
| 2026-12-25T07:03:57-05:00 | direct | 5.683 | 6.201 | 44.361 | Release realC from `2f01695`, before tail batching, CLI SHA-256 prefix `981192e96d2f`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 7 warm medians 0.168 s / 0.691 s / 44.419 tok/s. |
| 2026-12-25T07:05:18-05:00 | direct | 5.613 | 6.129 | 44.520 | Release realD from `2f01695`, control series, original, CLI SHA-256 prefix `e83c4d2039d5`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 7 warm medians 0.188 s / 0.703 s / 44.572 tok/s. |
| 2026-12-25T07:21:51-05:00 | direct | 4.617 | 5.118 | 45.941 | Release mainA from `2f01695`, original, CLI SHA-256 prefix `e83c4d2039d5`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 7 warm medians 0.187 s / 0.688 s / 45.891 tok/s. |
| 2026-12-25T07:25:06-05:00 | direct | 5.461 | 6.000 | 42.621 | Release mainB2 from `2f01695`, paired tails, CLI SHA-256 prefix `df3906d1d343`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Later daemon run interrupted, excluded from pooled results. Next 7 warm medians 0.166 s / 0.687 s / 44.671 tok/s. |
| 2026-12-25T07:29:27-05:00 | direct | 5.248 | 5.780 | 43.237 | Release mainB3 from `2f01695`, paired tails, CLI SHA-256 prefix `df3906d1d343`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 7 warm medians 0.166 s / 0.687 s / 44.349 tok/s. |
| 2026-12-25T07:30:45-05:00 | direct | 4.603 | 5.119 | 44.636 | Release mainC from `2f01695`, paired tails, CLI SHA-256 prefix `df3906d1d343`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 7 warm medians 0.165 s / 0.659 s / 46.401 tok/s. |
| 2026-12-25T07:32:17-05:00 | direct | 4.842 | 5.336 | 46.566 | Release mainD from `2f01695`, original, CLI SHA-256 prefix `e83c4d2039d5`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 7 warm medians 0.187 s / 0.699 s / 44.924 tok/s. |
| 2026-12-25T07:52:40-05:00 | direct | 4.703 | 5.212 | 45.129 | Release postA from `2f01695`, original, CLI SHA-256 prefix `e83c4d2039d5`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 7 warm medians 0.186 s / 0.687 s / 45.979 tok/s. |
| 2026-12-25T07:55:40-05:00 | direct | 5.275 | 5.797 | 44.055 | Release postB from `2f01695`, tile guard, CLI SHA-256 prefix `518268bd87f2`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 7 warm medians 0.167 s / 0.682 s / 44.743 tok/s. |
| 2026-12-25T07:56:57-05:00 | direct | 4.896 | 5.423 | 43.586 | Release postC from `2f01695`, tile guard, CLI SHA-256 prefix `518268bd87f2`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 7 warm medians 0.165 s / 0.674 s / 45.233 tok/s. |
| 2026-12-25T07:58:57-05:00 | direct | 5.113 | 5.619 | 45.442 | Release postD2 from `2f01695`, original, CLI SHA-256 prefix `e83c4d2039d5`. Qwen3.8 27B Q4_K_M, queue prompt, process-cold at 24-token cap. Next 7 warm medians 0.189 s / 0.700 s / 45.072 tok/s. |

## OneVision 2.5 synthetic observations on 2026-12-25

These are separate session benchmarks on the RTX 4090. See [the exact inputs,
metric boundaries, per-mode p95s and limitations](docs/onevision.md#measurements-on-2026-12-25).
The rows show the medians for the phase-zero and I+P conditions in each invocation.
Each input consumed 336 visual tokens. I+P latency excludes the separate CPU packer.

| Toronto time | Invocation | Observations compared | Warm wall ms | Comments |
| --- | --- | --- | ---: | --- |
| 18:28 | Initial streaming run, 27 trials | Live MP4 / prepacked I+P | 3775 / 2472 | 9 per condition. Only the MP4 path decoded the clip during timing. |
| 18:42 | Matched streaming run, 48 trials | Predecoded 2 fps PNG / prepacked I+P | 3014 / 2505 | 12 per condition. Rotated 4 ways with shifted sampling and live MP4. Both read every ID. |
| 19:18 | Updated validation and cancellation, 12 trials | Predecoded 2 fps PNG / prepacked I+P | 3078 / 2229 | 3 per condition, same four modes. Raw answers matched the first pass of the 48-trial run. |
| 19:37 | Teardown and cancellation check, 12 trials | Predecoded 2 fps PNG / prepacked I+P | 2813 / 2226 | 3 per condition. Raw answers matched the first pass of the 48-trial run. |
| 20:02 | Worker ownership and failure diagnostics, 12 trials | Predecoded 2 fps PNG / prepacked I+P | 3088 / 2255 | 3 per condition. All answers matched the first pass. I+P was faster on 2 of the 3 pairs. |

Each of these five runs used the same three synthetic clips in one loaded worker. They do not establish
general video accuracy or continuous 30 fps throughput.
