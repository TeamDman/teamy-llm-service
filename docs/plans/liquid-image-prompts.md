# Liquid image prompts

Plan status: Complete. Last updated: 2026-10-03.
Implementation root: this workspace. Review source: Liquid image proposal revision 2
and the accepted mobile-chat proposal. Status: `[ ]` pending, `[~]` active, `[x]` proven.
Update each task and its evidence together. Root owns Cargo/GPU validation; independent
renderer, adapter and preparation work share disjoint files.

## User guidance and intent audit

| ID | Confirmed guidance | Implementation/validation |
| --- | --- | --- |
| U1 | Use Liquid, as SFM and Cloud Terrastodon already do | A: pinned 0.26.11 renderer and direct Facet context |
| U2 | Image tags directly contain quoted paths; remove image-name indirection | A/C: direct-path CLI, preview and file acquisition |
| U3 | Image position must mean its position in model input | B/D: ordered parts, image boundaries, spatial positions and context counts |
| U4 | Inline, file and stdin templates; no mandatory JSON | C: CLI flags and invocation tests |
| U5 | Preserve literal inserted values and plain prompts | A/C/D: no reparse, text baseline, Julia unchanged |
| U6 | Render before opening images or using GPU; inspectable preview | A/C: render-only path never acquires images |
| U7 | Reuse Makepad CUDA, tracing, cancellation and resident execution | B/D: device verification, projector cache and bounded transport |
| U8 | Document verified behaviour by purpose and validate performance | E: teamy-docs and cold/resident captures |

Intent audit 2026-10-03: extraction mapped the available Liquid request, direct-path
correction and accepted chat proposal to U1–U8. Traceability maps each to A–E below.
Adversarial pass preserved quoted paths, invocation-directory resolution, no image
names, no implicit reparsing, text-only Julia, and preview-before-image-acquisition.
Earlier unrelated repository-organisation work is outside this implementation.

## Established foundation and decisions

Text generation, Julia decisions, resident Vox transport and text timing baselines
already exist. Do not reopen numerical text optimisations or alter unrelated user
files. Use Liquid 0.26.11. Use the current pinned Qwen language model and matching
projector revision. Client resolves local image paths and sends bounded encoded
PNG/JPEG bytes in versioned ordered content; the server never resolves RPC paths.
Keep user_prompt for legacy text callers. Mixed input and user_prompt are mutually
exclusive. Initial bounds: 4 images, 8 MiB each, 16 MiB total; decode limits apply
before GPU work. Projector setup is additive to existing language artifacts.

## [x] A. Typed Liquid rendering

Work: isolated `teamy_llm_prompt` crate; direct-path image tag; bounded typed output;
selected Liquid constructs; literal values; isolated per-render collectors.
Reject capture/ifchanged/partials initially. No sentinel parsing or file reads.
Evidence 2026-10-03: all 19 renderer tests and 11 core contract tests passed.
Validation: `cargo test -p teamy_llm_prompt`; exact ordered parts, skipped branches,
paths with spaces, repeated paths, forbidden constructs, limits and concurrent renders.
Complete when all promised grammar/order/error behaviours are proven.

## [x] B. Projector and CUDA foundation (parallel with A)

Work: pinned additive mmproj preparation and identity; same-device CUDA vision
tower; bounded graph cache; cancellable mixed text/image prefill. Preserve text fast path.
Validation: focused artifact/context tests, actual pinned artifact inspection,
hand-derived preprocessing/spatial-position fixtures and GPU memory capture.
Complete when identity and mixed-prefill APIs are correct and memory fit is measured.
Evidence: exact pinned SHA verified before parsing/loading; additive preparation
passed on the managed language model. The artifact contains BF16 tensors despite
its f16 filename. Vision-only loading expands them losslessly to F32, using CUDA
F32 GEMM without changing the language weights. All 65,536 BF16 bit patterns are
tested. Peak observed whole-device memory was 21,688 MiB out of 24,564 MiB,
including an approximately 1,857 MiB baseline from other uses.

## [x] C. CLI and content contract

Work: --template/--template-file/--var/--render-only; bounded stdin; versioned preview;
typed generation content; local image byte acquisition after successful rendering.
Evidence 2026-10-03: release CLI inline/file/stdin previews passed, including
missing paths/model, literal variables, skipped branches and rejection cases.
Validation: CLI parsing/help, inline/file/stdin, render-only missing-image success,
malformed template no reads, real PNG/JPEG input and nonzero errors.
Complete when preview and generation invoke the same ordered content contract.

## [x] D. End-to-end local and resident generation (joins A/B/C)

Work: decode/normalize/vision/projector/image embedding placement, correct context,
token identity, cancellation and first-visible-output tracing. Reject other adapters' images.
Validation: CUDA one-image question and two-image comparison; swapped order;
missing/invalid/oversized images; cancellation; resident protocol; text and Julia regression.
Complete when controlled answers and reference fixtures support the stated behaviour;
independent numerical embedding parity is a separate qualification, not a claimed result.
Evidence: PNG red square and JPEG blue circle identified correctly; two-image
answers follow order and reverse when images are swapped. Counts are 49 positions
per 224x224 image. A 768x512 non-square fixture correctly identifies a red square
on the left and a blue circle on the right, using 384 image positions. Resident
requests reuse one vision tower. A 150 ms cancellation fails clearly, then image
and text requests recover. Missing files, PPM, drive-relative paths, legacy-provider
images and context overflow fail clearly. Legacy Qwopus text and Julia CUDA decisions
also passed their actual CLI regression invocations.

## [x] E. Documentation and performance

Work: purpose-based teamy-docs image input/Liquid sections; help/README; source references;
measure cold weights, warm disk and resident image latency, stage times and peak VRAM.
Validation: workspace focused tests, clippy/fmt, actual release CLI invocations;
teamy-docs build/link checks. Record exact build/artifact identities with local captures.
Complete when docs agree with tested code and performance limitations are stated honestly.

## Support and remaining gates

| Target | Support | Proof |
| --- | --- | --- |
| Orca Q4_K_M on Windows CUDA | implemented | ordered local/resident image runs and reference fixtures |
| PNG/JPEG local files | implemented | bounded decode, actual PNG/JPEG invocations |
| Plain text and Julia decisions | preserved | actual legacy text/Julia CUDA regressions |
| System-message images, video, remote URLs | excluded | explicit errors/help |
| Liquid capture/partials | excluded initially | rejection tests |

Risks: incorrect spatial positions (reference fixture); OOM from graph weight mirrors
(cap and measured peak); text regressions (unchanged path and token baseline); decode
allocation attacks (format/dimension/allocation limits); accidental file access during
preview (pure renderer and explicit acquisition tests); old resident protocol mismatch
(schema negotiation and version validation). Disk-space errors require user intervention.

Qualification 2026-10-03: 516 distinct Rust tests passed (238 affected-crate
library tests, 270 Makepad library tests and 8 core integration tests); two existing
host-dependent tests remain ignored. Owned Clippy passes with --no-deps and
-D warnings; scoped formatting and diff checks pass. Release CLI previews passed
for inline/file/stdin, literal variables, skipped branches and rejection cases.
The final release executable is installed and SHA verified; its previous installed
binary is retained in the ignored validation directory. Public docs build/link
checks passed (mdBook 0.5.4, 2,189 references across 46 HTML documents).

Timing captures distinguish token readiness from completed JSON and harness wall
time. Fresh-process 224x224 image readiness was 6.87-13.36 s; disk-cache state was
uncontrolled. A resident language model's first vision request reached visible
token readiness in 2.071 s, then repeated one-image requests in 0.623-0.717 s;
two-image requests took 0.956-1.028 s. The final 768x512 fixture took 8.831 s from
a fresh process. These are observations, not latency guarantees. No disk-cold
claim is made. NDJSON, output, memory samples and build identities are retained
under .validation/liquid-images/; docs explain the measured boundaries.

Remaining qualification limits: independent numerical embedding parity is not
established; grids larger than 768x512 are unqualified. CUDA vision uses streaming
attention and liveness-reused arenas, checks available memory with a reserve,
and reports allocation errors; admitted input bounds do not guarantee memory fit.
Image context counting uses compiled, SHA-bound configuration, and projector
parsing occurs only after full identity verification. No files were published or
unrelated user changes altered during implementation.
