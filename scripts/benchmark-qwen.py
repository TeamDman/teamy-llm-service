# SPDX-License-Identifier: MPL-2.0
"""Bounded synthetic Windows CUDA measurements through teamy-llm's public commands."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess as sp
import sys
import time
import uuid
import xml.etree.ElementTree as ET
import zlib

MODEL = "qwen3.8-27b-uncensored-q4-k-m"
HIDDEN = getattr(sp, "CREATE_NO_WINDOW", 0)
PROMPT = "In three concise sentences, explain why a queue can decouple two programs."
SOURCE = "\n".join(f"fn event_{i}(q: &Queue) {{ q.push(Item::Ready({i})); }}" for i in range(20))
# Ordered choices and zero-based answer keys. Accuracy is reported separately from parity.
CASES = {
    "odd": ("Is the integer 17 odd or even?", ["odd", "even"], 0),
    "even": ("Is the integer 42 odd or even?", ["odd", "even"], 1),
    "reverse": ("Is the integer 93 odd or even?", ["even", "odd"], 1),
    "language": ("Which language uses this syntax? fn main() { let x: u32 = 7; }",
                 ["SQL", "Python", "Rust", "HTML"], 2),
    "queue": ("Which data structure removes the oldest item first?",
              ["stack", "FIFO queue", "set"], 1),
    "units": ("Which unit measures elapsed time?", ["second", "meter", "kilogram"], 0),
    "source": (SOURCE + "\nWhich operation do these functions perform?",
               ["read a file", "append to a queue", "open a network connection"], 1),
    "twenty": ("Choose the number spelled nineteen.", [str(n) for n in range(1, 21)], 18),
}


def color_fixture(path):
    # A solid RGB square without an external image, codec or download.
    def chunk(tag, payload):
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload)))

    size = 224
    rgb = bytes((0, 0, 255))
    pixels = (b"\0" + rgb * size) * size
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def nonnegative(value):
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative count")
    return count


def positive(value):
    count = nonnegative(value)
    if not count:
        raise argparse.ArgumentTypeError("expected a positive count")
    return count


def utilization_percent(value):
    percent = nonnegative(value)
    if percent > 100:
        raise argparse.ArgumentTypeError("expected utilization between 0 and 100 percent")
    return percent


def check_gpu(args):
    # Utilization is sampled over a window and may still include the
    # just-completed child. Recheck briefly without relaxing the guard.
    for attempt in range(3):
        try:
            return require_idle_device(args.min_free_mib, args.max_gpu_util)
        except RuntimeError:
            if attempt == 2:
                raise
            time.sleep(1)


def require_idle_device(min_free_mib, max_gpu_util):
    # On WDDM, --query-compute-apps also lists ordinary C+G desktop clients.
    xml = sp.check_output(["nvidia-smi", "-i", "0", "-q", "-x"], creationflags=HIDDEN, timeout=10)
    gpu = ET.fromstring(xml).find("gpu")
    free = int(gpu.findtext("fb_memory_usage/free").split()[0])
    busy = int(gpu.findtext("utilization/gpu_util").split()[0])
    compute = [p for p in gpu.findall("processes/process_info")
               if p.findtext("type") == "C" or
               Path(p.findtext("process_name", "")).name.lower() in
               {"teamy-llm.exe", "teamy-embedding-gemma2.exe", "teamy-tts.exe",
                "vmmemwsl", "vmmem", "wslhost.exe"}]
    if free < min_free_mib or busy > max_gpu_util or compute:
        pids = [p.findtext("pid") for p in compute]
        raise RuntimeError(f"GPU 0 has {free} MiB free, {busy}% busy, competing compute PIDs {pids}. "
                           f"Need at least {min_free_mib} MiB free, at most {max_gpu_util}% busy and no competitors.")


def benchmark(args):
    out = args.out
    out.mkdir(exist_ok=False)
    exe = args.exe.resolve(strict=True)
    base = [str(exe), "--output-format", "json", "--log-format", "ndjson", "--log-filter", "info"]
    address = r"local://\\.\pipe\teamy-llm-bench-" + uuid.uuid4().hex
    selector = ["--model", MODEL, "--context-tokens", "1024", "--strict"]
    generation = [*selector, "--no-thinking", "--max-new-tokens", "24", "--timeout-ms", "120000"]
    ref = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
    report = {"exe_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(), "decisions": [],
              "prompts": [], "pairs_ms": [], "scores": {}, "max_logit_delta": 0.0}
    cases = CASES.copy()
    env = os.environ.copy()
    env.pop("TEAMY_LLM_WORKER_DAEMON_ADDRESS", None)
    if args.diagnose:
        env["TEAMY_GGUF_HOST_SPLIT"] = "1"
        base[-1] = "debug"
    else:
        env.pop("TEAMY_GGUF_HOST_SPLIT", None)
        env.pop("TEAMY_GGUF_KERNEL_PROFILE", None)

    def invoke(command, *, reject=False, log=None, timeout=150):
        started = time.perf_counter()
        p = sp.run([*base, *command], stdin=sp.DEVNULL, capture_output=True, timeout=timeout,
                   creationflags=HIDDEN, env=env)
        elapsed = (time.perf_counter() - started) * 1000
        if log:
            (out / log).write_bytes(p.stderr)
        if reject:
            if not p.returncode or p.stdout.strip() or not p.stderr:
                raise ValueError("invalid request was not clearly rejected")
            return None
        if p.returncode:
            raise RuntimeError(p.stderr.decode(errors="replace")[-2500:])
        return json.loads(p.stdout), elapsed

    def local_decision(command):
        # A one-line JSON result can arrive well before the model unmaps.
        # Drain it concurrently, and include the full process exit in wall_ms.
        started = time.perf_counter()
        log = out / "local.ndjson"
        with log.open("xb") as errors, ThreadPoolExecutor(max_workers=1) as pool:
            with sp.Popen([*base, *command], stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=errors,
                          env=env, creationflags=HIDDEN) as child:
                def read_result():
                    line = child.stdout.readline()
                    report["answer_ms"] = (time.perf_counter() - started) * 1000
                    return line + child.stdout.read()

                read = pool.submit(read_result)
                try:
                    child.wait(timeout=150)
                except BaseException:
                    child.kill()
                    child.wait()
                    raise
                data = read.result()
        wall = (time.perf_counter() - started) * 1000
        if child.returncode:
            raise RuntimeError(log.read_text(encoding="utf-8", errors="replace")[-2500:])
        return json.loads(data), wall

    def decide(name, repeat=1, local=False, context=1024, reject=False):
        if name == "vision":
            prompt = 'Identify the color of this square. {% image "' + (out / "fixture.png").as_posix() + '" %}'
            options, correct = ["red", "blue", "green"], 1
        else:
            prompt, options, correct = cases[name]
        if name == "odd" and reject:
            options = options[:1]
        command = ["decide", "--provider", "qwen", "--device", "cuda", *selector,
                   "--repeat", str(repeat), "--prompt-template" if name == "vision" else "--prompt", prompt]
        command[command.index("--context-tokens") + 1] = str(context)
        for choice in options:
            command.extend(["--choice", choice])
        if not local:
            command.extend(["--daemon", address])
        result = local_decision(command) if local else invoke(command, reject=reject)
        if reject:
            return None
        row, wall = result
        ids = [f"choice-{i + 1}" for i in range(len(options))]
        scores = row["result"]["scores"]
        encoding = row["qwen-encoding"]
        if (row["provider"] != "qwen" or row["model"] != MODEL or row["device"] != "cuda"
                or row["option-count"] != len(options) or len(row["inference-ms"]) != repeat
                or [s["option-id"] for s in scores] != ids
                or [s["option-id"] for s in encoding["labels"]] != ids
                or [s["label"] for s in encoding["labels"]] != [chr(65 + i) for i in range(len(ids))]
                or (encoding["image-token-count"] > 0) != (name == "vision")
                or len({s["token-id"] for s in encoding["labels"]}) != len(ids)
                or not all(math.isfinite(s["logit"]) for s in scores)
                or not local and row["load-ms"] != 0):
            raise ValueError(f"{name}: unexpected decision metadata")
        best = max(scores, key=lambda s: s["logit"])
        weights = [math.exp(s["logit"] - best["logit"]) for s in scores]
        if (row["best-option-id"] != best["option-id"]
                or any(not abs(w / sum(weights) - s["probability"]) <= 1e-6 for s, w in zip(scores, weights, strict=True))):
            raise ValueError(f"{name}: invalid probabilities or winner")
        return dict(name=name, wall_ms=wall, tokens=row["token-count"], load_ms=row["load-ms"],
                    inference_ms=row["inference-ms"], best=row["best-option-id"], encoding=encoding,
                    scores=scores, correct=row["best-option-id"] == ids[correct])

    def record(sample, group):
        sample["group"] = group
        name = sample["name"]
        report["decisions"].append(sample)
        key = name
        original = report["scores"].setdefault(key, sample)
        for before in [original] + ([ref["scores"][key]] if ref else []):
            diff = max(abs(a["logit"] - b["logit"]) for a, b in
                       zip(before["scores"], sample["scores"], strict=True))
            if (any(before[k] != sample[k] for k in ("best", "encoding", "tokens")) or diff > 1e-5):
                raise ValueError(f"{key}: decision changed, logit delta {diff}")
            report["max_logit_delta"] = max(report["max_logit_delta"], diff)

    def prompt(text, limit):
        command = [*generation]
        command[command.index("--max-new-tokens") + 1] = str(limit)
        row, elapsed = invoke(["prompt", *command, "--daemon", address, text])
        result = row["result"]
        ids = result["generated-token-ids"]
        if not 1 <= len(ids) <= limit or text not in result["rendered-prompt"]:
            raise ValueError("malformed prompt output")
        return dict(result=result, wall_ms=elapsed)

    def record_prompt(sample):
        index = len(report["prompts"])
        if ref and index >= len(ref["prompts"]):
            raise ValueError("baseline lacks this prompt, rerun it with the current script")
        if ref and sample["result"] != ref["prompts"][index]["result"]:
            raise ValueError(f"prompt {index}: rendered prompt, generated text or tokens changed")
        report["prompts"].append(sample)

    def status():
        result, _ = invoke(["status", "--address", address], timeout=15)
        if not result["reachable"] or result["runtime"]["server"]["pid"] != worker.pid:
            raise ValueError("wrong or unreachable daemon")
        return result["runtime"]

    if args.tail_grid and not args.daemon:
        raise ValueError("--tail-grid requires the private daemon")
    if args.vision and not args.daemon:
        raise ValueError("--vision requires the private daemon")
    if not (args.local or args.daemon or args.generate):
        raise ValueError("enable a local, generation or daemon measurement")
    if args.local:
        check_gpu(args)
        record(decide("odd", args.repeat, local=True), "local")
        print("local decision answer / exit ms", report["answer_ms"], report["decisions"][0]["wall_ms"], flush=True)
    if args.generate:
        check_gpu(args)
        result, wall = invoke(["doctor", "benchmark", *generation, "--repeat", str(args.generate), PROMPT],
                              log="generation.ndjson")
        # Preserve this completed command even if a later workload must
        # yield the GPU. Only a complete run gets a report.json.
        (out / "generation.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        rows = result["requests"]
        if (len(rows) != args.generate or rows[0]["initially-resident"]
                or any(not r["initially-resident"] for r in rows[1:])
                or any(not 1 <= r["token-count"] <= 24 or r["model"] != MODEL
                       or r["backend"] != "makepad-gguf-cuda" or r["mode"] != "direct"
                       or r["execution"] != "in-process" for r in rows)):
            raise ValueError("unexpected generation count or residency")
        report.update(generation=rows, generation_wall_ms=wall)
        print("generation ms", [round(r["time-to-completion-ms"], 2) for r in rows], flush=True)

    if args.daemon:
        check_gpu(args)
        log = out / "serve.ndjson"
        with log.open("xb") as stream:
            started = time.perf_counter()
            # Probe two different odd/even requests at the same token
            # count, including 1, 8, 9, 63 and full 64-position remainders.
            extensions = (0, 6, 23, 47, 51, 52, 53, 60, 61) if args.tail_grid else ()
            if args.tail_grid and args.prefill_tokens >= 128:
                # Also straddle the 256-position boundary with 1/8/9-token tails.
                extensions += (179, 180, 181, 188, 189)
            report["prefill_tokens"] = args.prefill_tokens
            # Only a crash fallback. Normal teardown asks this PID to stop.
            lifetime = 120 + 150 * (len(CASES) + args.clients + args.pairs + 16 + len(extensions) * 4)
            worker = sp.Popen([*base, "--stop-after-duration", f"{lifetime}s", "serve", "--address", address,
                               "--model", MODEL, "--context-tokens", "2048", "--strict",
                               "--max-concurrent", "2", "--batch-wait-ms", str(args.batch_wait_ms),
                               "--prefill-tokens", str(args.prefill_tokens)],
                              env=env, creationflags=HIDDEN, stdin=sp.DEVNULL, stdout=sp.DEVNULL, stderr=stream)
            try:
                marker = b"serving Teamy LLM over Vox local IPC"
                carry = b""
                with log.open("rb") as progress:
                    while True:
                        data = carry + progress.read()
                        if marker in data:
                            break
                        carry = data[1 - len(marker):]
                        exit_code = worker.poll()
                        if exit_code is not None or time.perf_counter() - started > 120:
                            why = f"exited with code {exit_code}" if exit_code is not None else "timed out after 120 s"
                            progress.seek(max(0, progress.tell() - 2500))
                            detail = progress.read().decode("utf-8", errors="replace")
                            raise RuntimeError(f"daemon startup {why}\n{detail}")
                        time.sleep(0.025)
                report["prewarm_ms"] = (time.perf_counter() - started) * 1000
                report["initial"] = status()
                for name in CASES:
                    record(decide(name), "first")
                for name in ("odd", "source"):
                    sample = decide(name, args.repeat)
                    record(sample, "repeat")
                    print(name, sample["tokens"], "tokens, median ms",
                          round(statistics.median(sample["inference_ms"]), 2), flush=True)
                for i in range(args.clients):
                    record(decide(list(CASES)[i % len(CASES)]), "client")
                record_prompt(prompt(PROMPT, 24))
                record_prompt(prompt(SOURCE + "\nSummarize the code in three sentences.", 24))
                for limit in (1, 2):
                    short = prompt(PROMPT, limit)
                    if short["result"]["generated-token-ids"] != report["prompts"][0]["result"]["generated-token-ids"][:limit]:
                        raise ValueError("short completion changed the greedy prefix")
                    record_prompt(short)
                record_prompt(prompt("Write the phrase 東京 in Japanese, with no explanation.", 2))
                with ThreadPoolExecutor(max_workers=2) as pool:
                    # Unequal completion limits must keep the longer lane's math intact.
                    before = status()["memory"]["gguf"]["batched_decode_steps"]
                    jobs = [pool.submit(prompt, PROMPT, limit) for limit in (1, 7)]
                    for limit, job in zip((1, 7), jobs, strict=True):
                        item = job.result()
                        if item["result"]["generated-token-ids"] != report["prompts"][0]["result"]["generated-token-ids"][:limit]:
                            raise ValueError("batched generation changed the greedy prefix")
                        record_prompt(item)
                    report["mixed_decode_steps"] = status()["memory"]["gguf"]["batched_decode_steps"] - before
                    print("mixed batch steps", report["mixed_decode_steps"], flush=True)
                    def batched_steps():
                        return status()["memory"]["gguf"]["batched_prefill_steps"]

                    paired_before = batched_steps()
                    for _ in range(args.pairs):
                        t = time.perf_counter()
                        jobs = [pool.submit(decide, name) for name in ("odd", "even")]
                        samples = [j.result() for j in jobs]
                        report["pairs_ms"].append((time.perf_counter() - t) * 1000)
                        for sample in samples:
                            record(sample, "pair")
                    report["pair_prefill_steps"] = batched_steps() - paired_before
                    for count in extensions:
                        names = [f"{base_name}+{count}" for base_name in ("odd", "even")]
                        for name, base_name in zip(names, ("odd", "even"), strict=True):
                            question, choices, answer = CASES[base_name]
                            cases[name] = (question + " Note" * count, choices, answer)
                            record(decide(name), "grid-solo")
                        before = batched_steps()
                        jobs = [pool.submit(decide, name) for name in names]
                        left, right = (job.result() for job in jobs)
                        if left["tokens"] != right["tokens"] or left["tokens"] != 76 + count:
                            raise ValueError(f"prompt width changed at {count=}")
                        steps = batched_steps() - before
                        print("grid", left["tokens"], "tokens, batched prefill steps", steps, flush=True)
                        for item in (left, right):
                            record(item, "grid-pair")
                        report.setdefault("grid", []).append(dict(tokens=left["tokens"], batched_steps=steps))
                if args.vision:
                    color_fixture(out / "fixture.png")
                    for _ in range(2):
                        item = decide("vision")
                        record(item, "vision")
                    print("blue square correct", item["correct"], "image tokens", item["encoding"]["image-token-count"])
                decide("odd", reject=True)
                decide("source", context=128, reject=True)
                record(decide("odd"), "recovery")
                report["final"] = status()
            finally:
                if worker.poll() is None:
                    try:
                        primary = sys.exception()
                        status()  # Only stop the daemon we launched on this fresh pipe.
                        invoke(["stop", "--address", address], timeout=35)
                        worker.wait(timeout=15)
                    except Exception as error:
                        if primary is None:
                            raise
                        primary.add_note(f"Stopping the private daemon also failed: {error}")
                    finally:
                        if worker.poll() is None:
                            worker.terminate()
                            worker.wait(timeout=10)
    (out / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    group = "first" if args.daemon else "local"
    first = [s for s in report["decisions"] if s["group"] == group]
    if first:
        print("synthetic accuracy", sum(s["correct"] for s in first), "/", len(first),
              "max logit delta", report["max_logit_delta"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=Path("target/release/teamy-llm.exe"))
    parser.add_argument("--out", type=Path, required=True, help="new results directory")
    parser.add_argument("--min-free-mib", type=positive, default=21000,
                        help="minimum free MiB on GPU 0 before each load (default %(default)s)")
    parser.add_argument("--max-gpu-util", type=utilization_percent, default=25,
                        help="maximum GPU 0 utilization before each load (default %(default)s percent)")
    parser.add_argument("--reference", type=Path, help="matched baseline report.json")
    parser.add_argument("--local", action="store_true", help="also time a fresh decide process with repeats")
    parser.add_argument("--generate", type=nonnegative, default=0, help="doctor benchmark runs")
    parser.add_argument("--daemon", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--repeat", type=positive, default=11)
    parser.add_argument("--prefill-tokens", type=positive, default=64, help="per-request daemon prefill width")
    parser.add_argument("--batch-wait-ms", type=nonnegative, default=0, help="optional server scheduling window")
    parser.add_argument("--clients", type=nonnegative, default=16)
    parser.add_argument("--pairs", type=nonnegative, default=5)
    parser.add_argument("--tail-grid", action="store_true", help="probe equal-width decision pairs at kernel boundaries")
    parser.add_argument("--vision", action="store_true", help="also use the already prepared matching projector")
    parser.add_argument("--diagnose", action="store_true", help="debug logs and CUDA events; exclude from timing")
    benchmark(parser.parse_args())
