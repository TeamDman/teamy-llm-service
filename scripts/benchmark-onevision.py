# SPDX-License-Identifier: MPL-2.0
"""Synthetic Windows OneVision regression and paired latency measurements."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import queue
import re
import statistics
import subprocess
import sys
import threading
from time import perf_counter, sleep

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / ".local" / "onevision-4b-54305f378a84"
QUESTION = ("What is the small ID number? What color circle appeared during the video? "
            "Answer now with the number and the circle color, or none if no circle appeared.")
SQUARE = "What color is the large square? Explain your answer in two sentences."
FIRST = ("Describe this screen in detail. Include the number, color, shape, position "
         "and background. Answer now in three complete sentences.")
LAST = "What is the new ID and current color? Answer now."
MODES = ("uniform", "shifted", "clip")
LATEST = "What is the current ID number? What color is the large circle?"


def report(kind, **values):
    print(json.dumps({"kind": kind, **values}), flush=True)


def require(condition, cause):
    if not condition:
        raise RuntimeError(cause)


def ms(t):
    return round((perf_counter() - t) * 1000, 2)


def monitor(done, samples):
    while not done.is_set():
        result = subprocess.run(
            ["nvidia-smi.exe", "-i", "0", "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode:
            print(result.stderr, file=sys.stderr)
            return
        samples.append(tuple(map(int, result.stdout.split(","))))
        done.wait(0.75)


def command(args):
    route = ["--daemon", args.daemon] if args.daemon else ["--onevision-cache", str(args.cache)]
    return [
        str(args.exe), "--stop-after-duration", f"{args.timeout}s",
        "video", "--stream", "--output-format", "json", "--frames", str(args.frames),
        "--answer-tokens", "48", "--context-tokens", "4096", *route,
    ]


def check_disconnect(args):
    """Exercise private clients. Never stop the daemon or a Podman container."""
    flags = dict(creationflags=subprocess.CREATE_NO_WINDOW)

    def server_pid():
        state = subprocess.check_output(
            [args.exe, "--output-format", "json", "status", "--address", args.daemon],
            stdin=subprocess.DEVNULL, timeout=15, **flags,
        )
        status = json.loads(state)
        require(status["reachable"], "start the dedicated local daemon before this check")
        return int(status["runtime"]["server"]["pid"])

    owner = server_pid()

    def workers():
        # Observe only the worker status for this PID. Names and PIDs are
        # insufficient proof of ownership for teardown, which stays in Rust.
        return subprocess.check_output([
            "podman.exe", "--connection", "podman-machine-arch-review", "ps", "-a",
            "--filter", f"name=teamy-ov25-{owner}-", "--format", "{{.Status}}",
        ], text=True, timeout=10, **flags).strip()

    for case in ("timed", "disconnected", "invalid-input"):
        require(server_pid() == owner and not workers(), "expected the same idle video daemon")
        start = perf_counter()
        # Keep stdin open throughout. communicate() would signal normal EOF
        # before the timer or forced loss of the client. Drain both pipes so
        # diagnostic output cannot fill a Windows pipe and stall the test.
        with (
            subprocess.Popen(command(args), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, **flags) as client,
            ThreadPoolExecutor(max_workers=2) as readers,
        ):
            try:
                stdout = readers.submit(client.stdout.read)
                stderr = readers.submit(client.stderr.read)
                while "Up" not in workers():
                    require(client.poll() is None and ms(start) < args.timeout * 1000,
                            "worker never reached running state within the test budget")
                    sleep(0.2)
                running = ms(start)
                if case == "disconnected":
                    # Simulate a lost pipe using only the client we just started.
                    client.terminate()
                elif case == "invalid-input":
                    client.stdin.write(b'{"unknown":"SYNTHETIC_NEVER_ECHO_THIS"}\n')
                    client.stdin.flush()
                else:
                    t = perf_counter()
                    other = subprocess.run(command(args), stdin=subprocess.DEVNULL,
                                           capture_output=True, timeout=args.timeout + 30, **flags)
                    require(other.returncode and not other.stdout and b"[video-busy]" in other.stderr,
                            "competing client did not get a busy diagnostic")
                    report("contention", wall_ms=ms(t), status=other.returncode)
                status = client.wait(timeout=args.timeout + 30)
                exited = perf_counter()
                out, err = stdout.result(timeout=5), stderr.result(timeout=5)
                require(status, "unexpected successful client exit")
                if case == "timed":
                    require(b"[cancelled]" in err, "timer did not report cancellation")
                if case == "invalid-input":
                    require(b"[invalid-input]" in err and b"SYNTHETIC_NEVER_ECHO_THIS" not in err,
                            "missing or unsafe input failure during startup")
                require(not out, "worker was already ready, use a shorter staging timer")
            finally:
                if client.poll() is None:
                    client.terminate()
                    client.wait(timeout=10)
        present = bool(workers())
        first_check = ms(exited)
        remaining = present
        while remaining:
            require(ms(exited) < 30_000, "owned worker remained after the client exit grace")
            sleep(0.2)
            remaining = bool(workers())
        report(case, running_ms=running,
               exit_ms=round(1000 * (exited - start), 2), status=status,
               present_at_first_check=present, first_check_after_exit_ms=first_check,
               confirmed_absent_after_exit_ms=ms(exited))
        require(server_pid() == owner, "daemon changed during the check")


def check_rejection(args, clip):
    # The first input passes the Rust envelope checks. Only the actual guest
    # can reject its contents. Keep stdin busy with a bounded tail of valid
    # clips so channel closure races a blocked writer in the CLI and service.
    marker = "SYNTHETIC_NEVER_ECHO_THIS"
    before = []
    tail = [{"clip": {"at_ms": 2000 * n, "mp4": clip["mp4"], "every_ms": 500,
                      "phase_ms": 0, "question": marker}} for n in range(1, 33)]
    if args.check_rejection in ("grid", "last"):
        require("windows" in clip, "generate fixtures --with-codec first")
        window = clip["windows"][0]
        bad = canvas(clip, window, marker)
        positions = bad["canvases"]["positions"]
        if args.check_rejection == "grid":
            # Keep complete, contiguous 3x3 blocks. Only the time is wrong.
            future = round(window["end"] * clip["fps"]) + 1
            positions[::3] = [future] * (len(positions) // 3)
        else:
            # A duplicated patch breaks contiguity but stays in bounds.
            # Put this rejection at EOF, after a valid silent observation.
            positions[3:6] = positions[:3]
            before = [frame(clip["samples"]["0"][0])]
            tail = []
    else:
        bad = {"clip": {"at_ms": 0, "mp4": "AAAADGZ0eXBpc29t", "every_ms": 500,
                        "phase_ms": 0, "question": marker}}
    payload = b"".join(json.dumps(i).encode() + b"\n" for i in [*before, bad, *tail])
    start = perf_counter()
    worker = subprocess.run(command(args), input=payload, capture_output=True, timeout=args.timeout + 30,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    rows = [json.loads(line) for line in worker.stdout.splitlines()]
    require(worker.returncode != 0, "accepted malformed data")
    require(len(rows) == 2 + len(before) and "ready" in rows[0]
            and rows[-1] == {"rejected": {"reason": "invalid-media"}},
            f"expected terminal rejection, saw {[list(row) for row in rows]}")
    if before:
        require(rows[1].get("observed", {}).get("control") == "silence", "missing silent first frame")
    require(b"[video-media]" in worker.stderr and marker.encode() not in worker.stderr,
            "missing or unsafe invalid-media diagnostic")
    report("rejection", case=args.check_rejection, status=worker.returncode, wall_ms=ms(start),
           offered_bytes=len(payload), reason=rows[-1]["rejected"]["reason"])


class Client:
    def __init__(self, args):
        self.eof = False
        self.events = queue.Queue(maxsize=16)
        self.started = perf_counter()
        self.deadline = self.started + args.timeout
        self.process = subprocess.Popen(
            command(args), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.worker = threading.Thread(target=self.read, daemon=True)
        self.worker.start()

    def remaining(self, grace=0):
        return max(0, self.deadline + grace - perf_counter())

    def read(self):
        for line in self.process.stdout:
            self.events.put((perf_counter(), line))
        self.events.put(None)

    def send(self, item):
        self.process.stdin.write(json.dumps(item, separators=(",", ":")).encode() + b"\n")
        self.process.stdin.flush()

    def receive(self):
        try:
            result = self.events.get(timeout=self.remaining())
        except queue.Empty as exc:
            raise TimeoutError("no event before benchmark timeout") from exc
        self.eof = result is None
        require(result is not None, f"video exited early, status {self.process.poll()}")
        at, line = result
        (kind, row), = json.loads(line).items()
        return at, kind, row

    def ready(self):
        _, kind, row = self.receive()
        require(kind == "ready", f"expected readiness, got {kind}")
        report("ready", wall_ms=ms(self.started), **row)

    def reset(self, prior=None):
        self.send("reset")
        events = [] if prior is None else prior
        while True:
            event = self.receive()
            events.append(event)
            if event[1] == "reset":
                return events

    def close(self, success):
        # The CLI owns worker teardown. Allow the CLI cancellation budget and
        # one drain grace from launch, never a new budget per queued event.
        errors = []
        finished = False
        try:
            if not self.process.stdin.closed:
                try:
                    self.process.stdin.close()
                except OSError:
                    errors.append("broken input pipe")
            while not self.eof:
                entry = self.events.get(timeout=self.remaining(grace=30))
                self.eof = entry is None
                if success and not self.eof:
                    try:
                        (kind, result), = json.loads(entry[1]).items()
                    except (ValueError, AttributeError):
                        errors.append("malformed terminal record")
                        continue
                    if kind != "finished" or finished:
                        errors.append(kind)
                    else:
                        finished = True
                        report("finished", **result)
            status = self.process.wait(timeout=self.remaining(grace=30))
        except (queue.Empty, subprocess.TimeoutExpired) as exc:
            # Only this Popen handle, never a daemon or another runner.
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=10)
            raise TimeoutError(f"CLI missed shutdown deadline, owned pid {self.process.pid}") from exc
        if success:
            require(not errors, f"unexpected late events {errors}")
            require(finished, "missing terminal event")
            require(status == 0, f"CLI failed with {status}")


def frame(screen, question=None, offset=0):
    return {"frame": {"at_ms": offset + screen["at_ms"], "image": screen["png"], "question": question}}


def canvas(clip, window, question):
    coords = [x for im in window["positions"] for row in im for triple in row for x in triple]
    return {"canvases": {
        "at_ms": round(1000 * window["end"]), "images": window["images"], "fps": clip["fps"],
        "positions": coords, "question": question,
    }}


def trial(client, clip, mode, repeat):
    if mode == "rdo":
        items = [canvas(clip, w, QUESTION if j + 1 == len(clip["windows"]) else None)
                 for j, w in enumerate(clip["windows"])]
    elif mode == "clip":
        phase = 0
        items = [{"clip": {"at_ms": 0, "mp4": clip["mp4"], "every_ms": 500, "phase_ms": phase,
                           "question": QUESTION}}]
    else:
        phase = {"uniform": 0, "shifted": 250}[mode]
        screens = clip["samples"][str(phase)]
        items = [frame(item, QUESTION if i + 1 == len(screens) else None)
                 for i, item in enumerate(screens)]
    start = perf_counter()
    for item in items:
        client.send(item)
    events = client.reset()
    observed = [row for _, kind, row in events if kind == "observed"]
    times = [o["at_ms"] for o in observed]
    want = [1000, 2000] if mode == "rdo" else list(range(phase, 2000, 500))
    require(times == want, f"incorrect presentation timestamps {times} vs {want}")
    last = observed[-1]
    require(last["visual_tokens"] == 336, f"visual budget changed: {last}")
    require(last["source_tokens"] + 49 <= 4096, "response reserve exceeded")
    answers = [row for _, kind, row in events if kind == "answer" and row["response"] == last["response"]]
    deltas = [(ts, row["text"]) for ts, kind, row in events
              if kind == "delta" and row["response"] == last["response"]]
    require(len(answers) == (1 if last["control"] == "response" else 0), "lost or duplicated answer")
    answer = answers[0]["text"] if answers else ""
    require(not answers or (deltas and "".join(d for _, d in deltas).strip() == answer), "fragment mismatch")
    body = re.sub(r"^At\s+[\d.]+\s+seconds:\s*", "", answer).lower()
    correct_id = bool(re.search(rf"\b{clip['id']}\b", body))
    colors = set(re.findall(r"\b(?:red|yellow|blue|green|white|purple|orange|pink|black)\b", body))
    positive = clip["color"]
    negative = bool(re.search(r"\b(?:none|no (?:colored )?circle)\b", body))
    if positive:
        correct_flash = colors == {positive} and not negative and not re.search(
            rf"\b(?:no|not|never) (?:a )?{positive}\b", body
        )
    else:
        correct_flash = negative and not colors
    # Timed through reset receipt. PNG fixtures are precomputed for all
    # three sampling modes. Only the clip mode includes live MP4 decode.
    wall = round((events[-1][0] - start) * 1000, 2)
    tokens = answers[0]["output_tokens"] if answers else 0
    decode = None
    if tokens > 1 and answers[0]["decode_us"] > 0:
        decode = round(1e6 * (tokens - 1) / answers[0]["decode_us"], 2)
    row = dict(
        mode=mode, repeat=repeat, clip_id=clip["id"], rate=clip["fps"], timestamps=times,
        answer=answer, id_ok=correct_id, flash_ok=bool(correct_flash), control=last["control"],
        last_source=last["source_tokens"], visual=last["visual_tokens"], output_tokens=tokens,
        truncated=bool(answers and answers[0]["truncated"]), wall_ms=wall, decode_tps=decode,
        first_delta_ms=round(1000 * (deltas[0][0] - start), 2) if deltas else None,
        prefill_ms=round(sum(o["elapsed_us"] for o in observed) / 1000, 2), **events[-1][2],
    )
    report("trial", **row)
    return row


def overlap(client, data, cancel):
    t0 = perf_counter()
    client.send({"frame": {"at_ms": 350, "image": data["square"], "question": SQUARE}})
    events = []
    while True:
        ts, kind, row = client.receive()
        events.append((ts, kind, row))
        if kind == "observed":
            require(row["control"] == "response", f"no branch on square: {row}")
        if kind == "delta":
            first, branch = ts, row["response"]
            break
    trigger = perf_counter()
    if cancel:
        client.send({"cancel": {"response": branch}})
    client.send(frame(data["screens"][0], offset=433))
    seen_at = end = None
    accepted = False
    while seen_at is None or end is None or (cancel and not accepted):
        ts, kind, row = client.receive()
        events.append((ts, kind, row))
        if kind == "observed" and row["at_ms"] == 433:
            seen_at = ts
        if kind == "cancel-result":
            require(row == {"response": branch, "accepted": True}, f"cancel missed: {row}")
            accepted = True
        if kind in ("answer", "cancelled") and row["response"] == branch:
            require(kind == ("cancelled" if cancel else "answer"), f"wrong terminal: {row}")
            if not cancel:
                require("blue" in row["text"].lower(), f"square answer: {row}")
            end = ts
    if not cancel:
        require(seen_at < end, "new observation did not complete before the answer")
    for item in data["screens"][1:]:
        client.send(frame(item, "What is the current ID number? What color is the large circle?"
                          if item["at_ms"] == 2580 else None, offset=433))
    client.reset(events)
    observed = [row["at_ms"] for _, k, row in events if k == "observed"]
    require(observed == [350] + [433 + f["at_ms"] for f in data["screens"]], "observation ordering")
    require(not any(k in ("delta", "answer") and t > end and row["response"] == branch
                    for t, k, row in events), "late cancelled/completed response output")
    last = [r for _, k, r in events if k == "observed"][-1]
    follow_up = [r for _, k, r in events if k == "answer" and r["response"] == last["response"]]
    require(len(follow_up) == 1, "missing or duplicate answer to continued session")
    require(sum(k in ("answer", "cancelled") and r["response"] == branch
                for _, k, r in events) == 1, "wrong number of branch terminals")
    report("overlap", cancelled=cancel, first_ms=round((first-t0)*1000, 2),
           observation_after_first_ms=round((seen_at-first)*1000, 2),
           observation_before_done_ms=round((end-seen_at)*1000, 2),
           cancel_ms=round((end-trigger)*1000, 2) if cancel else None,
           follow_up=follow_up[0]["text"], latest_correct=correct_screen(follow_up[0]["text"]),
           times=observed, peak=events[-1][2])
    return correct_screen(follow_up[0]["text"])


def correct_screen(text):
    body = re.sub(r"^At\s+[\d.]+\s+seconds:\s*", "", text).lower()
    return bool(re.search(r"\b92\b", body) and re.search(r"\bpurple\b", body))


def recency(client, data, frames, question):
    for i, item in enumerate(data["screens"]):
        client.send(frame(item, FIRST if i == 0 else question if i == 5 else None))
    events = client.reset()
    observed = [row["at_ms"] for _, k, row in events if k == "observed"]
    compacted = [row for _, k, row in events if k == "compacted"]
    require(observed == [s["at_ms"] for s in data["screens"]], "lost input during replay")
    require(bool(compacted) == (frames < 6), "unexpected compaction")
    require(all(0 < row["frames"] <= frames // 2 for row in compacted), "invalid retention")
    last = [r for _, k, r in events if k == "observed"][-1]
    answers = [row["text"] for _, k, row in events if k == "answer" and row["response"] == last["response"]]
    require(len(answers) == (1 if last["control"] == "response" else 0), "missing or duplicate replay answer")
    latest = bool(answers and correct_screen(answers[0]))
    report("recency", frames=frames, question=question, times=observed, compacted=compacted,
           answers=answers, latest_correct=latest)
    return latest


def burst(client, data, frames):
    """Keep two later observations in flight while a response is decoding."""
    client.send({"frame": {"at_ms": 350, "image": data["square"], "question": SQUARE}})
    events = []
    while True:
        entry = client.receive()
        events.append(entry)
        _, kind, row = entry
        if kind == "observed":
            require(row["control"] == "response", "no branch to observe during the burst")
        if kind == "delta":
            branch = row["response"]
            break
    batch = [frame(screen, offset=origin) for origin in (433, 4000) for screen in data["screens"]]
    sent = 0
    for item in batch[:2]:
        client.send(item)
        sent += 1
    while sent < len(batch):
        entry = client.receive()
        events.append(entry)
        if entry[1] == "observed":
            client.send(batch[sent])
            sent += 1
    client.reset(events)
    received = [(t, row) for t, k, row in events if k == "observed"]
    times = [r["at_ms"] for _, r in received]
    require(times == [350] + [x["frame"]["at_ms"] for x in batch], "missing or reordered burst frames")
    ends = [t for t, k, r in events if k == "answer" and r["response"] == branch]
    require(len(ends) == 1, "burst lost original answer")
    before = sum(t < ends[0] for t, _ in received[1:])
    require(before > 0, "no later observation processed during decode")
    compacted = [r for _, k, r in events if k == "compacted"]
    require(compacted and all(0 < c["frames"] <= frames // 2 for c in compacted),
            "replay did not enforce the window")
    maximum = max(r["source_tokens"] for _, r in received)
    require(maximum + 49 <= 4096, "replay exhausted answer reserve")
    report("burst", frames=frames, times=times, observed_before_answer=before,
           compacted=compacted, max_source=maximum, peak=events[-1][2])


def newest_only(client, data):
    # Same last frame, timestamp and wording, without earlier observations.
    client.send(frame(data["screens"][-1], LATEST))
    events = client.reset()
    seen = [r for _, k, r in events if k == "observed"]
    require(len(seen) == 1 and seen[0]["at_ms"] == 2580, "lost isolated final screenshot")
    answers = [r["text"] for _, k, r in events if k == "answer" and r["response"] == seen[0]["response"]]
    require(len(answers) == (1 if seen[0]["control"] == "response" else 0), "invalid isolated answer")
    latest = bool(answers and correct_screen(answers[0]))
    report("isolated", answers=answers, latest_correct=latest)
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=REPO / "target/release/teamy-llm.exe")
    parser.add_argument("--cache", type=Path, default=CACHE, help="local fixture and --onevision-cache directory")
    parser.add_argument("--daemon", help="optional local Vox address of an opted-in daemon")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--frames", type=int, choices=(4, 8), default=4)
    parser.add_argument("--timeout", type=int, help="CLI seconds, default 15 for --check-disconnect or 900")
    parser.add_argument("--check-disconnect", action="store_true",
                        help="test cancellation, client loss and invalid input during dedicated --daemon startup")
    parser.add_argument("--with-codec", action="store_true", help="also measure experimental I+P fixtures")
    parser.add_argument("--require-latest", action="store_true", help="fail if any current-screen probe misses")
    parser.add_argument("--check-rejection", choices=("mp4", "grid", "last"),
                        help="only test a malformed input with queued media or at EOF, using one fresh worker")
    parser.add_argument("--checks-only", action="store_true", help="lifecycle and recency probes only")
    args = parser.parse_args()
    if args.timeout is None:
        args.timeout = 15 if args.check_disconnect else 900
    if args.repeats <= 0 or args.timeout <= 0:
        parser.error("--repeats and --timeout must be positive")
    if args.check_disconnect:
        if not args.daemon or args.check_rejection or args.require_latest or args.checks_only:
            parser.error("--check-disconnect requires --daemon and runs separately")
        return check_disconnect(args)
    # Match the service's local verbatim-drive support. Reject UNC and
    # device prefixes before resolving, even for a read-only verification.
    raw = str(args.cache)
    if raw.startswith("\\\\?\\") and len(raw) >= 7 and raw[4].isascii() and raw[4].isalpha() and raw[5:7] == ":\\":
        args.cache = Path(raw[4:])
    if args.cache.drive and len(args.cache.drive) != 2:
        parser.error("--cache must be a local Windows path")
    args.cache = args.cache.resolve()
    if len(args.cache.drive) != 2:
        parser.error("--cache must resolve to a local Windows drive")
    data = json.loads((args.cache / "fixtures/observations.json").read_text(encoding="utf-8"))
    if args.check_rejection:
        if args.require_latest or args.checks_only:
            parser.error("--check-rejection is a separate test, omit --require-latest and --checks-only")
        return check_rejection(args, data["clips"][0])
    modes = MODES + ("rdo",) if args.with_codec else MODES
    for clip in data["clips"]:
        require(not args.with_codec or "windows" in clip, "generate fixtures --with-codec first")
        report("fixture", clip_id=clip["id"], fps=clip["fps"], sha256=clip["sha256"],
               pack_ms=clip.get("codec_ms") if args.with_codec else None)
    done = threading.Event()
    samples = []
    sampler = threading.Thread(target=monitor, args=(done, samples), daemon=True)
    sampler.start()
    client = Client(args)
    results = []
    success = False
    try:
        client.ready()
        quality = [
            overlap(client, data, False), overlap(client, data, True),
            recency(client, data, args.frames, LAST), recency(client, data, args.frames, LATEST),
            newest_only(client, data),
        ]
        if not args.checks_only:
            for r in range(args.repeats):
                for i, clip in enumerate(data["clips"]):
                    rotate = (i + r) % len(modes)
                    for mode in modes[rotate:] + modes[:rotate]:
                        results.append(trial(client, clip, mode, r))
        burst(client, data, args.frames)
        success = True
    finally:
        primary = sys.exception()
        try:
            client.close(success)
        except Exception as error:
            if primary is None:
                raise
            primary.add_note(f"CLI cleanup also failed: {error}")
        finally:
            done.set()
            sampler.join()
    for mode in modes:
        rows = [r for r in results if r["mode"] == mode]
        if not rows:
            continue
        summary = {}
        for key in ("prefill_ms", "wall_ms", "first_delta_ms", "decode_tps"):
            values = sorted(r[key] for r in rows if r[key] is not None)
            if values:
                summary[key] = dict(n=len(values), p50=statistics.median(values),
                                    p95=values[(95 * len(values) - 1) // 100])
        report("summary", mode=mode, n=len(rows), ids=sum(r["id_ok"] for r in rows),
               flash_or_absence=sum(r["flash_ok"] for r in rows),
               truncated=sum(r["truncated"] for r in rows), **summary)
    report("current-screen-quality", correct=sum(quality), total=len(quality), passed=all(quality))
    require(samples, "no GPU samples were available")
    report("device", samples=len(samples), peak_mib=max(m for m, _ in samples),
           max_busy=max(p for _, p in samples), median_mib=statistics.median(m for m, _ in samples))
    if args.require_latest and not all(quality):
        raise SystemExit("current-screen quality failed, see the individual probe answers")


if __name__ == "__main__":
    main()
