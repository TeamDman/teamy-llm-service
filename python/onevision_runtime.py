# SPDX-License-Identifier: MPL-2.0
"""In-container OneVision execution. Only the compiled service supplies the asset list."""
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import os
import struct
import zlib
from pathlib import Path
import sys
from time import monotonic_ns
import zipfile


def elapsed_us(start):
    return (monotonic_ns() - start) // 1000


# One worker, one terminal failure. The upstream async session may wrap an
# input rejection in a second exception while aborting its task group.
rejected = False


def emit(kind, **fields):
    global rejected
    if kind == "rejected":
        rejected = True
    print(json.dumps({kind: fields}, allow_nan=False, separators=(",", ":")), flush=True)


def stage(item):
    # Hash the actual copies used by the guest. Never import from a writable
    # host directory. The 3 safetensors shards share a per-run tmpfs.
    path = Path(item["path"])
    src = Path("/assets") / path
    dst = Path("/staged") / path
    dst.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with src.open("rb") as source, dst.open("xb") as dest:
        while block := source.read(4 << 20):
            digest.update(block)
            dest.write(block)
        if dest.tell() != item["size"] or digest.hexdigest() != item["sha256"]:
            raise ValueError(f"pinned asset {path}: got {dest.tell()} bytes ({digest.hexdigest()}), "
                             f"expected {item['size']} ({item['sha256']})")


def check_isolation():
    status = Path("/proc/self/status").read_text().splitlines()
    if (os.getuid() == 0 or set(os.listdir("/sys/class/net")) != {"lo"}
            or "NoNewPrivs:\t1" not in status or "Seccomp:\t2" not in status
            or "CapEff:\t0000000000000000" not in status):
        raise RuntimeError("OneVision requires isolated unprivileged offline execution")


def prepare(items):
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(stage, sorted(items, key=lambda item: -item["size"])))
    for wheel in Path("/staged").glob("*/*.whl"):
        with zipfile.ZipFile(wheel) as z:
            z.extractall("/tmp/packages")
    # This particular immutable local image supplies the remaining Python
    # dependencies under /opt/svg/vendor (no host Python is on this path).
    sys.path[:0] = ["/tmp/packages", "/staged/upstream/src", "/opt/svg/vendor"]


def load_engine(config):
    import torch
    from ov_streaming.engine import AsyncStreamingEngine

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("expected one BF16-capable CUDA device")
    torch.cuda.set_per_process_memory_fraction(0.70)
    torch.set_num_threads(2)
    engine = AsyncStreamingEngine(
        "/staged/checkpoint", backend="transformers", renderer="ov25",
        max_pixels=258048, max_model_len=config["context_tokens"],
        model_kwargs={"device_map": {"": "cuda:0"}, "dtype": torch.bfloat16,
                      "attn_implementation": "sdpa", "use_safetensors": True},
    )
    if any(t.dtype != torch.bfloat16 or not t.is_cuda for t in engine.backend.model.parameters()):
        raise RuntimeError("checkpoint did not load fully as BF16 CUDA")
    torch.cuda.synchronize()
    return engine


class CheckedSource:
    """Check actual prompt size on every prefill, including archive replay."""

    def __init__(self, owner, source):
        self.owner, self.source = owner, source

    def __getattr__(self, name):
        return getattr(self.source, name)

    async def step(self, prompt, frames, *, allowed_token_ids):
        before = self.num_tokens
        after = before + self.owner.backend.count_tokens(prompt)
        if after + 1 + self.owner.answer_tokens > self.owner.backend.max_model_len:
            emit("rejected", reason="context-limit")
            raise ValueError("observation and response reserve exceed the configured context")
        result = await self.source.step(prompt, frames, allowed_token_ids=allowed_token_ids)
        if self.num_tokens != after:
            raise RuntimeError("reference source token accounting changed")
        self.owner.source_tokens = after
        self.owner.visual_tokens = self.prompt_token_ids.count(self.owner.pad_token)
        return result


class StreamingBranch:
    """Tap the public Transformers output iterator before OVSession joins the text."""

    def __init__(self, owner, branch):
        self.owner, self.branch = owner, branch

    def __getattr__(self, name):
        return getattr(self.branch, name)

    async def outputs(self):
        # OVSession starts a branch before emitting input.done. Don't emit
        # even its first fragment until the caller has its observation ID.
        response = self.owner.responses[self.branch.request_id]
        await response["announced"].wait()
        async for output in self.branch.outputs():
            if output.finish_reason != "stop":
                now = monotonic_ns()
                response.setdefault("first", now)
                response["last"] = now
                response["tokens"] += 1
            if output.text:
                emit("delta", response=response["number"], text=output.text)
            yield output


class Backend:
    def __init__(self, engine, answer_tokens):
        self.backend = engine.backend
        self.answer_tokens = answer_tokens
        self.pad_token = self.backend.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.source_tokens = self.visual_tokens = 0
        self.responses = {}
        self.next_response = 1

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def open_source(self, *args, **kwargs):
        return CheckedSource(self, self.backend.open_source(*args, **kwargs))

    async def add_branch(self, *args, **kwargs):
        branch = await self.backend.add_branch(*args, **kwargs)
        self.responses[branch.request_id] = {
            "number": self.next_response, "tokens": 0, "announced": asyncio.Event(),
        }
        self.next_response += 1
        return StreamingBranch(self, branch)


def still(encoded):
    from PIL import Image

    with Image.open(BytesIO(base64.b64decode(encoded, validate=True)), formats=("PNG", "JPEG")) as img:
        if getattr(img, "is_animated", False):
            raise ValueError("expected one static PNG or JPEG")
        check_size(img.width, img.height)
        return img.convert("RGB")


def check_size(width, height):
    # The pilot supports up to UHD decoded inputs. The renderer separately
    # resizes ordinary frames to its checkpoint-specific 258048 pixel budget.
    if min(width, height) < 1 or width * height > 3840 * 2160:
        raise ValueError("invalid frame dimensions or decoded frame larger than UHD")


def canvases(item):
    import numpy as np
    from ov_streaming.codec import CodecWindow

    anchor, peak = map(still, item["images"])
    w, h = anchor.size
    if peak.size != (w, h) or w % 48 or h % 48 or w * h > 258048:
        raise ValueError("expected two equal I+P canvases on the 48-pixel merge grid")
    positions = np.array(item["positions"], dtype=np.int64).reshape(2, h // 16, w // 16, 3)
    # Mirror the pinned renderer before enqueueing. Its asynchronous error
    # path does not distinguish a bad source grid from a model failure.
    if (positions.min() < 0 or positions.max() > 2**31 - 1 or positions[..., 1].max() >= h // 16
            or positions[..., 2].max() >= w // 16
            or positions[..., 0].max() > item["at_ms"] / 1000 * item["fps"] + 0.05):
        raise ValueError("canvas positions outside source space or time")
    blocks = positions.reshape(2, h // 48, 3, w // 48, 3, 3).transpose(0, 1, 3, 2, 4, 5)
    offsets = np.array([[[0, y, x] for x in range(3)] for y in range(3)])
    if not np.all(blocks - blocks[..., :1, :1, :] == offsets):
        raise ValueError("expected contiguous 3x3 blocks from one source frame")
    return CodecWindow(item["at_ms"] / 1000, item["fps"], (anchor, peak), positions, 16, "rdo")


def samples(item):
    """Use presentation time. Hold one sample to attach the question to the last."""
    import av

    try:
        yield from decode_mp4(item, av)
    except av.FFmpegError as error:
        raise ValueError("cannot decode H.264 input") from error


def decode_mp4(item, av):
    video = base64.b64decode(item["mp4"], validate=True)
    if video[4:8] != b"ftyp":
        raise ValueError("expected a self-contained MP4")
    with av.open(BytesIO(video), format="mp4", options={
        "enable_drefs": "0", "use_absolute_path": "0", "protocol_whitelist": "pipe",
    }) as clip:
        if len(clip.streams) != 1 or len(clip.streams.video) != 1:
            raise ValueError("expected one video stream and no other streams")
        stream = clip.streams.video[0]
        if stream.codec_context.name != "h264":
            raise ValueError("the video pilot supports H.264 in MP4")
        check_size(stream.codec_context.width, stream.codec_context.height)
        stream.codec_context.thread_count = 1
        first = last = pending = None
        target = item["phase_ms"]
        for frame in clip.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError("missing presentation timestamp")
            if frame.is_corrupt:
                raise ValueError("damaged H.264 frame")
            check_size(frame.width, frame.height)
            t = frame.pts * frame.time_base * 1000
            if last is not None and t <= last:
                raise ValueError("non-monotonic MP4 timestamps")
            if first is None:
                first = t
            last = t
            if t - first < target:
                continue
            if pending is not None:
                yield (*pending, None)
            offset = round(t - first)
            # The OV renderer uses a millisecond clock for timestamped
            # screenshots. Use it for the whole MP4 too, including VFR clips.
            pending = (item["at_ms"] + offset, frame.to_image())
            every = item["every_ms"]
            target += ((t - first - target) // every + 1) * every
        if pending is None:
            raise ValueError("clip produced no frames on this sampling schedule")
        yield (*pending, item.get("question"))


class Session:
    def __init__(self, engine, config, backend):
        from ov_streaming.local_session import AsyncLocalSession
        from ov_streaming.session import OVSession

        raw = OVSession(
            backend, engine.renderer, "local", enable=[], max_responses=2,
            max_response_tokens=config["answer_tokens"],
            max_visual_frames=config["frames"], compact_to_visual_frames=config["frames"] // 2,
        )
        self.session = AsyncLocalSession(raw)
        self.backend = backend
        self.at_ms = None
        self.number = 0
        self.start = 0
        self.observed = asyncio.Event()
        self.closed = False

    async def events(self):
        async for event in self.session.events():
            rid = event.response_id
            if event.type == "input.done":
                response = self.backend.responses[rid]["number"] if rid else None
                emit("observed", at_ms=self.at_ms, control=event.control, response=response,
                     source_tokens=self.backend.source_tokens, visual_tokens=self.backend.visual_tokens,
                     elapsed_us=elapsed_us(self.start))
                if rid:
                    self.backend.responses[rid]["announced"].set()
                self.observed.set()
            elif event.type == "context.compacted":
                emit("compacted", at_ms=self.at_ms, frames=event.metadata["retained_visual_frames"])
            elif event.type == "response.output_text.done":
                self.backend.responses[rid]["text"] = event.text
            elif event.type == "response.done":
                row = self.backend.responses.pop(rid)
                if event.status == "cancelled":
                    emit("cancelled", response=row["number"], reason=event.reason)
                elif event.status == "completed":
                    if "text" not in row:
                        raise RuntimeError("missing finalized answer")
                    decode_us = (row["last"] - row["first"]) // 1000 if row["tokens"] else 0
                    emit("answer", response=row["number"], text=row["text"], decode_us=decode_us,
                         output_tokens=row["tokens"], truncated=event.reason == "length")
                else:
                    raise RuntimeError(f"response {event.status}: {event.error}")
            elif event.type == "error" or event.status == "failed":
                raise RuntimeError(f"session {event.type}: {event.error}")

        self.closed = True
        self.observed.set()

    async def observe(self, at_ms, question, *, image=None, window=None):
        if not 0 <= at_ms < 2**53 or (self.at_ms is not None and at_ms < self.at_ms):
            emit("rejected", reason="invalid-time")
            raise ValueError("invalid observation time")
        self.at_ms = at_ms
        self.number += 1
        uid = str(self.number)
        self.start = monotonic_ns()
        self.observed.clear()
        if image is not None:
            await self.session.send_frame(image, timestamp_sec=at_ms / 1000, frame_index=at_ms,
                                          fps=1000, question=question, input_id=uid)
        elif window is not None:
            await self.session.send_codec_window(window, question=question, input_id=uid)
        else:
            await self.session.send_question(question, timestamp_sec=at_ms / 1000, input_id=uid)
        # send_* alone only queues work. Return credit after the prefill and
        # observation event. Response branches keep running between inputs.
        await self.session.drain()
        await self.observed.wait()
        if self.closed:
            raise RuntimeError("session closed before observation completed")
        # The pinned upstream duplicate-ID set otherwise grows forever.
        # IDs here are internal, strictly increasing, and never reused.
        self.session.raw_session._input_ids.discard(uid)

    async def handle(self, kind, item, media):
        loop = asyncio.get_running_loop()

        async def decode(fn, *args):
            from PIL import Image
            # Decode only the next observation on a separate CPU thread.
            # A long GOP must not hold the model lock or asyncio event loop.
            try:
                return await loop.run_in_executor(media, fn, *args)
            except (ValueError, OSError, EOFError, OverflowError, SyntaxError,
                    struct.error, zlib.error, Image.DecompressionBombError):
                emit("rejected", reason="invalid-media")
                raise

        if kind == "frame":
            image = await decode(still, item["image"])
            await self.observe(item["at_ms"], item.get("question"), image=image)
        elif kind == "canvases":
            window = await decode(canvases, item)
            await self.observe(item["at_ms"], item.get("question"), window=window)
        elif kind == "clip":
            frames = samples(item)
            try:
                while sample := await decode(next, frames, None):
                    at, image, question = sample
                    await self.observe(at, question, image=image)
            finally:
                await loop.run_in_executor(media, frames.close)
        elif kind == "question":
            await self.observe(item["at_ms"], item["text"])
        elif kind == "cancel":
            number = item["response"]
            match = next((key for key, row in self.backend.responses.items()
                          if row["number"] == number), None)
            accepted = bool(match) and await self.session.cancel_response(match)
            emit("cancel-result", response=number, accepted=accepted)
        else:
            raise ValueError(f"unsupported video observation: {kind}")


async def run_session(reader, engine, config, backend, media):
    current = Session(engine, config, backend)
    async with asyncio.TaskGroup() as group:
        group.create_task(current.events())
        try:
            while line := await reader.readline():
                message = json.loads(line)
                if message == "reset":
                    break
                (kind, item), = message.items()
                await current.handle(kind, item, media)
            await current.session.close()
        except BaseException:
            await current.session.abort()
            raise
    return bool(line)


async def main():
    start = monotonic_ns()
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=16 << 20)
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer)
    phase = "isolation"
    try:
        check_isolation()
        phase = "assets"
        items = json.loads(await reader.readline())
        config = json.loads(await reader.readline())
        prepare(items)
        stage_us = elapsed_us(start)

        # Cancellation may leave a to_thread kernel running. One model worker
        # orders the next call behind it even after the asyncio lock releases.
        phase = "model"
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        with ThreadPoolExecutor(max_workers=1) as media:
            async with load_engine(config) as engine:
                phase = "runtime"
                await serve(reader, engine, config, media, start, stage_us)
    except Exception as error:
        if not rejected:
            emit("failed", reason="memory" if out_of_memory(error) else phase)
        raise SystemExit(1) from None


def out_of_memory(error):
    torch = sys.modules.get("torch")
    oom = (MemoryError, getattr(torch, "OutOfMemoryError", MemoryError))
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, oom):
            return True
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        for cause in (current.__cause__, current.__context__):
            if cause is not None:
                pending.append(cause)
    return False


async def serve(reader, engine, config, media, start, stage_us):
    import torch

    backend = Backend(engine, config["answer_tokens"])
    emit("ready", load_us=elapsed_us(start), stage_us=stage_us,
         allocated_mib=torch.cuda.memory_allocated() >> 20)
    while True:
        torch.cuda.reset_peak_memory_stats()
        more = await run_session(reader, engine, config, backend, media)
        torch.cuda.synchronize()
        emit("reset" if more else "finished",
             peak_mib=torch.cuda.max_memory_allocated() >> 20,
             reserved_mib=torch.cuda.max_memory_reserved() >> 20)
        if not more:
            break


if __name__ == "__main__":
    asyncio.run(main())
