# SPDX-License-Identifier: MPL-2.0
"""Build deterministic CFR test clips and timestamped screens in an offline container."""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from fractions import Fraction

from PIL import Image, ImageDraw, ImageFont


def panel(number, flash=None):
    image = Image.new("RGB", (576, 336), "#15191e")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 575, 47), fill="#37404a")
    draw.text((16, 11), f"ID {number}", fill="white", font=ImageFont.load_default(size=22))
    draw.rectangle((96, 72, 479, 311), outline="#6c7782", width=2)
    if flash:
        draw.ellipse((192, 96, 383, 287), fill=flash)
    return image


def encode_clip(number, color, fps):
    import av

    data = BytesIO()
    with av.open(data, mode="w", format="mp4") as video:
        stream = video.add_stream("libx264", rate=fps)
        encoder = stream.codec_context
        encoder.width, encoder.height, encoder.pix_fmt = 576, 336, "yuv420p"
        encoder.options = {"crf": "15", "bf": "0", "sc_threshold": "0", "g": str(fps), "threads": "1"}
        for i in range(2 * fps):
            # A 1/6 s flash, beginning 1/4 s after the second keyframe.
            flash = color if 15 * fps <= i * 12 < 17 * fps else None
            frame = av.VideoFrame.from_image(panel(number, flash))
            frame.pts, frame.time_base = i, Fraction(1, fps)
            video.mux(stream.encode(frame))
        video.mux(stream.encode())
    return base64.b64encode(data.getvalue()).decode("ascii")


def sample(raw, fps, phase, color):
    """Validate the decoded presentation clock and actual 1/6 second flash."""
    import av

    samples = []
    count = 0
    with av.open(BytesIO(raw), format="mp4") as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 1
        for i, frame in enumerate(video.decode(stream)):
            if frame.is_corrupt or frame.pts * frame.time_base != Fraction(i, fps):
                raise ValueError("unexpected H.264 presentation clock")
            image = frame.to_image()
            red, green, blue = image.getpixel((288, 192))
            expected = color if 15 * fps <= 12 * i < 17 * fps else None
            actual = None if max(red, green, blue) < 60 else (
                "red" if red > 200 and green < 60 else "yellow" if red > 200 and green > 200 else "?"
            )
            if actual != expected:
                raise ValueError(f"unexpected flash at frame {i}: {actual}, expected {expected}")
            if (1000 * i - phase * fps) % (500 * fps) == 0:
                samples.append({"at_ms": round(i * 1000 / fps), "png": png(image)})
            count += 1
    if count != 2 * fps or len(samples) != 4:
        raise ValueError("wrong source or sampled frame count")
    return samples


def build_clip(number, color, fps):
    mp4 = encode_clip(number, color, fps)
    raw = base64.b64decode(mp4, validate=True)
    clip = {"id": number, "fps": fps, "color": color, "mp4": mp4,
            "sha256": hashlib.sha256(raw).hexdigest(), "samples": {}}
    for phase in (0, 250):
        clip["samples"][str(phase)] = sample(raw, fps, phase, color)
    return clip


def fixtures():
    square = Image.new("RGB", (576, 336), "white")
    ImageDraw.Draw(square).rectangle((160, 48, 400, 288), fill="blue")
    return {
        "square": png(square),
        "clips": [
            build_clip(n, c, fps)
            for n, c, fps in ((37, "red", 12), (82, "yellow", 24), (54, None, 12))
        ],
        "screens": [
            {"at_ms": ms, "png": png(panel(n, c))}
            for ms, n, c in ((0, 27, "red"), (83, 27, "red"), (900, 45, "green"),
                             (913, 45, "blue"), (2220, 67, "yellow"), (2580, 92, "purple"))
        ],
    }


def png(im):
    buf = BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def pack(clip):
    import codec

    path = Path(f"/tmp/input-{clip['id']}.mp4")
    path.write_bytes(base64.b64decode(clip["mp4"], validate=True))
    runs = []
    for _ in range(3):
        windows = []
        start = time.perf_counter()
        stats = codec.stream_codec_video(
            path, windows.append,
            config=codec.CodecConfig(strategy="rdo", p_canvases=1, pixel_budget=258048, max_seconds=2),
            source_fps=clip["fps"], source_size=(576, 336),
        )
        runs.append(round(1000 * (time.perf_counter() - start), 3))
    clip["codec_ms"] = runs
    if len(windows) != 2 or any(w.strategy != "rdo" or w.patch_size != 16 for w in windows):
        raise ValueError(f"expected two 16-pixel RDO windows: {stats}")
    clip["windows"] = [
        {"end": w.timestamp_sec, "images": [png(im) for im in w.images],
         "positions": w.positions.tolist()} for w in windows
    ]
    clip["selected_frames"] = [sorted(set(w.positions[..., 0].ravel().tolist())) for w in windows]


if __name__ == "__main__":
    if sys.argv[1:] == ["pack"]:
        data = json.load(sys.stdin)
        for item in data["clips"]:
            pack(item)
    elif sys.argv[1:] == ["generate"]:
        data = fixtures()
    else:
        raise SystemExit("choose generate or pack")
    print(json.dumps(data))
