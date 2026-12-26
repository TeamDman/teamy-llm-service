# SPDX-License-Identifier: MPL-2.0
"""Windows stdlib only. Provision pinned public data or generate synthetic fixtures."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request


REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / ".local" / "onevision-4b-54305f378a84"
LOCK = json.loads((REPO / "python/onevision.lock.json").read_text(encoding="utf-8"))
PACKING = json.loads((REPO / "python/onevision-codec.lock.json").read_text(encoding="utf-8"))
PODMAN = ["podman.exe", "--connection", "podman-machine-arch-review"]


def public_url(url):
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" or u.username or u.password or not u.hostname or not (
        u.hostname in {"huggingface.co", "hf.co", "github.com", "raw.githubusercontent.com",
                       "release-assets.githubusercontent.com", "objects.githubusercontent.com",
                       "files.pythonhosted.org", "test-files.pythonhosted.org"}
        or u.hostname.endswith((".hf.co", ".huggingface.co"))
    ):
        raise ValueError("unexpected artifact origin")
    return url


class PublicOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, public_url(newurl))


def url_for(item):
    folder, name = item["path"].split("/", 1)
    if folder == "checkpoint":
        return LOCK["model"] + name
    if folder == "upstream":
        return LOCK["stream"] + name
    return item["url"]


def verify(path, item):
    if not path.resolve().is_relative_to(CACHE.resolve()):
        raise ValueError(f"asset outside cache: {path}")
    if path.stat().st_size != item["size"]:
        raise ValueError(f"size mismatch: {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")


def provision(files, download):
    required = 0
    for item in files:
        path = CACHE / item["path"]
        if not path.resolve().is_relative_to(CACHE.resolve()):
            raise ValueError(f"asset outside cache: {path}")
        if path.exists():
            verify(path, item)
        else:
            if not download:
                raise FileNotFoundError(path)
            required += item["size"]
    volume = next(p for p in (CACHE, *CACHE.parents) if p.exists())
    if required > shutil.disk_usage(volume).free:
        raise OSError(f"need {required} bytes for missing assets")
    if not required:
        return
    # No account token, repository checkout, pip, installation or shared Hub cache.
    opener = urllib.request.build_opener(PublicOnly)
    for item in files:
        target = CACHE / item["path"]
        if target.exists():
            verify(target, item)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        if not partial.resolve().is_relative_to(CACHE.resolve()):
            raise ValueError(f"partial artifact outside cache: {partial}")
        resume = partial.exists()
        if partial.is_symlink() or (resume and not partial.is_file()):
            raise ValueError(f"refusing a linked or special partial artifact: {partial}")
        offset = partial.stat().st_size if resume else 0
        if offset < item["size"]:
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(public_url(url_for(item)), headers=headers)
            with opener.open(request, timeout=120) as response:
                if offset and (response.status != 206 or
                               not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                    raise OSError(f"server could not resume {partial} at {offset}")
                with partial.open("ab" if resume else "xb") as dest:
                    while chunk := response.read(4 << 20):
                        if dest.tell() + len(chunk) > item["size"]:
                            raise OSError(f"oversized artifact: {partial}")
                        dest.write(chunk)
        try:
            verify(partial, item)
        except ValueError as exc:
            raise ValueError(f"corrupt partial download preserved for inspection: {partial}") from exc
        partial.rename(target)
        print(f"verified {item['path']}", flush=True)


# These two bootstraps execute inside the offline, CPU-only containers.
GENERATE = """
from pathlib import Path
import sys, zipfile
with zipfile.ZipFile(next(Path('/assets/wheels').glob('av-*.whl'))) as z:
    z.extractall('/tmp/packages')
sys.path.insert(0, '/tmp/packages')
"""
PACK = """
from pathlib import Path
import os, tarfile, zipfile
root = Path('/assets/codec')
with tarfile.open(next(root.glob('*.tar.gz'))) as tar:
    tar.extractall('/tmp/runtime', filter='data')
for wheel in root.glob('*.whl'):
    with zipfile.ZipFile(wheel) as z:
        z.extractall('/tmp/py311')
exe = '/tmp/runtime/python/bin/python3.11'
code = "import sys\\nsys.path.extend(['/tmp/py311', '/assets/upstream/src/ov_streaming'])\\n"
os.execv(exe, [exe, '-I', '-B', '-c', code + SOURCE, 'pack'])
"""


def cpu_stage(pack, data):
    source = (REPO / "python/onevision_fixtures.py").read_text(encoding="utf-8")
    parent = CACHE.resolve()
    if not parent.drive or len(parent.drive) != 2:
        raise ValueError("OneVision pilot requires a local Windows drive")
    base = f"/mnt/{parent.drive[0].lower()}/{parent.as_posix()[3:]}"
    if any(c in base for c in ":\n\r"):
        raise ValueError("unexpected character in mount path")
    image = subprocess.check_output(
        PODMAN + ["image", "inspect", "--format", "{{.Id}} {{.Digest}}", LOCK["image"]],
        text=True, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if image.strip() != LOCK["image"] + " " + LOCK["digest"]:
        raise RuntimeError("CPU fixture image ID or digest differs from runtime lock")
    argv = PODMAN + [
        "run", "--rm", "--pull=never", "--net=none", "--http-proxy=false", "--no-hosts",
        "--user=10001:10001", "--cap-drop=all", "--security-opt=no-new-privileges",
        "--read-only", "--ipc=private", "--workdir=/tmp", "--pids-limit=128",
        "--tmpfs=/tmp:rw,nosuid,nodev,size=1536m", "--env=HOME=/tmp",
        "--memory=4g", "--cpus=3", "--timeout=150", "--entrypoint=/usr/bin/python", "-i",
    ]
    for item in LOCK["files"] + PACKING["files"]:
        path = item["path"]
        if pack:
            include = path.startswith("codec/") or path == "upstream/src/ov_streaming/codec.py"
        else:
            include = path.startswith("wheels/av-")
        if include:
            verify(CACHE / path, item)
            argv.append(f"--volume={base}/{path}:/assets/{path}:ro")
    program = "SOURCE = " + repr(source) + "\n" + PACK if pack else GENERATE + source
    result = subprocess.run(
        argv + [LOCK["image"], "-I", "-B", "-c", program, "generate"], check=True, input=data,
        stdout=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return result.stdout


def fixtures(with_codec):
    rootless = subprocess.check_output(
        PODMAN + ["info", "--format", "{{.Host.Security.Rootless}}"],
        text=True, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if rootless.strip() != "true":
        raise RuntimeError("rootless Podman required")
    raw = cpu_stage(False, b"")
    data = json.loads(raw)
    if with_codec:
        # Only locally generated media ever enters the isolated codec guest.
        payload = {"clips": [{k: c[k] for k in ("id", "mp4", "fps")} for c in data["clips"]]}
        bundle = json.loads(cpu_stage(True, json.dumps(payload).encode()))
        # Native output supplies only the I+P arrays and measurements.
        for clip, item in zip(data["clips"], bundle["clips"], strict=True):
            if item["id"] != clip["id"]:
                raise ValueError("wrong clip order")
            clip.update({k: item[k] for k in ("windows", "codec_ms", "selected_frames")})
    output = CACHE / "fixtures"
    if not output.resolve().is_relative_to(CACHE):
        raise ValueError("fixture directory must be inside the cache")
    output.mkdir(exist_ok=True)
    if any(f.is_symlink() for f in output.iterdir()):
        raise ValueError("refusing linked fixture files")
    (output / "square.png").write_bytes(base64.b64decode(data["square"], validate=True))
    for clip in data["clips"]:
        (output / f"clip-{clip['id']}.mp4").write_bytes(base64.b64decode(clip["mp4"], validate=True))
    for screen in data["screens"]:
        (output / f"screen-{screen['at_ms']}.png").write_bytes(base64.b64decode(screen["png"], validate=True))
    (output / "observations.json").write_text(json.dumps(data), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "verify", "fixtures"))
    parser.add_argument("--cache", type=Path, default=CACHE, help="local --onevision-cache directory")
    parser.add_argument("--with-codec", action="store_true",
                        help="include the optional synthetic-only TestPyPI CPU decoder assets")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("this reproduction harness targets Windows with Podman on WSL")
    # Match the service's local verbatim-drive support. Reject UNC and
    # device prefixes before resolving, even for a read-only verification.
    raw = str(args.cache)
    if raw.startswith("\\\\?\\") and len(raw) >= 7 and raw[4].isascii() and raw[4].isalpha() and raw[5:7] == ":\\":
        args.cache = Path(raw[4:])
    if args.cache.drive and len(args.cache.drive) != 2:
        parser.error("--cache must be a local Windows path")
    CACHE = args.cache.resolve()
    if len(CACHE.drive) != 2:
        parser.error("--cache must resolve to a local Windows drive")
    if args.action == "fixtures":
        fixtures(args.with_codec)
    else:
        selected = LOCK["files"] + (PACKING["files"] if args.with_codec else [])
        provision(selected, args.action == "fetch")
        print(f"verified {len(selected)} pinned files under {CACHE}")
