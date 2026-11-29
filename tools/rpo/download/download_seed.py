"""Download BONES-SEED archives (soma_uniform BVH, optional g1 CSV) without printing signed URLs.

No tokens are read from this file. Hugging Face gated access: run `hf auth login` in your own shell
if you use --source hf. ModelScope is the default (no login in this script).

  python tools/rpo/download/download_seed.py --file soma_uniform.tar.gz --out-dir /path/to/seed
  python tools/rpo/download/download_seed.py --file soma_uniform.tar.gz --out-dir /path/to/seed --extract
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/128.0.0.0 Safari/537.36"
FILES = {
    "soma_uniform.tar.gz": {
        "modelscope": "https://www.modelscope.cn/datasets/bones-studio/seed/resolve/master/soma_uniform.tar.gz",
        "hf": "https://huggingface.co/datasets/bones-studio/seed/resolve/main/soma_uniform.tar.gz",
        "size": 45_188_088_297,
    },
    "soma_proportional.tar.gz": {
        "modelscope": "https://www.modelscope.cn/datasets/bones-studio/seed/resolve/master/soma_proportional.tar.gz",
        "hf": "https://huggingface.co/datasets/bones-studio/seed/resolve/main/soma_proportional.tar.gz",
        "size": 45_468_083_856,
    },
    "g1.tar.gz": {
        "modelscope": "https://www.modelscope.cn/datasets/bones-studio/seed/resolve/master/g1.tar.gz",
        "hf": "https://huggingface.co/datasets/bones-studio/seed/resolve/main/g1.tar.gz",
        "size": 23_499_973_647,
    },
}


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.HTTPRedirectHandler())


def _open(url: str, headers: dict[str, str]):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **headers})
    return _opener().open(req, timeout=60)


def resolved_size(public_url: str, fallback: int) -> int:
    try:
        with _open(public_url, {"Range": "bytes=0-0"}) as resp:
            cr = resp.headers.get("Content-Range") or ""
            if "/" in cr:
                return int(cr.rsplit("/", 1)[1])
            cl = resp.headers.get("Content-Length")
            if cl and int(cl) > 1:
                return int(cl)
    except (urllib.error.URLError, TimeoutError, ValueError):
        pass
    return fallback


def download_parts(public_url: str, dest: Path, size: int, n: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_dir = dest.parent / f".{dest.name}.parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    chunk = size // n
    ranges = []
    for i in range(n):
        start = i * chunk
        end = size - 1 if i == n - 1 else (i + 1) * chunk - 1
        ranges.append((i, start, end, end - start + 1))

    for i, start, end, expected in ranges:
        path = part_dir / f"p{i}"
        if path.is_file() and path.stat().st_size == expected:
            print(f"[dl] p{i} already {expected}", flush=True)
            continue
        print(f"[dl] start p{i} bytes {expected}", flush=True)
        tmp = path.with_suffix(".tmp")
        with _open(public_url, {"Range": f"bytes={start}-{end}"}) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, length=8 * 1024 * 1024)
        got = tmp.stat().st_size
        if got != expected:
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"p{i} size {got} != {expected}")
        tmp.replace(path)
        print(f"[dl] p{i} ok", flush=True)

    print("[dl] concatenating", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with tmp.open("wb") as out:
        for i, _, _, expected in ranges:
            path = part_dir / f"p{i}"
            with path.open("rb") as src:
                shutil.copyfileobj(src, out, length=8 * 1024 * 1024)
    if tmp.stat().st_size != size:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"assembled size {tmp.stat().st_size} != {size}")
    tmp.replace(dest)
    print(f"[dl] assembled {size}", flush=True)


def extract_tar(archive: Path, out_dir: Path) -> None:
    print(f"[dl] extracting {archive.name}", flush=True)
    with tarfile.open(archive, "r:*") as tar:
        tar.extractall(out_dir)
    print("[dl] extract done", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", choices=sorted(FILES), default="soma_uniform.tar.gz")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for the archive (and extract)")
    parser.add_argument("--source", choices=("modelscope", "hf"), default="modelscope")
    parser.add_argument("--parts", type=int, default=8)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    spec = FILES[args.file]
    url = spec[args.source]
    out_dir = args.out_dir.expanduser().resolve()
    dest = out_dir / args.file
    print(f"[dl] file={args.file} source={args.source} dest={dest}", flush=True)
    size = resolved_size(url, spec["size"])
    print(f"[dl] size={size} parts={args.parts}", flush=True)
    if dest.is_file() and dest.stat().st_size == size:
        print("[dl] archive already complete", flush=True)
    else:
        download_parts(url, dest, size, max(1, args.parts))
    if args.extract:
        extract_tar(dest, out_dir)


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as exc:
        print(f"download failed HTTP {exc.code} (gated? accept the BONES-SEED terms, then hf auth login for --source hf)", file=sys.stderr)
        raise SystemExit(1) from None
