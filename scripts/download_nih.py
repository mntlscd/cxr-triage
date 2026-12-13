"""Download NIH ChestX-ray14 from Kaggle and store every image downscaled.

The Kaggle archive is about 45 GB. Instead of saving it, this script reads the
zip's central directory over HTTP range requests, then downloads the archive in
contiguous chunks and resizes each PNG to SIZE x SIZE grayscale as it arrives.
Only the small images (a few GB) are written to disk. Finished chunks are
recorded, so an interrupted run resumes where it stopped.

Needs a Kaggle API token in ~/.kaggle/kaggle.json.
Usage: python scripts/download_nih.py [--out data/nih256] [--size 256] [--workers 4]
"""
import argparse
import io
import json
import os
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/nih-chest-xrays/data"
CHUNK_BYTES = 256 * 1024 * 1024
KEEP_FILES = ("Data_Entry_2017.csv", "BBox_List_2017.csv", "train_val_list.txt", "test_list.txt")


def signed_url():
    k = json.load(open(Path.home() / ".kaggle" / "kaggle.json"))
    r = requests.get(DATASET_URL, auth=(k["username"], k["key"]), allow_redirects=False, timeout=60)
    r.raise_for_status()
    return r.headers["Location"]


URL = {"u": None}   # current signed URL; refreshed when it expires


def get_range(_url, start, end, tries=8):
    """Bytes [start, end] inclusive, with retries. Re-signs the URL on 400/403 (expired link)."""
    for i in range(tries):
        try:
            r = requests.get(URL["u"], headers={"Range": f"bytes={start}-{end}"}, timeout=300)
            if r.status_code == 206 and len(r.content) == end - start + 1:
                return r.content
            if r.status_code in (400, 401, 403):
                URL["u"] = signed_url()
        except requests.RequestException:
            pass
        time.sleep(min(2 ** i, 60))
    raise RuntimeError(f"range {start}-{end} failed")


class HTTPFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP range requests (used for the zip directory)."""

    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        b[:n] = get_range(self.url, self.pos, self.pos + n - 1)
        self.pos += n
        return n


def member_bytes(buf, base, info):
    """Extract one member's uncompressed bytes from a downloaded chunk starting at file offset `base`."""
    o = info.header_offset - base
    sig, = struct.unpack("<I", buf[o:o + 4])
    assert sig == 0x04034B50, f"bad local header for {info.filename}"
    n, e = struct.unpack("<HH", buf[o + 26:o + 30])
    start = o + 30 + n + e
    raw = buf[start:start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        return raw
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(raw, -15)
    raise ValueError(f"unsupported compression {info.compress_type}")


def process_chunk(url, members, out_img, size):
    base = members[0].header_offset
    last = members[-1]
    end = last.header_offset + 30 + len(last.filename.encode()) + 1024 + last.compress_size  # local extra field slack
    buf = get_range(url, base, end)
    for m in members:
        data = member_bytes(buf, base, m)
        img = Image.open(io.BytesIO(data)).convert("L")       # some NIH PNGs are RGBA
        img.resize((size, size), Image.BILINEAR, reducing_gap=3.0).save(out_img / Path(m.filename).name)
    return len(members), len(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/nih256")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-chunks", type=int, default=0, help="for a quick test run")
    args = ap.parse_args()
    out = Path(args.out)
    out_img = out / "images"
    out_img.mkdir(parents=True, exist_ok=True)
    done_file = out / "chunks_done.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()

    url = URL["u"] = signed_url()
    size = int(requests.head(url, timeout=60).headers["Content-Length"])
    zf = zipfile.ZipFile(io.BufferedReader(HTTPFile(url, size), buffer_size=4 * 1024 * 1024))
    infos = sorted(zf.infolist(), key=lambda i: i.header_offset)
    print(f"archive {size / 1e9:.1f} GB, {len(infos)} members", flush=True)

    for name in KEEP_FILES:                                  # metadata files, saved as-is
        hits = [i for i in infos if Path(i.filename).name == name]
        if hits and not (out / name).exists():
            (out / name).write_bytes(zf.read(hits[0]))
            print("saved", name, flush=True)

    pngs = [i for i in infos if i.filename.endswith(".png")]
    chunks, cur, cur_bytes = [], [], 0
    for i in pngs:
        cur.append(i)
        cur_bytes += i.compress_size
        if cur_bytes >= CHUNK_BYTES:
            chunks.append(cur)
            cur, cur_bytes = [], 0
    if cur:
        chunks.append(cur)
    todo = [(k, c) for k, c in enumerate(chunks) if str(k) not in done]
    if args.max_chunks:
        todo = todo[:args.max_chunks]
    print(f"{len(pngs)} images in {len(chunks)} chunks, {len(todo)} to do", flush=True)

    t0, got_bytes, got_imgs = time.time(), 0, 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(process_chunk, url, c, out_img, args.size): k for k, c in todo}
        for f in as_completed(futs):
            n, b = f.result()
            got_imgs += n
            got_bytes += b
            with open(done_file, "a") as fh:
                fh.write(f"{futs[f]}\n")
            dt = time.time() - t0
            print(f"chunk {futs[f]} ok | {got_imgs} imgs | {got_bytes / 1e9:.1f} GB | "
                  f"{got_bytes / dt / 1e6:.1f} MB/s | {time.strftime('%H:%M:%S')}", flush=True)
    n_out = len(os.listdir(out_img))
    print(f"DONE: {n_out} images in {out_img} (expected {len(pngs)})", flush=True)


if __name__ == "__main__":
    main()
