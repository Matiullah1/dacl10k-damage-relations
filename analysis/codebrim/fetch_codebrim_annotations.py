"""Reads only selected files out of the 7.9 GB CODEBRIM_original_images.zip on Zenodo, using HTTP range requests,
so the images themselves are never downloaded.

  python -I fetch_codebrim_annotations.py --list                 # print the zip's folders / file types / sizes
  python -I fetch_codebrim_annotations.py --extract "\\.xml$" --out "..\\..\\external\\codebrim"

CODEBRIM: Mundt et al., CVPR 2019, DOI 10.5281/zenodo.2620293. Non-commercial research licence; do not redistribute.
"""
import argparse
import collections
import io
import re
import time
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/2620293/files/CODEBRIM_original_images.zip/content"
UA = "Mozilla/5.0 (academic research script; CODEBRIM annotation reader)"
BLOCK = 256 * 1024


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests, with a small block cache."""

    def __init__(self, url):
        self.url, self.pos, self.cache, self.requests, self.downloaded = url, 0, collections.OrderedDict(), 0, 0
        head = self._fetch(0, 0, raw=True)
        self.size = int(head.headers["Content-Range"].split("/")[1])

    def _fetch(self, start, end, raw=False):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}", "User-Agent": UA})
        for attempt in range(5):
            try:
                resp = urllib.request.urlopen(req, timeout=120)
                if resp.status != 206:
                    raise IOError(f"server ignored the range request (HTTP {resp.status})")
                if raw:
                    resp.read()
                    return resp
                data = resp.read()
                self.requests += 1
                self.downloaded += len(data)
                return data
            except (OSError, urllib.error.URLError) as e:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    def _block(self, i):
        if i not in self.cache:
            start = i * BLOCK
            self.cache[i] = self._fetch(start, min(start + BLOCK, self.size) - 1)
            if len(self.cache) > 64:
                self.cache.popitem(last=False)
        return self.cache[i]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        n = min(len(b), self.size - self.pos)
        out = bytearray()
        while len(out) < n:
            i, off = divmod(self.pos + len(out), BLOCK)
            out += self._block(i)[off: off + n - len(out)]
        b[:n] = out
        self.pos += n
        return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--extract", help="regex on archive paths to extract")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "external" / "codebrim"))
    a = ap.parse_args()

    rf = RangeFile(URL)
    zf = zipfile.ZipFile(io.BufferedReader(rf, buffer_size=BLOCK))
    infos = zf.infolist()
    print(f"archive {rf.size / 1e9:.2f} GB, {len(infos)} entries; index read with {rf.requests} requests, {rf.downloaded / 1e6:.2f} MB")

    if a.list:
        by_ext = collections.Counter()
        size_ext = collections.Counter()
        folders = collections.Counter()
        for i in infos:
            if i.is_dir():
                continue
            ext = Path(i.filename).suffix.lower() or "(none)"
            by_ext[ext] += 1
            size_ext[ext] += i.file_size
            folders[str(Path(i.filename).parent)] += 1
        for ext, n in by_ext.most_common():
            print(f"  {ext:<8} {n:>6} files  {size_ext[ext] / 1e6:>10.1f} MB")
        print("folders:")
        for f, n in folders.most_common(15):
            print(f"  {n:>6}  {f}")
        print("examples:", [i.filename for i in infos if not i.is_dir()][:5])

    if a.extract:
        pat = re.compile(a.extract)
        chosen = sorted((i for i in infos if not i.is_dir() and pat.search(i.filename)), key=lambda i: i.header_offset)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for k, i in enumerate(chosen, 1):
            target = out / i.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(i))
            if k % 200 == 0:
                print(f"  {k}/{len(chosen)} files, {rf.downloaded / 1e6:.1f} MB downloaded, {time.time() - t0:.0f}s")
        print(f"extracted {len(chosen)} files ({sum(i.file_size for i in chosen) / 1e6:.2f} MB) to {out}; "
              f"total downloaded {rf.downloaded / 1e6:.1f} MB in {rf.requests} requests")


if __name__ == "__main__":
    main()
