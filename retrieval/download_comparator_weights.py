"""Resume the optional official GerNA checkpoint, verifying size and MD5."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
from pathlib import Path
import time
import urllib.request

from retrieval.comparator_experiment import DEFAULT_ROOT, dump, job_required


def download(root):
    job_required()
    directory = root / "weights"
    final = directory / "Robin_random.pth"
    partial = final.with_suffix(".pth.part")
    url = "https://zenodo.org/api/records/17770641/files/Robin_random.pth/content"
    size, expected_md5 = 143563845, "7b872fa0a4fab775da2b8086c1cbb0ef"
    with (directory / "Robin_random.download.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if final.exists() and final.stat().st_size == size:
            if hashlib.md5(final.read_bytes()).hexdigest() == expected_md5:
                print("Official checkpoint already verified", flush=True)
                return
            raise ValueError("Existing final checkpoint failed official checksum")
        for attempt in range(40):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == size:
                break
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-", "User-Agent": "SMRTnet-research-comparison/1.0"})
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    if offset and response.status != 206:
                        offset = 0
                    if response.status == 206 and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Unexpected HTTP byte range")
                    with partial.open("ab" if offset else "wb") as stream:
                        while True:
                            block = response.read(1024 * 1024)
                            if not block:
                                break
                            stream.write(block)
                print(f"downloaded {partial.stat().st_size}/{size}", flush=True)
            except Exception as error:
                print(f"attempt {attempt + 1}: {error}", flush=True)
                time.sleep(5)
        if not partial.exists() or partial.stat().st_size != size:
            raise ValueError("Incomplete download; not usable as weights")
        if hashlib.md5(partial.read_bytes()).hexdigest() != expected_md5:
            raise ValueError("Official MD5 mismatch")
        partial.replace(final)
        dump(directory / "Robin_random.download.json", dict(url=url, size=size, md5=expected_md5, checksum_verified=True))
        print("Official GerNA checkpoint size and MD5 verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    download(parser.parse_args().root.resolve())
