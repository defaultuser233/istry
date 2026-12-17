import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

BLOCK_SIZE = 256 * 1024


def request_range(url, start, end):
    request = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end}",
            "User-Agent": "chem-ai-downloader/1.0",
        },
    )
    return urllib.request.urlopen(request, timeout=60)


def remote_size(url):
    request = urllib.request.Request(
        url,
        headers={"Range": "bytes=0-0", "User-Agent": "chem-ai-downloader/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        content_range = response.headers.get("Content-Range")
        if not content_range:
            raise ValueError("Server did not return Content-Range")
        match = re.match(r"bytes\s+\d+-\d+/(\d+)", content_range)
        if not match:
            raise ValueError(f"Unexpected Content-Range: {content_range}")
        return int(match.group(1))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, output, chunk_mb, log_path=None, retries=30):
    total = remote_size(url)
    part = output.with_name(output.name + ".part")
    output.parent.mkdir(parents=True, exist_ok=True)
    if part.exists() and part.stat().st_size >= total:
        part.replace(output)
        return total
    downloaded = part.stat().st_size if part.exists() else 0
    chunk_size = chunk_mb * 1024 * 1024
    started = time.perf_counter()
    consecutive_failures = 0
    with part.open("ab") as writer:
        while downloaded < total:
            block_end = min(total - 1, downloaded + chunk_size - 1)
            try:
                response = request_range(url, downloaded, block_end)
            except (urllib.error.URLError, OSError, TimeoutError) as error:
                consecutive_failures += 1
                if consecutive_failures > retries:
                    raise RuntimeError(f"Too many failures at {downloaded}: {error}") from error
                time.sleep(min(30, consecutive_failures * 2))
                continue
            try:
                if response.status != 206:
                    raise RuntimeError(f"Expected HTTP 206, got {response.status}")
                with response:
                    while downloaded <= block_end:
                        payload = response.read(min(BLOCK_SIZE, block_end - downloaded + 1))
                        if not payload:
                            break
                        writer.write(payload)
                        writer.flush()
                        downloaded += len(payload)
                consecutive_failures = 0
            except (urllib.error.URLError, OSError, TimeoutError, RuntimeError) as error:
                consecutive_failures += 1
                if consecutive_failures > retries:
                    raise RuntimeError(f"Download failed at {downloaded}: {error}") from error
                time.sleep(min(30, consecutive_failures * 2))
            elapsed = max(time.perf_counter() - started, 1e-6)
            message = {
                "time_utc": datetime.now(timezone.utc).isoformat(),
                "downloaded": downloaded,
                "total": total,
                "fraction": round(downloaded / total, 4),
                "speed_mb_s": round(downloaded / elapsed / 2**20, 3),
            }
            line = json.dumps(message)
            if log_path:
                try:
                    with log_path.open("a", encoding="utf-8") as log:
                        log.write(line + "\n")
                except OSError:
                    pass
            print(line, flush=True)
    part.replace(output)
    return total


def main():
    parser = argparse.ArgumentParser(description="Resumable HTTP range downloader using urllib")
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-mb", type=int, default=16)
    parser.add_argument("--retries", type=int, default=30)
    parser.add_argument("--sha256", default=None)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    download(args.url, args.output, args.chunk_mb, args.log, args.retries)
    if args.sha256:
        digest = sha256_file(args.output)
        if digest != args.sha256:
            raise ValueError(f"SHA256 mismatch: {digest} != {args.sha256}")


if __name__ == "__main__":
    main()
