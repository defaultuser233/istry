import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.parse import urljoin
from urllib.request import Request, urlopen

REVISION = "5274485bd65df23794517aef6a3f6e0ac982a8ce"
CATALOG_REVISION = "6eab1584f228ef2a814c6a63569cb6c842cea2cb"
REPOSITORY = "open-reaction-database/ord-data"
API_URL = (
    f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{CATALOG_REVISION}?recursive=true&expand=true&limit=50"
)
FILE_COUNT = 94
TOTAL_BYTES = 1_285_631_196
LICENSE = "CC-BY-SA-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
USER_AGENT = "chem-ai-ord-downloader/0.1"


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch_manifest():
    url = API_URL
    files = []
    while url:
        request = Request(url, headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=30) as response:
            items = json.load(response)
            link = response.headers.get("Link", "")
        for item in items:
            path = item.get("path", "")
            if item.get("type") != "file" or not path.startswith("data/") or not path.endswith(".parquet"):
                continue
            lfs = item.get("lfs", {})
            files.append(
                {
                    "path": path,
                    "bytes": item["size"],
                    "sha256": lfs["oid"],
                    "url": f"https://media.githubusercontent.com/media/{REPOSITORY}/{REVISION}/{path}",
                }
            )
        next_link = re.search(r'<([^>]+)>; rel="next"', link)
        url = urljoin(url, next_link.group(1)) if next_link else None

    files.sort(key=lambda item: item["path"])
    if len(files) != FILE_COUNT or sum(item["bytes"] for item in files) != TOTAL_BYTES:
        raise ValueError(
            f"ORD revision inventory changed: {len(files)} files, {sum(item['bytes'] for item in files)} bytes"
        )
    if len({item["path"] for item in files}) != FILE_COUNT:
        raise ValueError("ORD file inventory contains duplicate paths")
    return {
        "source": "Open Reaction Database",
        "repository": REPOSITORY,
        "revision": REVISION,
        "catalog_revision": CATALOG_REVISION,
        "license": LICENSE,
        "license_url": LICENSE_URL,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": files,
    }


def load_or_create_manifest(path, refresh=False):
    if path.exists() and not refresh:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (
            manifest.get("revision") != REVISION
            or manifest.get("catalog_revision") != CATALOG_REVISION
            or manifest.get("file_count") != FILE_COUNT
        ):
            raise ValueError(f"Unexpected ORD manifest: {path}")
        files = manifest.get("files", [])
        if len(files) != FILE_COUNT or sum(item.get("bytes", 0) for item in files) != TOTAL_BYTES:
            raise ValueError(f"ORD manifest failed inventory validation: {path}")
        return manifest

    manifest = fetch_manifest()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return manifest


def verify(path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"]


def download_one(root, entry):
    relative = Path(entry["path"]).relative_to("data")
    target = root / relative
    if verify(target, entry):
        return "verified", target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    if partial.exists() and partial.stat().st_size > entry["bytes"]:
        partial.unlink()

    for attempt in range(10):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == entry["bytes"]:
            if verify(partial, entry):
                partial.replace(target)
                return "resumed", target
            partial.unlink()
            offset = 0
        headers = {"User-Agent": USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            request = Request(entry["url"], headers=headers)
            with urlopen(request, timeout=90) as response:
                status = getattr(response, "status", response.getcode())
                append = offset > 0 and status == 206
                if append:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise ValueError(f"Unexpected Content-Range for {entry['path']}: {content_range}")
                with partial.open("ab" if append else "wb") as file:
                    while chunk := response.read(1024 * 1024):
                        file.write(chunk)
            if verify(partial, entry):
                partial.replace(target)
                return "downloaded", target
            if partial.stat().st_size >= entry["bytes"]:
                actual = sha256(partial)
                partial.unlink()
                raise ValueError(f"ORD checksum mismatch for {entry['path']}: {actual}")
        except (OSError, TimeoutError, ValueError) as error:
            if attempt == 9:
                raise RuntimeError(f"Failed downloading {entry['path']}: {error}") from error
            time.sleep(min(2**attempt, 30))
    raise RuntimeError(f"Failed downloading {entry['path']}")


def download_all(manifest, root, workers):
    root.mkdir(parents=True, exist_ok=True)
    downloaded = verified = 0
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for entry in manifest["files"]:
            path = root / Path(entry["path"]).relative_to("data")
            print(f"queued: {entry['path']} ({entry['bytes']} bytes)", flush=True)
            futures[pool.submit(download_one, root, entry)] = entry
        for future in as_completed(futures):
            try:
                status, path = future.result()
            except Exception as error:
                failures.append({"path": futures[future]["path"], "error": str(error)})
                print(f"failed: {futures[future]['path']}: {error}", flush=True)
                continue
            if status == "verified":
                verified += 1
            else:
                downloaded += 1
            print(f"{status}: {path}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} ORD files remain incomplete; rerun to retry them: {failures[:5]}")
    return {"downloaded": downloaded, "already_verified": verified}


def main():
    parser = argparse.ArgumentParser(description="Download and verify a pinned ORD Parquet corpus")
    parser.add_argument("--manifest", type=Path, default=Path(f"metadata/ord-data-{REVISION}.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ord-full"))
    parser.add_argument("--workers", type=positive, default=4)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--refresh-manifest", action="store_true")
    args = parser.parse_args()
    manifest = load_or_create_manifest(args.manifest, args.refresh_manifest)
    print(json.dumps({key: manifest[key] for key in ("revision", "file_count", "total_bytes", "license")}), flush=True)
    if not args.manifest_only:
        print(json.dumps(download_all(manifest, args.raw_dir, args.workers)), flush=True)


if __name__ == "__main__":
    main()
