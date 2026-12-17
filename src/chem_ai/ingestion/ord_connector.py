import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path

from chem_ai.ingestion.base import DatasetConnector
from chem_ai.ingestion.ord import download_all, load_or_create_manifest, verify

LOGGER = logging.getLogger("chem_ai.ingestion.ord")


class OrdsConnector(DatasetConnector):
    def __init__(self, manifest_path, raw_dir, workers=2, log_path=None, refresh_manifest=False):
        self.manifest_path = Path(manifest_path)
        self.raw_dir = Path(raw_dir)
        self.workers = workers
        self.log_path = Path(log_path) if log_path else None
        self.refresh_manifest = refresh_manifest

    def _log(self, event):
        record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **event}
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, default=str) + "\n")
        LOGGER.info(json.dumps(record, default=str))
        return record

    def manifest(self):
        return load_or_create_manifest(self.manifest_path, self.refresh_manifest)

    def verify(self):
        manifest = self.manifest()
        failed_paths = []
        verified = 0
        verified_bytes = 0
        for entry in manifest["files"]:
            path = self.raw_dir / Path(entry["path"]).relative_to("data")
            if verify(path, entry):
                verified += 1
                verified_bytes += entry["bytes"]
            else:
                failed_paths.append(entry["path"])
        summary = {
            "event": "verify",
            "dataset": "ORD",
            "revision": manifest["revision"],
            "expected_files": manifest["file_count"],
            "verified": verified,
            "skipped": 0,
            "failed": len(failed_paths),
            "verified_bytes": verified_bytes,
            "failed_paths": failed_paths,
        }
        return self._log(summary)

    def download(self):
        manifest = self.manifest()
        try:
            result = download_all(manifest, self.raw_dir, self.workers)
        except Exception as error:
            self._log(
                {
                    "event": "download",
                    "dataset": "ORD",
                    "status": "failed",
                    "downloaded": 0,
                    "skipped": 0,
                    "failed": 1,
                    "error": str(error),
                }
            )
            raise
        summary = {
            "event": "download",
            "dataset": "ORD",
            "revision": manifest["revision"],
            "status": "completed",
            "downloaded": result["downloaded"],
            "skipped": result["already_verified"],
            "failed": 0,
        }
        return self._log(summary)

    def parse(self, output, seed=42, max_source=256, max_target=128, limit_files=0):
        from chem_ai.datasets.ord_corpus import prepare

        output = Path(output)
        prepare(self.raw_dir, self.manifest_path, output, seed, max_source, max_target, limit_files)
        summary = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self._log(
            {
                "event": "parse",
                "dataset": "ORD",
                "status": "completed",
                "output": str(output),
                "accepted_source_records": summary["accepted_source_records"],
                "failed": 0,
            }
        )
        return summary


def main():
    parser = argparse.ArgumentParser(description="Unified ORD dataset connector")
    parser.add_argument("action", choices=("manifest", "verify", "download", "parse"))
    parser.add_argument(
        "--manifest", type=Path, default=Path("metadata/ord-data-5274485bd65df23794517aef6a3f6e0ac982a8ce.json")
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ord-full"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--log", type=Path, default=Path("metadata/ingestion-log.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/ord-full-v1"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    connector = OrdsConnector(args.manifest, args.raw_dir, args.workers, args.log)
    if args.action == "manifest":
        manifest = connector.manifest()
        print(json.dumps(manifest, indent=2, sort_keys=True))
    elif args.action == "verify":
        print(json.dumps(connector.verify(), indent=2))
    elif args.action == "download":
        print(json.dumps(connector.download(), indent=2))
    else:
        print(json.dumps(connector.parse(args.output), indent=2))


if __name__ == "__main__":
    main()
