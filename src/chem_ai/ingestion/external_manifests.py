import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

USPTO_ARTICLE = {
    "source": "Chemical reactions from US patents (1976-Sep2016)",
    "article_id": 5104873,
    "doi": "10.6084/m9.figshare.5104873.v1",
    "article_url": "https://figshare.com/articles/dataset/Chemical_reactions_from_US_patents_1976-Sep2016_/5104873",
    "metadata_api": "https://api.figshare.com/v2/articles/5104873",
    "license": {"name": None, "url": None, "status": "unknown_pending_review"},
    "usage_tier": "blocked_pending_license_review",
    "training_status": "prohibited_until_license_verified",
}
USPTO_FILES = [
    {
        "name": "1976_Sep2016_USPTOgrants_smiles.7z",
        "url": "https://ndownloader.figshare.com/files/8664379",
        "size": 75191394,
        "md5": "b0d94806fe7479fad6db9b894cff858e",
    },
    {
        "name": "2001_Sep2016_USPTOapplications_smiles.7z",
        "url": "https://ndownloader.figshare.com/files/8664370",
        "size": 87597379,
        "md5": "9c35a32067329abf2bdbdac5f4820286",
    },
    {
        "name": "1976_Sep2016_USPTOgrants_cml.7z",
        "url": "https://ndownloader.figshare.com/files/8664364",
        "size": 640780116,
        "md5": "d9f5602a2d656d1bc964f77165500ce0",
    },
    {
        "name": "2001_Sep2016_USPTOapplications_cml.7z",
        "url": "https://ndownloader.figshare.com/files/8664367",
        "size": 691094961,
        "md5": "28da557ce6403eca7bb58d8fa8afafac",
    },
    {
        "name": "cml_xsd.zip",
        "url": "https://ndownloader.figshare.com/files/8664388",
        "size": 2043,
        "md5": "e8958277ad438aecce43a9a8859c79cf",
    },
]
CHEMBL_BASE_URL = "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/"
CHEMBL_RELEASE = "chembl_37"
CHEMBL_MAIN_FILE = "chembl_37_postgresql.tar.gz"
CHEMBL_DOCS = (
    "LICENSE",
    "README",
    "REQUIRED.ATTRIBUTION",
    "checksums.txt",
    "chembl_37_release_notes.txt",
)


def hex_digest(path, algorithm):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_uspto(raw_dir):
    entries = []
    total = 0
    for spec in USPTO_FILES:
        path = raw_dir / spec["name"]
        if not path.exists():
            raise FileNotFoundError(path)
        size = path.stat().st_size
        if size != spec["size"]:
            raise ValueError(f"USPTO size mismatch for {path.name}: {size} != {spec['size']}")
        md5 = hex_digest(path, "md5")
        if md5 != spec["md5"]:
            raise ValueError(f"USPTO md5 mismatch for {path.name}: {md5} != {spec['md5']}")
        total += size
        entries.append(
            {
                **spec,
                "path": str(path),
                "bytes": size,
                "sha256": hex_digest(path, "sha256"),
                "verified": True,
            }
        )
    return {
        **USPTO_ARTICLE,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "local_dir": str(raw_dir),
        "status": "downloaded_pending_license_review",
        "files": entries,
        "total_bytes": total,
        "notes": (
            "Raw archives downloaded and verified by size/MD5. Figshare metadata still returns "
            "no license name or URL; do not use for training or redistribute until license is verified."
        ),
    }


def verify_chembl(raw_dir):
    checksum_path = raw_dir / "checksums.txt"
    if not checksum_path.exists():
        raise FileNotFoundError(checksum_path)
    checksums = {}
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 2 and len(parts[0]) == 64:
            checksums[parts[1]] = parts[0]
    expected = checksums.get(CHEMBL_MAIN_FILE)
    if expected is None:
        raise ValueError(f"Missing checksum for {CHEMBL_MAIN_FILE}")
    main_path = raw_dir / CHEMBL_MAIN_FILE
    if not main_path.exists():
        raise FileNotFoundError(main_path)
    actual = hex_digest(main_path, "sha256")
    if actual != expected:
        raise ValueError(f"ChEMBL SHA256 mismatch: {actual} != {expected}")
    entries = [
        {
            "name": CHEMBL_MAIN_FILE,
            "url": CHEMBL_BASE_URL + CHEMBL_MAIN_FILE,
            "path": str(main_path),
            "bytes": main_path.stat().st_size,
            "expected_sha256": expected,
            "sha256": actual,
            "verified": True,
        }
    ]
    for name in CHEMBL_DOCS:
        path = raw_dir / name
        if not path.exists():
            raise FileNotFoundError(path)
        entries.append(
            {
                "name": name,
                "url": CHEMBL_BASE_URL + name,
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": hex_digest(path, "sha256"),
                "verified": True,
            }
        )
    return {
        "source": "ChEMBL",
        "release": CHEMBL_RELEASE,
        "release_date": "2026-05-01",
        "base_url": CHEMBL_BASE_URL,
        "license": "CC-BY-SA-3.0",
        "attribution_required": True,
        "share_alike": True,
        "attribution_text": ("ChEMBL data is from http://www.ebi.ac.uk/chembl - the version of ChEMBL is chembl_37."),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "local_dir": str(raw_dir),
        "status": "downloaded",
        "database_format": "PostgreSQL dump tar.gz (full relational database release)",
        "files": entries,
        "total_bytes": sum(entry["bytes"] for entry in entries),
        "notes": (
            "Full ChEMBL 37 PostgreSQL database dump downloaded and verified against checksums.txt; "
            "LICENSE, README, REQUIRED.ATTRIBUTION, checksums and release notes retained locally. "
            "Other format dumps (SQLite/MySQL/SDF/flat files) are not downloaded."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Verify raw external downloads and write manifests")
    parser.add_argument("--uspto-dir", type=Path, default=Path("data/raw/uspto"))
    parser.add_argument("--chembl-dir", type=Path, default=Path("data/raw/chembl/chembl_37"))
    parser.add_argument("--uspto-manifest", type=Path, default=Path("metadata/uspto-lowe-figshare-5104873.json"))
    parser.add_argument("--chembl-manifest", type=Path, default=Path("metadata/chembl-37.json"))
    parser.add_argument("--uspto", action="store_true")
    parser.add_argument("--chembl", action="store_true")
    args = parser.parse_args()
    verify_uspto_flag = args.uspto or not args.chembl
    verify_chembl_flag = args.chembl or not args.uspto
    if verify_uspto_flag:
        manifest = verify_uspto(args.uspto_dir)
        args.uspto_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"uspto": {"files": len(manifest["files"]), "total_bytes": manifest["total_bytes"]}}))
    if verify_chembl_flag:
        manifest = verify_chembl(args.chembl_dir)
        args.chembl_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"chembl": {"files": len(manifest["files"]), "total_bytes": manifest["total_bytes"]}}))


if __name__ == "__main__":
    main()
