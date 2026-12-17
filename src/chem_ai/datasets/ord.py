import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import urllib.request

from ord_schema import datasets
from ord_schema.proto.reaction_pb2 import ReactionIdentifier
from rdkit import rdBase

from chem_ai.chemistry.smiles import canonical

REVISION = "5274485bd65df23794517aef6a3f6e0ac982a8ce"
NAME = "uspto-grants-1976"
DATASET_ID = "ord_dataset-ca811a23e9d44f4f0a65d6456701856e"
URL = (
    f"https://media.githubusercontent.com/media/open-reaction-database/ord-data/{REVISION}/data/ca/{DATASET_ID}.parquet"
)
FILE_HASH = "dc6cb739700767b095846bef903e0f1c761e7d47c7bcfc357d498f96d2d4e3e2"
FILE_SIZE = 11_125_524
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
SPLITS = ("train", "validation", "test")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(path):
    def verified(file):
        return file.stat().st_size == FILE_SIZE and sha256(file) == FILE_HASH

    if path.exists():
        if not verified(path):
            raise ValueError(f"Existing raw file fails verification: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(URL, timeout=90) as response, temporary.open("xb") as file:
            while chunk := response.read(1024 * 1024):
                file.write(chunk)
        if not verified(temporary):
            raise ValueError("Downloaded file fails verification")
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)


def split_for(patent, seed):
    bucket = int.from_bytes(hashlib.sha256(f"{seed}:{patent}".encode()).digest()[:8], "big") % 100
    return SPLITS[0 if bucket < 80 else (1 if bucket < 90 else 2)]


def parse(reaction, max_source, max_target):
    patent = reaction.provenance.patent.strip().upper()
    if not patent or not reaction.reaction_id:
        return "missing_provenance", None
    strings = {
        item.value.strip()
        for item in reaction.identifiers
        if item.type in (ReactionIdentifier.REACTION_SMILES, ReactionIdentifier.REACTION_CXSMILES)
        and item.value.strip()
    }
    if len(strings) != 1:
        return "missing_or_ambiguous_reaction_smiles", None
    text = next(iter(strings))
    if "|" in text:
        return "cxsmiles_extension_not_supported", None
    parts = text.split(">")
    if len(parts) != 3:
        return "invalid_reaction_smiles", None
    reactants, reagents, products = parts
    if not reactants or not products or "." in products:
        return "not_single_product", None
    source = canonical(".".join(filter(None, (reactants, reagents))))
    target = canonical(products)
    if not source or not target:
        return "invalid_structure", None
    if target in source.split("."):
        return "product_already_in_input", None
    if len(source) + 2 > max_source or len(target) + 2 > max_target:
        return "over_length", None
    return None, {"input": source, "product": target, "patent": patent, "reaction_id": reaction.reaction_id}


def prepare(raw, output, seed, max_source, max_target):
    if output.exists():
        raise FileExistsError(f"Dataset output already exists: {output}")
    download(raw)
    view = datasets.load_dataset(raw)
    if view.name != NAME or view.dataset_id != DATASET_ID:
        raise ValueError(f"Unexpected dataset: {view.name}, {view.dataset_id}")
    counts = Counter()
    source_splits = {}
    cross_split = set()
    rows = []
    with rdBase.BlockLogs():
        for reaction in view.reactions:
            counts["raw"] += 1
            rejection, row = parse(reaction, max_source, max_target)
            if rejection:
                counts[rejection] += 1
                continue
            source = row["input"]
            split = split_for(row["patent"], seed)
            if source_splits.setdefault(source, split) != split:
                cross_split.add(source)
            rows.append((split, row))

    splits = {split: [] for split in SPLITS}
    pairs = set()
    for split, row in rows:
        source = row["input"]
        pair = (source, row["product"])
        if source in cross_split:
            counts["cross_split_input"] += 1
        elif pair in pairs:
            counts["duplicate_pair"] += 1
        else:
            pairs.add(pair)
            splits[split].append(row)
    if not all(splits.values()):
        raise ValueError("At least one partition is empty")
    output.mkdir(parents=True)
    manifest = {
        "source": "Open Reaction Database (USPTO grants extraction)",
        "name": NAME,
        "dataset_id": DATASET_ID,
        "revision": REVISION,
        "url": URL,
        "raw_sha256": FILE_HASH,
        "raw_bytes": FILE_SIZE,
        "raw_file_modified_utc": datetime.fromtimestamp(raw.stat().st_mtime, timezone.utc).isoformat(),
        "ord_schema": version("ord-schema"),
        "license": "CC-BY-SA-4.0",
        "license_url": LICENSE_URL,
        "normalization": "canonical-joined-input-single-product-v1",
        "rdkit": rdBase.rdkitVersion,
        "seed": seed,
        "max_source": max_source,
        "max_target": max_target,
        "counts": dict(counts),
        "splits": {},
    }
    for split, split_rows in splits.items():
        path = output / f"{split}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as file:
            for row in split_rows:
                file.write(json.dumps(row) + "\n")
        manifest["splits"][split] = {"count": len(split_rows), "sha256": sha256(path)}
    report = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (output / "manifest.json").write_text(report, encoding="utf-8")
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(description="Prepare the pinned ORD USPTO pilot dataset")
    parser.add_argument("--raw", type=Path, default=Path(f"data/raw/ord/{DATASET_ID}.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/ord-uspto-1976-v1"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-source", type=int, default=256)
    parser.add_argument("--max-target", type=int, default=128)
    args = parser.parse_args()
    prepare(args.raw, args.output, args.seed, args.max_source, args.max_target)


if __name__ == "__main__":
    main()
