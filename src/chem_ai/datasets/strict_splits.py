import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from chem_ai.datasets.ord import SPLITS, sha256


class DisjointSet:
    def __init__(self):
        self.parent = {}

    def add(self, value):
        self.parent.setdefault(value, value)

    def find(self, value):
        parent = self.parent.setdefault(value, value)
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left, right):
        self.add(left)
        self.add(right)
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def assign(group, seed):
    bucket = int.from_bytes(hashlib.sha256(f"{seed}:{group}".encode()).digest()[:8], "big") % 100
    return SPLITS[0 if bucket < 80 else (1 if bucket < 90 else 2)]


def iter_rows(directory):
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        with path.open(encoding="utf-8") as file:
            for line in file:
                yield split, json.loads(line)


def dataset_ids(row):
    values = {record.get("dataset_id") for record in row.get("source_records", []) if record.get("dataset_id")}
    return sorted(values)


def product_scaffold(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return f"invalid:{smiles}"
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=False)
    return scaffold or f"acyclic:{Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False)}"


def input_manifest(path):
    manifest_path = path / "manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8")), sha256(manifest_path)


def overlap_count(group_sets):
    total = 0
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            total += len(group_sets[left] & group_sets[right])
    return total


def write_mode(input_dir, output_dir, mode, seed, components=None):
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    files = {split: (output_dir / f"{split}.jsonl").open("x", encoding="utf-8", newline="\n") for split in SPLITS}
    counts = Counter()
    groups = {split: set() for split in SPLITS}
    source_groups_by_split = {split: set() for split in SPLITS}
    scaffolds_by_split = {split: set() for split in SPLITS}
    components = components or {}
    try:
        for input_split, row in iter_rows(input_dir):
            source_groups = row.get("source_groups") or [row.get("group_id") or "unknown"]
            scaffold = None
            if mode == "source":
                tokens = [f"dataset:{value}" for value in dataset_ids(row)]
                tokens.extend(f"group:{value}" for value in source_groups)
                roots = sorted({components.get(token, token) for token in tokens})
                group = "source:" + ",".join(roots) if roots else "source:" + (row.get("group_id") or "unknown")
            else:
                scaffold = product_scaffold(row["product"])
                group = "scaffold:" + scaffold
            split = assign(group, seed)
            row["strict_split_group"] = group
            files[split].write(json.dumps(row, separators=(",", ":")) + "\n")
            counts[split] += 1
            groups[split].add(group)
            source_groups_by_split[split].update(source_groups)
            if scaffold is not None:
                scaffolds_by_split[split].add(scaffold)
    finally:
        for file in files.values():
            file.close()

    split_specs = {split: {"count": counts[split], "sha256": sha256(output_dir / f"{split}.jsonl")} for split in SPLITS}
    manifest, manifest_hash = input_manifest(input_dir)
    output_manifest = {
        "source_dataset": str(input_dir),
        "input_manifest_sha256": manifest_hash,
        "input_revision": manifest["revision"],
        "normalization": manifest["normalization"],
        "mode": mode,
        "seed": seed,
        "grouping": "ORD dataset connected components" if mode == "source" else "product Murcko scaffold",
        "available_input_records": sum(manifest["splits"][split]["count"] for split in SPLITS),
        "output_records": sum(counts.values()),
        "strict_split_groups": {split: len(groups[split]) for split in SPLITS},
        "splits": split_specs,
        "source_group_leakage": overlap_count(source_groups_by_split),
    }
    if mode == "scaffold":
        output_manifest["scaffold_leakage"] = overlap_count(scaffolds_by_split)
    (output_dir / "manifest.json").write_text(
        json.dumps(output_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(output_manifest, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Build strict source and scaffold splits from ORD product records")
    parser.add_argument("--input", type=Path, default=Path("data/splits/ord-full-v1"))
    parser.add_argument("--output-root", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("source", "scaffold", "both"), default="both")
    args = parser.parse_args()

    if args.mode in ("source", "both"):
        components = DisjointSet()
        for _, row in iter_rows(args.input):
            source_groups = row.get("source_groups") or [row.get("group_id") or "unknown"]
            tokens = [f"dataset:{value}" for value in dataset_ids(row)]
            tokens.extend(f"group:{value}" for value in source_groups)
            if not tokens:
                continue
            for token in tokens:
                components.add(token)
            for token in tokens[1:]:
                components.union(tokens[0], token)
        source_components = {value: components.find(value) for value in components.parent}
        write_mode(args.input, args.output_root / "ord-full-source-v1", "source", args.seed, source_components)
    if args.mode in ("scaffold", "both"):
        write_mode(args.input, args.output_root / "ord-full-scaffold-v1", "scaffold", args.seed)


if __name__ == "__main__":
    main()
