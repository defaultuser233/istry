import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from chem_ai.chemistry.smiles import canonical
from chem_ai.datasets.ord import SPLITS, sha256, split_for


def excluded_eval_smiles(directory):
    excluded = set()
    directory = Path(directory)
    for split in ("validation", "test"):
        path = directory / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                for field in (row.get("input"), row.get("product")):
                    if not field:
                        continue
                    excluded.add(field)
                    excluded.update(field.split("."))
    return excluded


def build_molecule_dataset(input_path, output_dir, max_length=126, seed=42, exclude_dir=None):
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    excluded = excluded_eval_smiles(exclude_dir) if exclude_dir else set()
    rejections = Counter()
    seen = set()
    alphabet = set()
    output_dir.mkdir(parents=True)
    counts = {split: 0 for split in SPLITS}
    files = {split: (output_dir / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") for split in SPLITS}
    try:
        with gzip.open(input_path, "rt", encoding="utf-8") as file:
            for line_number, line in enumerate(file):
                if not line.strip():
                    continue
                parts = line.rstrip("\n").split("\t")
                if line_number == 0 and parts[0].strip().lower() == "chembl_id":
                    continue
                if len(parts) < 2:
                    rejections["malformed_line"] += 1
                    continue
                molecule_id = parts[0].strip()
                smiles = canonical(parts[1].strip())
                if smiles is None:
                    rejections["invalid_smiles"] += 1
                    continue
                if len(smiles) > max_length:
                    rejections["over_length"] += 1
                    continue
                if smiles in excluded or any(fragment in excluded for fragment in smiles.split(".")):
                    rejections["excluded_eval_molecule"] += 1
                    continue
                if smiles in seen:
                    rejections["duplicate_smiles"] += 1
                    continue
                seen.add(smiles)
                split = split_for(f"chembl:{smiles}", seed)
                files[split].write(
                    json.dumps({"smiles": smiles, "molecule_id": molecule_id}, separators=(",", ":")) + "\n"
                )
                counts[split] += 1
                alphabet.update(smiles)
    finally:
        for file in files.values():
            file.close()
    split_specs = {}
    for split in SPLITS:
        path = output_dir / f"{split}.jsonl"
        split_specs[split] = {"count": counts[split], "sha256": sha256(path)}
    manifest = {
        "source": "ChEMBL 37",
        "release": "chembl_37",
        "license": "CC-BY-SA-3.0",
        "attribution": "ChEMBL data is from http://www.ebi.ac.uk/chembl - the version of ChEMBL is chembl_37.",
        "input": str(input_path),
        "input_sha256": sha256(input_path),
        "normalization": "rdkit-canonical-smiles",
        "max_length": max_length,
        "seed": seed,
        "split_policy": "deterministic SMILES hash split (80/10/10)",
        "unique_molecules": len(seen),
        "alphabet": "".join(sorted(alphabet)),
        "rejections": dict(sorted(rejections.items())),
        "excluded_eval_source": str(exclude_dir) if exclude_dir else None,
        "excluded_eval_molecules": len(excluded),
        "splits": split_specs,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build a molecular SMILES pretraining dataset from ChEMBL chemreps")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=126)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--exclude-dir",
        type=Path,
        help="retrosynthesis split directory whose validation/test molecules must not enter pretraining",
    )
    args = parser.parse_args()
    manifest = build_molecule_dataset(
        args.input,
        args.output,
        max_length=args.max_length,
        seed=args.seed,
        exclude_dir=args.exclude_dir,
    )
    print(
        json.dumps(
            {
                "splits": {split: manifest["splits"][split]["count"] for split in SPLITS},
                "unique_molecules": manifest["unique_molecules"],
                "rejections": manifest["rejections"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
