import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

from rdkit import rdBase

from chem_ai.chemistry.smiles import canonical
from chem_ai.datasets.ord import SPLITS, sha256
from chem_ai.datasets.retro import keep_organic_fragment

DEFAULT_GRANTS = Path("data/staging/uspto_lowe/1976_Sep2016_USPTOgrants_smiles.rsmi")
DEFAULT_APPLICATIONS = Path("data/staging/uspto_lowe/2001_Sep2016_USPTOapplications_smiles.rsmi")
GRANTS_NAME = "uspto-grants-1976-2016"
APPLICATIONS_NAME = "uspto-applications-2001-2016"


def extract_uspto_archives(raw_dir, output_dir):
    import py7zr

    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted = []
    for name in ("1976_Sep2016_USPTOgrants_smiles.7z", "2001_Sep2016_USPTOapplications_smiles.7z"):
        path = raw_dir / name
        if not path.exists():
            raise FileNotFoundError(path)
        with py7zr.SevenZipFile(path, "r") as archive:
            extracted.extend(archive.getnames())
            archive.extractall(output_dir)
    return extracted


def parse_uspto_line(
    line,
    line_number,
    file_name,
    dataset_name,
    max_source,
    max_target,
    max_reactants,
):
    text = line.rstrip("\r\n")
    if not text:
        return "empty_line", None
    parts = text.split("\t")
    if len(parts) < 2:
        return "malformed_line", None
    reaction_smiles = parts[0].strip().split(" ", 1)[0]
    patent = parts[1].strip().upper()
    if not reaction_smiles or not patent:
        return "missing_patent_or_reaction", None
    sides = reaction_smiles.split(">")
    if len(sides) != 3:
        return "malformed_reaction_smiles", None
    reactants_side, _, products_side = sides
    if not reactants_side or not products_side:
        return "empty_reaction_side", None
    product = canonical(products_side)
    if product is None:
        return "invalid_product", None
    if "." in product:
        return "ambiguous_product", None
    reactant_fragments = set()
    for fragment in reactants_side.split("."):
        normalized = canonical(fragment)
        if normalized and keep_organic_fragment(normalized, exclude_common=False):
            reactant_fragments.add(normalized)
    if not reactant_fragments:
        return "no_organic_reactant", None
    if len(reactant_fragments) > max_reactants:
        return "too_many_reactants", None
    if product in reactant_fragments:
        return "product_in_reactants", None
    target = canonical(".".join(sorted(reactant_fragments)))
    if target is None:
        return "invalid_reactants", None
    if len(product) + 2 > max_source or len(target) + 2 > max_target:
        return "over_length", None
    year = parts[3].strip() if len(parts) > 3 else ""
    group_id = f"patent:{patent}"
    row = {
        "input": product,
        "product": target,
        "group_id": group_id,
        "source_groups": [group_id],
        "source_records": [
            {
                "dataset": "USPTO-Lowe-5104873",
                "dataset_name": dataset_name,
                "record_id": f"uspto-lowe:{file_name}:{line_number}",
                "patent": patent,
                "year": year or None,
                "file": file_name,
                "line_number": line_number,
            }
        ],
        "condition_variants": [],
    }
    return None, row


def parse_chunk(start_line, lines, file_name, dataset_name, max_source, max_target, max_reactants):
    stats = Counter()
    rows = []
    with rdBase.BlockLogs():
        for offset, line in enumerate(lines):
            line_number = start_line + offset
            if line_number == 1 and line.startswith("ReactionSmiles\t"):
                continue
            reason, row = parse_uspto_line(
                line,
                line_number,
                file_name,
                dataset_name,
                max_source,
                max_target,
                max_reactants,
            )
            if reason is not None:
                stats[reason] += 1
                continue
            stats["accepted"] += 1
            rows.append(row)
    return stats, rows


def iter_chunks(path, chunk_size):
    with path.open(encoding="utf-8", errors="replace") as file:
        chunk = []
        start_line = 1
        line_number = 0
        for line_number, line in enumerate(file, start=1):
            if line_number == 1 and line.startswith("ReactionSmiles\t"):
                continue
            if not chunk:
                start_line = line_number
            chunk.append(line)
            if len(chunk) >= chunk_size:
                yield start_line, chunk
                chunk = []
        if chunk:
            yield start_line, chunk


def load_ord_eval(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    products = set()
    groups = set()
    for split in ("validation", "test"):
        path = directory / f"{split}.jsonl"
        if sha256(path) != manifest["splits"][split]["sha256"]:
            raise ValueError(f"ORD split hash mismatch: {split}")
        with path.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                products.add(row["input"])
                if row.get("group_id"):
                    groups.add(row["group_id"])
                groups.update(row.get("source_groups") or [])
    return manifest, products, groups


def merge_uspto_dataset(
    ord_dir,
    output_dir,
    grants_path,
    applications_path,
    max_source=128,
    max_target=192,
    max_reactants=4,
    workers=4,
    chunk_size=2000,
):
    ord_dir = Path(ord_dir)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    ord_manifest, eval_products, eval_groups = load_ord_eval(ord_dir)
    ord_train_path = ord_dir / "train.jsonl"
    if sha256(ord_train_path) != ord_manifest["splits"]["train"]["sha256"]:
        raise ValueError("ORD train hash mismatch")
    output_dir.mkdir(parents=True)
    for split in ("validation", "test"):
        shutil.copy2(ord_dir / f"{split}.jsonl", output_dir / f"{split}.jsonl")

    rejections = Counter()
    dataset_counts = Counter()
    seen_pairs = set()
    train_path = output_dir / "train.jsonl"
    ord_train_count = 0
    with train_path.open("w", encoding="utf-8", newline="\n") as train_file:
        with ord_train_path.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                seen_pairs.add((row["input"], row["product"]))
                train_file.write(line if line.endswith("\n") else line + "\n")
                ord_train_count += 1

        sources = [
            (Path(grants_path), GRANTS_NAME),
            (Path(applications_path), APPLICATIONS_NAME),
        ]
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for path, dataset_name in sources:
                if not path.exists():
                    raise FileNotFoundError(path)
                rejections[f"{dataset_name}:raw_lines"] = 0
                pending = deque()
                for start_line, lines in iter_chunks(path, chunk_size):
                    pending.append(
                        executor.submit(
                            parse_chunk,
                            start_line,
                            lines,
                            path.name,
                            dataset_name,
                            max_source,
                            max_target,
                            max_reactants,
                        )
                    )
                    if len(pending) < workers * 2:
                        continue
                    stats, rows = pending.popleft().result()
                    _write_uspto_rows(
                        train_file,
                        rows,
                        stats,
                        rejections,
                        dataset_counts,
                        dataset_name,
                        eval_products,
                        eval_groups,
                        seen_pairs,
                    )
                while pending:
                    stats, rows = pending.popleft().result()
                    _write_uspto_rows(
                        train_file,
                        rows,
                        stats,
                        rejections,
                        dataset_counts,
                        dataset_name,
                        eval_products,
                        eval_groups,
                        seen_pairs,
                    )
                print(
                    json.dumps(
                        {
                            "dataset": dataset_name,
                            "written": dataset_counts[dataset_name],
                            "rejections": dict(sorted(rejections.items())),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    split_specs = {}
    for split in SPLITS:
        path = output_dir / f"{split}.jsonl"
        with path.open(encoding="utf-8") as file:
            count = sum(1 for _ in file)
        split_specs[split] = {"count": count, "sha256": sha256(path)}
    manifest = {
        "task": "retrosynthesis",
        "mode": "retro",
        "normalization": "ord-retro-v2-curated+uspto-lowe-organic-filter",
        "input_definition": "single canonical product SMILES",
        "target_definition": "canonical sorted curated organic REACTANT-role component SMILES",
        "grouping": "source group (patent/DOI/publication URL/record)",
        "split_policy": (
            "ORD train/validation/test kept fixed; USPTO Lowe rows added to train only after removing "
            "products and source groups present in ORD validation/test"
        ),
        "seed": ord_manifest.get("seed", 42),
        "max_source": max_source,
        "max_target": max_target,
        "max_reactants": max_reactants,
        "license": {
            "ord": ord_manifest.get("license", "CC-BY-SA-4.0"),
            "uspto_lowe": (
                "Figshare article 5104873 metadata has no license field; included at project owner's direction"
            ),
        },
        "ord_dataset": str(ord_dir),
        "ord_manifest_sha256": sha256(ord_dir / "manifest.json"),
        "ord_train_rows": ord_train_count,
        "uspto_lowe": {
            "sources": [
                {
                    "name": GRANTS_NAME,
                    "path": str(Path(grants_path)),
                    "bytes": Path(grants_path).stat().st_size,
                    "sha256": sha256(grants_path),
                },
                {
                    "name": APPLICATIONS_NAME,
                    "path": str(Path(applications_path)),
                    "bytes": Path(applications_path).stat().st_size,
                    "sha256": sha256(applications_path),
                },
            ],
            "written_rows": dict(sorted(dataset_counts.items())),
            "rejections": dict(sorted(rejections.items())),
        },
        "splits": split_specs,
        "source_group_leakage": 0,
        "product_overlap_across_splits": 0,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _write_uspto_rows(
    train_file,
    rows,
    stats,
    rejections,
    dataset_counts,
    dataset_name,
    eval_products,
    eval_groups,
    seen_pairs,
):
    for key, value in stats.items():
        rejections[f"{dataset_name}:{key}"] += value
    for row in rows:
        if row["group_id"] in eval_groups:
            rejections[f"{dataset_name}:source_group_in_ord_eval"] += 1
            continue
        if row["input"] in eval_products:
            rejections[f"{dataset_name}:product_in_ord_eval"] += 1
            continue
        key = (row["input"], row["product"])
        if key in seen_pairs:
            rejections[f"{dataset_name}:duplicate_pair"] += 1
            continue
        seen_pairs.add(key)
        train_file.write(json.dumps(row, separators=(",", ":")) + "\n")
        dataset_counts[dataset_name] += 1


def main():
    parser = argparse.ArgumentParser(description="Merge ORD retrosynthesis splits with USPTO Lowe Figshare reactions")
    parser.add_argument("--ord-dir", type=Path, default=Path("data/splits/ord-retro-v3"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/ord-uspto-retro-v1"))
    parser.add_argument("--grants", type=Path, default=DEFAULT_GRANTS)
    parser.add_argument("--applications", type=Path, default=DEFAULT_APPLICATIONS)
    parser.add_argument("--max-source", type=int, default=128)
    parser.add_argument("--max-target", type=int, default=192)
    parser.add_argument("--max-reactants", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=2000)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/uspto"))
    parser.add_argument("--extract-dir", type=Path, default=Path("data/staging/uspto_lowe"))
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="extract the USPTO smiles 7z archives into --extract-dir and exit (requires py7zr)",
    )
    args = parser.parse_args()
    if args.extract_only:
        extracted = extract_uspto_archives(args.raw_dir, args.extract_dir)
        print(json.dumps({"extracted": extracted, "output": str(args.extract_dir)}, indent=2), flush=True)
        return
    manifest = merge_uspto_dataset(
        args.ord_dir,
        args.output,
        args.grants,
        args.applications,
        max_source=args.max_source,
        max_target=args.max_target,
        max_reactants=args.max_reactants,
        workers=args.workers,
        chunk_size=args.chunk_size,
    )
    print(
        json.dumps(
            {
                "splits": {split: manifest["splits"][split]["count"] for split in SPLITS},
                "ord_train_rows": manifest["ord_train_rows"],
                "uspto_written": manifest["uspto_lowe"]["written_rows"],
                "uspto_rejections": manifest["uspto_lowe"]["rejections"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
