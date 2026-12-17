import argparse
from collections import Counter
import json
from pathlib import Path
import re

from chem_ai.datasets.ord import SPLITS, sha256

YEAR_PATTERN = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")


def release_years(row):
    years = set()
    for record in row.get("source_records") or []:
        source = record.get("source") or {}
        name = source.get("dataset_name") or record.get("dataset_name") or ""
        for match in YEAR_PATTERN.finditer(str(name)):
            year = int(match.group(1))
            if 1900 <= year <= 2030:
                years.add(year)
    return years


def group_key(row):
    return row.get("group_id") or (row.get("source_groups") or [None])[0] or "unknown"


def iter_rows(directory):
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        with path.open(encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)


def build_temporal_split(input_dir, output_dir, test_fraction=0.1, validation_fraction=0.1):
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    input_manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    input_manifest_hash = sha256(input_dir / "manifest.json")
    group_year = {}
    year_counts = Counter()
    total = 0
    for row in iter_rows(input_dir):
        years = release_years(row)
        key = group_key(row)
        year = min(years) if years else None
        if key not in group_year:
            group_year[key] = year
        elif year is not None and (group_year[key] is None or year < group_year[key]):
            group_year[key] = year
        if year is not None:
            year_counts[year] += 1
        total += 1
    dated_total = sum(year_counts.values())
    ranked_years = sorted(year_counts, reverse=True)
    test_years = []
    cumulative = 0
    for year in ranked_years:
        if test_years and cumulative >= test_fraction * dated_total:
            break
        test_years.append(year)
        cumulative += year_counts[year]
    validation_years = []
    cumulative = 0
    for year in ranked_years:
        if year in test_years:
            continue
        if validation_years and cumulative >= validation_fraction * dated_total:
            break
        validation_years.append(year)
        cumulative += year_counts[year]
    test_year_set = set(test_years)
    validation_year_set = set(validation_years)

    def split_for(year):
        if year is None:
            return "train"
        if year in test_year_set:
            return "test"
        if year in validation_year_set:
            return "validation"
        return "train"

    output_dir.mkdir(parents=True)
    files = {split: (output_dir / f"{split}.jsonl").open("x", encoding="utf-8", newline="\n") for split in SPLITS}
    counts = Counter()
    groups = {split: set() for split in SPLITS}
    year_assignments = {split: Counter() for split in SPLITS}
    try:
        for row in iter_rows(input_dir):
            key = group_key(row)
            year = group_year.get(key)
            split = split_for(year)
            row["temporal_split_year"] = year
            row["temporal_split_group"] = key
            files[split].write(json.dumps(row, separators=(",", ":")) + "\n")
            counts[split] += 1
            groups[split].add(key)
            year_assignments[split][str(year)] += 1
    finally:
        for file in files.values():
            file.close()
    leakage = 0
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            leakage += len(groups[left] & groups[right])
    manifest = {
        "source_dataset": str(input_dir),
        "input_manifest_sha256": input_manifest_hash,
        "input_revision": input_manifest.get("revision"),
        "revision": input_manifest.get("revision"),
        "normalization": input_manifest.get("normalization"),
        "mode": "temporal",
        "max_source": input_manifest.get("max_source", 256),
        "max_target": input_manifest.get("max_target", 128),
        "grouping": "source group assigned by earliest release year parsed from ORD dataset name",
        "temporal_policy": {
            "test_years": sorted(test_years),
            "validation_years": sorted(validation_years),
            "undated_groups": "train",
            "dated_rows": dated_total,
            "total_rows": total,
        },
        "available_input_records": total,
        "output_records": sum(counts.values()),
        "strict_split_groups": {split: len(groups[split]) for split in SPLITS},
        "splits": {
            split: {
                "count": counts[split],
                "sha256": sha256(output_dir / f"{split}.jsonl"),
                "years": dict(sorted(year_assignments[split].items())),
            }
            for split in SPLITS
        },
        "source_group_leakage": leakage,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build a temporal split from ORD product records")
    parser.add_argument("--input", type=Path, default=Path("data/splits/ord-full-v1"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/ord-full-temporal-v1"))
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args()
    manifest = build_temporal_split(
        args.input,
        args.output,
        args.test_fraction,
        args.validation_fraction,
    )
    print(
        json.dumps(
            {
                "mode": manifest["mode"],
                "temporal_policy": manifest["temporal_policy"],
                "counts": {split: manifest["splits"][split]["count"] for split in SPLITS},
                "strict_split_groups": manifest["strict_split_groups"],
                "source_group_leakage": manifest["source_group_leakage"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
