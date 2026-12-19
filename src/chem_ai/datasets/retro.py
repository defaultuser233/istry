import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import shutil
import tempfile

from ord_schema import datasets
from ord_schema.message_helpers import smiles_from_compound
from ord_schema.proto.reaction_pb2 import ReactionIdentifier, ReactionRole
from rdkit import Chem, rdBase

from chem_ai.chemistry.smiles import canonical
from chem_ai.datasets.ord import SPLITS, sha256, split_for
from chem_ai.ingestion.ord import load_or_create_manifest, verify


def selected_product(reaction):
    desired = set()
    candidates = set()
    for outcome in reaction.outcomes:
        for product in outcome.products:
            if product.reaction_role not in (ReactionRole.PRODUCT, ReactionRole.UNSPECIFIED):
                continue
            smiles = smiles_from_compound(product)
            normalized = canonical(smiles) if smiles else None
            if not normalized:
                continue
            is_desired = product.HasField("is_desired_product") and product.is_desired_product
            explicitly_undesired = product.HasField("is_desired_product") and not product.is_desired_product
            if is_desired:
                desired.add(normalized)
            elif not explicitly_undesired:
                candidates.add(normalized)
    selected = desired if desired else candidates
    if len(selected) != 1:
        return None
    return next(iter(selected))


def reactant_smiles(reaction):
    reactants = set()
    for reaction_input in reaction.inputs.values():
        for component in reaction_input.components:
            if component.reaction_role != ReactionRole.REACTANT:
                continue
            smiles = smiles_from_compound(component)
            normalized = canonical(smiles) if smiles else None
            if normalized:
                reactants.add(normalized)
    if not reactants:
        for identifier in reaction.identifiers:
            if identifier.type not in (
                ReactionIdentifier.REACTION_SMILES,
                ReactionIdentifier.REACTION_CXSMILES,
            ):
                continue
            value = identifier.value.strip()
            if not value:
                continue
            for fragment in value.split(">", 1)[0].split("."):
                normalized = canonical(fragment)
                if normalized:
                    reactants.add(normalized)
            if reactants:
                break
    if not reactants:
        return None
    return canonical(".".join(sorted(reactants)))


def condition_info(reaction):
    reagents = set()
    catalysts = set()
    solvents = set()
    for reaction_input in reaction.inputs.values():
        for component in reaction_input.components:
            smiles = smiles_from_compound(component)
            normalized = canonical(smiles) if smiles else None
            if not normalized:
                continue
            role = component.reaction_role
            if role == ReactionRole.REAGENT:
                reagents.add(normalized)
            elif role == ReactionRole.CATALYST:
                catalysts.add(normalized)
            elif role == ReactionRole.SOLVENT:
                solvents.add(normalized)
    temperature_c = None
    if reaction.conditions.HasField("temperature") and reaction.conditions.temperature.HasField("setpoint"):
        setpoint = reaction.conditions.temperature.setpoint
        if setpoint.HasField("value"):
            value = float(setpoint.value)
            unit = setpoint.TemperatureUnit.Name(setpoint.units)
            if unit == "FAHRENHEIT":
                value = (value - 32) * 5 / 9
            elif unit == "KELVIN":
                value -= 273.15
            if math.isfinite(value):
                temperature_c = value
    time_hours = None
    for outcome in reaction.outcomes:
        if outcome.HasField("reaction_time") and outcome.reaction_time.HasField("value"):
            value = float(outcome.reaction_time.value)
            unit = outcome.reaction_time.TimeUnit.Name(outcome.reaction_time.units)
            scale = {"DAY": 24.0, "HOUR": 1.0, "MINUTE": 1 / 60, "SECOND": 1 / 3600}.get(unit)
            if scale is not None and math.isfinite(value * scale):
                time_hours = value * scale
            break
    return {
        "reagents": sorted(reagents),
        "catalysts": sorted(catalysts),
        "solvents": sorted(solvents),
        "temperature_c": temperature_c,
        "time_hours": time_hours,
    }


def has_conditions(conditions):
    if not conditions:
        return False
    return any(conditions.get(key) for key in ("reagents", "catalysts", "solvents", "temperature_c", "time_hours"))


def merge_condition_variant(row, existing):
    conditions = row.get("conditions") or {}
    if not has_conditions(conditions):
        return
    variants = existing.setdefault("condition_variants", [])
    if conditions not in variants and len(variants) < 8:
        variants.append(conditions)


def reaction_group(reaction, dataset_id):
    reaction_id = reaction.reaction_id.strip()
    patent = reaction.provenance.patent.strip().upper()
    doi = reaction.provenance.doi.strip().lower()
    publication_url = reaction.provenance.publication_url.strip()
    document_id = patent or doi or publication_url
    group = (
        f"patent:{patent}"
        if patent
        else f"doi:{doi}"
        if doi
        else f"url:{publication_url}"
        if publication_url
        else f"record:{dataset_id}:{reaction_id}"
    )
    return reaction_id, patent, doi, publication_url, document_id, group


def extract_row(reaction, dataset_id, dataset_name, source_file, max_source, max_target):
    reaction_id, patent, doi, publication_url, document_id, group = reaction_group(reaction, dataset_id)
    if not reaction_id:
        return "missing_reaction_id", None
    product = selected_product(reaction)
    if product is None:
        return "missing_or_ambiguous_product", None
    reactants = reactant_smiles(reaction)
    if reactants is None:
        return "missing_reactants", None
    if product in reactants.split("."):
        return "product_in_reactants", None
    if len(product) + 2 > max_source or len(reactants) + 2 > max_target:
        return "over_length", None
    return None, {
        "input": product,
        "product": reactants,
        "group_id": group,
        "source_groups": [group],
        "source_records": [
            {
                "dataset": "ORD",
                "dataset_id": dataset_id,
                "dataset_name": dataset_name,
                "record_id": reaction_id,
                "file": source_file,
                "document_id": document_id,
                "patent": patent or None,
                "doi": doi or None,
                "publication_url": publication_url or None,
                "license": "CC-BY-SA-4.0",
                "group_id": group,
            }
        ],
        "duplicate_source_count": 1,
        "conditions": condition_info(reaction),
    }


def extract_file(task):
    (
        source_file,
        raw_path,
        dataset_id,
        dataset_name,
        max_source,
        max_target,
        limit,
        seed,
        shard_path,
    ) = task
    view = datasets.load_dataset(raw_path)
    rng = random.Random(seed)
    reservoir = []
    accept_all = limit <= 0
    sampled = 0
    accepted = 0
    raw_count = 0
    rejections = Counter()
    with Path(shard_path).open("w", encoding="utf-8", newline="\n") as file, rdBase.BlockLogs():
        for reaction in view.reactions:
            raw_count += 1
            reason, row = extract_row(
                reaction,
                dataset_id,
                dataset_name,
                source_file,
                max_source,
                max_target,
            )
            if reason:
                rejections[reason] += 1
                continue
            accepted += 1
            if accept_all:
                file.write(json.dumps(row, separators=(",", ":")) + "\n")
                sampled += 1
            elif len(reservoir) < limit:
                reservoir.append(row)
            else:
                index = rng.randrange(accepted)
                if index < limit:
                    reservoir[index] = row
        if not accept_all:
            for row in reservoir:
                file.write(json.dumps(row, separators=(",", ":")) + "\n")
            sampled = len(reservoir)
    return {
        "source_file": source_file,
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "raw_count": raw_count,
        "accepted": accepted,
        "sampled": sampled,
        "rejections": dict(rejections),
    }


def select_sources(args):
    quality = json.loads(args.quality_report.read_text(encoding="utf-8"))
    manifest = load_or_create_manifest(args.source_manifest)
    manifest_by_path = {entry["path"]: entry for entry in manifest["files"]}
    candidates = []
    for source_file, stats in quality["source_datasets"].items():
        name = stats.get("name") or ""
        if args.name_prefix and not name.startswith(args.name_prefix):
            continue
        candidates.append(
            {
                "source_file": source_file,
                "dataset_id": stats["dataset_id"],
                "dataset_name": name,
                "records": stats.get("records", 0),
            }
        )
    candidates.sort(key=lambda item: (-item["records"], item["source_file"]))
    if args.max_files:
        candidates = candidates[: args.max_files]
    if not candidates:
        raise ValueError("No source datasets matched the selection criteria")
    tasks = []
    for index, item in enumerate(candidates):
        entry = manifest_by_path.get(item["source_file"])
        if entry is None:
            raise ValueError(f"Source file not in manifest: {item['source_file']}")
        raw_path = args.raw_dir / Path(item["source_file"]).relative_to("data")
        if not verify(raw_path, entry):
            raise ValueError(f"Raw ORD file verification failed: {raw_path}")
        tasks.append(
            {
                "source_file": item["source_file"],
                "raw_path": str(raw_path),
                "dataset_id": item["dataset_id"],
                "dataset_name": item["dataset_name"],
                "records": item["records"],
                "index": index,
            }
        )
    return manifest, tasks


def build_retro_dataset(args):
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    manifest, selected = select_sources(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = args.shard_dir or Path("data/staging")
    stage_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = Path(tempfile.mkdtemp(prefix="retro-shards-", dir=stage_dir))
    try:
        tasks = []
        for item in selected:
            shard_path = shard_dir / f"shard-{item['index']}.jsonl"
            tasks.append(
                (
                    item["source_file"],
                    item["raw_path"],
                    item["dataset_id"],
                    item["dataset_name"],
                    args.max_source,
                    args.max_target,
                    args.max_examples_per_file,
                    args.seed + item["index"],
                    str(shard_path),
                )
            )
        workers = max(1, min(args.workers, len(tasks)))
        if workers == 1:
            stats = [extract_file(task) for task in tasks]
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                stats = list(executor.map(extract_file, tasks))
        rows = []
        rejections = Counter()
        for result in stats:
            rejections.update(result["rejections"])
        for item in selected:
            shard_path = shard_dir / f"shard-{item['index']}.jsonl"
            with shard_path.open(encoding="utf-8") as file:
                for line in file:
                    rows.append(json.loads(line))

        seen = {}
        removed_duplicates = 0
        deduplicated = []
        for row in rows:
            key = (row["input"], row["product"])
            if key in seen:
                seen[key]["duplicate_source_count"] = seen[key].get("duplicate_source_count", 1) + 1
                merge_condition_variant(row, seen[key])
                removed_duplicates += 1
                continue
            conditions = row.get("conditions") or {}
            row["condition_variants"] = [conditions] if has_conditions(conditions) else []
            seen[key] = row
            deduplicated.append(row)

        product_splits = {}
        for row in deduplicated:
            split = split_for(row["group_id"], args.seed)
            row["strict_split_group"] = row["group_id"]
            row["retro_split"] = split
            product_splits.setdefault(row["input"], set()).add(split)
        removed_product_leakage = 0
        rows_by_split = {split: [] for split in SPLITS}
        for row in deduplicated:
            if len(product_splits[row["input"]]) > 1:
                removed_product_leakage += 1
                continue
            rows_by_split[row["retro_split"]].append(row)
        for row_list in rows_by_split.values():
            for row in row_list:
                row.pop("retro_split", None)

        args.output.mkdir(parents=True)
        split_specs = {}
        groups_by_split = {}
        for split in SPLITS:
            path = args.output / f"{split}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as file:
                for row in rows_by_split[split]:
                    file.write(json.dumps(row, separators=(",", ":")) + "\n")
            split_specs[split] = {
                "count": len(rows_by_split[split]),
                "sha256": sha256(path),
            }
            groups_by_split[split] = {row["group_id"] for row in rows_by_split[split]}
        group_leakage = 0
        for index, left in enumerate(SPLITS):
            for right in SPLITS[index + 1 :]:
                group_leakage += len(groups_by_split[left] & groups_by_split[right])
        output_manifest = {
            "revision": manifest.get("revision"),
            "normalization": "ord-retro-v1",
            "mode": "retro",
            "task": "retrosynthesis",
            "grouping": "source group (patent/DOI/publication URL/record)",
            "seed": args.seed,
            "max_source": args.max_source,
            "max_target": args.max_target,
            "license": "CC-BY-SA-4.0",
            "selected_sources": [
                {
                    "source_file": item["source_file"],
                    "dataset_id": item["dataset_id"],
                    "dataset_name": item["dataset_name"],
                }
                for item in selected
            ],
            "scan": stats,
            "raw_records_scanned": sum(result["raw_count"] for result in stats),
            "accepted_pairs": sum(result["accepted"] for result in stats),
            "sampled_pairs": len(rows),
            "removed_duplicate_pairs": removed_duplicates,
            "removed_cross_split_product_rows": removed_product_leakage,
            "rejections": dict(rejections),
            "splits": split_specs,
            "strict_split_groups": {split: len(groups_by_split[split]) for split in SPLITS},
            "source_group_leakage": group_leakage,
            "product_overlap_across_splits": 0,
            "split_policy": "source group hash split (80/10/10) with cross-split product rows removed",
            "input_definition": "single canonical product SMILES",
            "target_definition": "canonical dot-separated ORD REACTANT-role component SMILES (sorted)",
        }
        (args.output / "manifest.json").write_text(
            json.dumps(output_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return output_manifest
    finally:
        shutil.rmtree(shard_dir, ignore_errors=True)


EXCLUDED_FRAGMENT_SMILES = (
    "O=C([O-])[O-]",
    "O=C([O-])O",
    "O=C(O)[O-]",
    "CO",
    "CCO",
    "C1CCOC1",
    "CC#N",
    "CN(C)C=O",
    "CS(C)=O",
    "C1COCCO1",
    "ClCCl",
    "CC(=O)O",
    "CCOC(C)=O",
    "CCN(CC)CC",
    "CCN(C(C)C)C(C)C",
    "O=C(O)C(F)(F)F",
    "c1ccncc1",
    "c1ccc(P(c2ccccc2)c2ccccc2)cc1",
    "CC(C)(C)[O-]",
    "[Li][CH2]CCC",
    "CN(C)C(On1nnc2cccnc21)=[N+](C)C",
    "CI",
    "CC(C)(C)O",
    "O=S(=O)([O-])[O-]",
)
EXCLUDED_FRAGMENTS = {canonical(smiles) for smiles in EXCLUDED_FRAGMENT_SMILES if canonical(smiles)}


def keep_organic_fragment(smiles, exclude_common=True):
    if exclude_common and smiles in EXCLUDED_FRAGMENTS:
        return False
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return False
    has_carbon = any(atom.GetAtomicNum() == 6 for atom in molecule.GetAtoms())
    return bool(has_carbon and molecule.GetNumHeavyAtoms() >= 2)


def curate_retro_dataset(args):
    input_dir = args.curate_input
    output_dir = args.curate_output
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    input_manifest = json.loads((input_dir / "manifest.json").read_text(encoding="utf-8"))
    for split in SPLITS:
        if sha256(input_dir / f"{split}.jsonl") != input_manifest["splits"][split]["sha256"]:
            raise ValueError(f"Input split hash mismatch: {split}")
    rejections = Counter()
    rows = []
    with rdBase.BlockLogs():
        for split in SPLITS:
            with (input_dir / f"{split}.jsonl").open(encoding="utf-8") as file:
                for line in file:
                    row = json.loads(line)
                    exclude_common = not args.keep_common_reactants
                    fragments = [
                        fragment
                        for fragment in row["product"].split(".")
                        if keep_organic_fragment(fragment, exclude_common=exclude_common)
                    ]
                    if not fragments:
                        rejections["no_organic_reactant"] += 1
                        continue
                    if len(fragments) > args.max_reactants:
                        rejections["too_many_reactants"] += 1
                        continue
                    target = canonical(".".join(sorted(fragments)))
                    if target is None or row["input"] in target.split("."):
                        rejections["invalid_or_self_target"] += 1
                        continue
                    if len(target) + 2 > args.max_target:
                        rejections["over_length"] += 1
                        continue
                    row["product"] = target
                    rows.append(row)
    seen = {}
    deduplicated = []
    removed_duplicates = 0
    for row in rows:
        key = (row["input"], row["product"])
        if key in seen:
            seen[key]["duplicate_source_count"] = seen[key].get("duplicate_source_count", 1) + 1
            for conditions in row.get("condition_variants") or [row.get("conditions") or {}]:
                variants = seen[key].setdefault("condition_variants", [])
                if has_conditions(conditions) and conditions not in variants and len(variants) < 8:
                    variants.append(conditions)
            removed_duplicates += 1
            continue
        variants = row.get("condition_variants")
        if not variants:
            conditions = row.get("conditions") or {}
            row["condition_variants"] = [conditions] if has_conditions(conditions) else []
        seen[key] = row
        deduplicated.append(row)
    product_splits = {}
    for row in deduplicated:
        split = split_for(row["group_id"], args.seed)
        row["strict_split_group"] = row["group_id"]
        row["retro_split"] = split
        product_splits.setdefault(row["input"], set()).add(split)
    removed_product_leakage = 0
    rows_by_split = {split: [] for split in SPLITS}
    for row in deduplicated:
        if len(product_splits[row["input"]]) > 1:
            removed_product_leakage += 1
            continue
        rows_by_split[row["retro_split"]].append(row)
    for row_list in rows_by_split.values():
        for row in row_list:
            row.pop("retro_split", None)
    output_dir.mkdir(parents=True)
    split_specs = {}
    groups_by_split = {}
    for split in SPLITS:
        path = output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as file:
            for row in rows_by_split[split]:
                file.write(json.dumps(row, separators=(",", ":")) + "\n")
        split_specs[split] = {"count": len(rows_by_split[split]), "sha256": sha256(path)}
        groups_by_split[split] = {row["group_id"] for row in rows_by_split[split]}
    group_leakage = 0
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            group_leakage += len(groups_by_split[left] & groups_by_split[right])
    manifest = {
        "revision": input_manifest.get("revision"),
        "normalization": "ord-retro-v2-curated",
        "mode": "retro",
        "task": "retrosynthesis",
        "grouping": "source group (patent/DOI/publication URL/record)",
        "seed": args.seed,
        "max_source": args.max_source,
        "max_target": args.max_target,
        "max_reactants": args.max_reactants,
        "license": "CC-BY-SA-4.0",
        "input_dataset": str(input_dir),
        "input_manifest_sha256": sha256(input_dir / "manifest.json"),
        "curation": (
            "organic reactant fragments only; common reagents/solvents kept when listed as REACTANT; <= max_reactants"
            if args.keep_common_reactants
            else "organic reactant fragments only; excluded isolated ions/counterions/common solvents and reagents; <= max_reactants"
        ),
        "excluded_fragments": [] if args.keep_common_reactants else sorted(EXCLUDED_FRAGMENTS),
        "rows_with_conditions": sum(
            1 for row_list in rows_by_split.values() for row in row_list if row.get("condition_variants")
        ),
        "rejections": dict(rejections),
        "removed_duplicate_pairs": removed_duplicates,
        "removed_cross_split_product_rows": removed_product_leakage,
        "splits": split_specs,
        "strict_split_groups": {split: len(groups_by_split[split]) for split in SPLITS},
        "source_group_leakage": group_leakage,
        "product_overlap_across_splits": 0,
        "split_policy": "source group hash split (80/10/10) with cross-split product rows removed",
        "input_definition": "single canonical product SMILES",
        "target_definition": "canonical sorted curated organic REACTANT-role component SMILES",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build a role-aware single-step retrosynthesis dataset from ORD")
    parser.add_argument(
        "--source-manifest", type=Path, default=Path("metadata/ord-data-5274485bd65df23794517aef6a3f6e0ac982a8ce.json")
    )
    parser.add_argument("--quality-report", type=Path, default=Path("data/splits/ord-full-v1/quality_report.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ord-full"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/ord-retro-v1"))
    parser.add_argument("--shard-dir", type=Path)
    parser.add_argument("--name-prefix", default="uspto-grants-")
    parser.add_argument("--max-files", type=int, default=6)
    parser.add_argument("--max-examples-per-file", type=int, default=25000)
    parser.add_argument("--max-source", type=int, default=128)
    parser.add_argument("--max-target", type=int, default=192)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--curate-input", type=Path)
    parser.add_argument("--curate-output", type=Path, default=Path("data/splits/ord-retro-v2"))
    parser.add_argument("--max-reactants", type=int, default=4)
    parser.add_argument(
        "--keep-common-reactants",
        action="store_true",
        help="keep common organic reagents/solvents in curated reactant targets when ORD labels them REACTANT",
    )
    args = parser.parse_args()
    if args.curate_input is not None:
        result = curate_retro_dataset(args)
        print(
            json.dumps(
                {
                    "splits": {split: result["splits"][split]["count"] for split in SPLITS},
                    "groups": result["strict_split_groups"],
                    "rejections": result["rejections"],
                    "removed_duplicate_pairs": result["removed_duplicate_pairs"],
                    "removed_cross_split_product_rows": result["removed_cross_split_product_rows"],
                    "source_group_leakage": result["source_group_leakage"],
                },
                indent=2,
            ),
            flush=True,
        )
        return
    result = build_retro_dataset(args)
    print(
        json.dumps(
            {
                "splits": {split: result["splits"][split]["count"] for split in SPLITS},
                "groups": result["strict_split_groups"],
                "raw_records_scanned": result["raw_records_scanned"],
                "accepted_pairs": result["accepted_pairs"],
                "source_group_leakage": result["source_group_leakage"],
                "rejections": result["rejections"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
