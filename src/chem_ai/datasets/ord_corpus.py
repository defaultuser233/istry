import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile

from google.protobuf.json_format import MessageToDict
from ord_schema import datasets
from ord_schema.message_helpers import generate_reaction_smiles, smiles_from_compound
from ord_schema.proto.reaction_pb2 import (
    Analysis,
    Pressure,
    PressureConditions,
    ReactionIdentifier,
    ReactionRole,
    Temperature,
    TemperatureConditions,
)
from rdkit import Chem, rdBase
from rdkit.Chem import rdChemReactions

from chem_ai.chemistry.smiles import canonical
from chem_ai.datasets.ord import SPLITS, sha256, split_for
from chem_ai.ingestion.ord import LICENSE, load_or_create_manifest, verify


def reaction_time(value):
    if not value.HasField("value"):
        return None
    return {
        "value": value.value,
        "unit": value.TimeUnit.Name(value.units),
        "precision": value.precision if value.HasField("precision") else None,
    }


def raw_field_presence(reaction):
    identifiers = list(reaction.identifiers)
    outcomes = list(reaction.outcomes)
    products = [product for outcome in outcomes for product in outcome.products]
    return {
        "reaction_id": bool(reaction.reaction_id),
        "patent": bool(reaction.provenance.patent),
        "doi": bool(reaction.provenance.doi),
        "publication_url": bool(reaction.provenance.publication_url),
        "input_components": any(reaction_input.components for reaction_input in reaction.inputs.values()),
        "reaction_smiles": any(
            item.type in (ReactionIdentifier.REACTION_SMILES, ReactionIdentifier.REACTION_CXSMILES) and item.value
            for item in identifiers
        ),
        "mapped_reaction_smiles": any(
            (item.HasField("is_mapped") and item.is_mapped) or re.search(r":\d+", item.value)
            for item in identifiers
            if item.value
        ),
        "conditions": bool(reaction.conditions.ListFields()),
        "temperature": reaction.conditions.HasField("temperature"),
        "outcomes": bool(outcomes),
        "products": bool(products),
        "yield_measurements": any(
            measurement.type == measurement.YIELD for product in products for measurement in product.measurements
        ),
        "conversion": any(outcome.conversion.HasField("value") for outcome in outcomes),
        "analyses": any(outcome.analyses for outcome in outcomes),
    }


def accepted_field_presence(row):
    conditions, outcome, quality = row["conditions"], row["outcome"], row["quality"]
    return {
        "conditions": bool(conditions),
        "temperature": "temperature" in conditions,
        "pressure": "pressure" in conditions,
        "reaction_time": bool(outcome["reaction_times"]),
        "yield": bool(outcome["yields"]),
        "conversion": bool(outcome["conversions"]),
        "analyses": bool(outcome["analyses"]),
        "mapping_present": quality["mapping_valid"] is not None,
        "mapping_valid": quality["mapping_valid"] is True,
        "mapping_invalid": quality["mapping_valid"] is False,
    }


def condition_values(reaction):
    conditions = {}
    if reaction.conditions.HasField("temperature"):
        temperature = reaction.conditions.temperature
        entry = {}
        if temperature.HasField("setpoint") and temperature.setpoint.HasField("value"):
            entry["setpoint"] = {
                "value": temperature.setpoint.value,
                "unit": Temperature.TemperatureUnit.Name(temperature.setpoint.units),
            }
        if temperature.HasField("control"):
            entry["control"] = TemperatureConditions.TemperatureControl.TemperatureControlType.Name(
                temperature.control.type
            )
            entry["control_details"] = temperature.control.details or None
        if entry:
            conditions["temperature"] = entry
    if reaction.conditions.HasField("pressure"):
        pressure = reaction.conditions.pressure
        entry = {}
        if pressure.HasField("setpoint") and pressure.setpoint.HasField("value"):
            entry["setpoint"] = {
                "value": pressure.setpoint.value,
                "unit": Pressure.PressureUnit.Name(pressure.setpoint.units),
            }
        if pressure.HasField("control"):
            entry["control"] = PressureConditions.PressureControl.PressureControlType.Name(pressure.control.type)
            entry["control_details"] = pressure.control.details or None
        if entry:
            conditions["pressure"] = entry
    raw = MessageToDict(reaction.conditions, preserving_proto_field_name=True, use_integers_for_enums=False)
    if raw:
        conditions["raw"] = raw
    return conditions


def outcome_values(reaction, product_smiles):
    yields = []
    conversions = []
    reaction_times = []
    analyses = []
    for outcome in reaction.outcomes:
        time_value = reaction_time(outcome.reaction_time)
        if time_value is not None:
            reaction_times.append(time_value)
        if outcome.conversion.HasField("value"):
            conversions.append({"value": outcome.conversion.value, "unit": "percent"})
        analyses.extend(
            {"key": key, "type": Analysis.AnalysisType.Name(analysis.type), "details": analysis.details or None}
            for key, analysis in outcome.analyses.items()
        )
        for product in outcome.products:
            smiles = smiles_from_compound(product)
            if smiles is None or canonical(smiles) != product_smiles:
                continue
            for measurement in product.measurements:
                if measurement.type != measurement.YIELD:
                    continue
                value = None
                if measurement.HasField("percentage") and measurement.percentage.HasField("value"):
                    value = {"value": measurement.percentage.value, "unit": "percent"}
                elif measurement.HasField("float_value") and measurement.float_value.HasField("value"):
                    value = {"value": measurement.float_value.value, "unit": None}
                if value is not None:
                    yields.append(
                        {
                            **value,
                            "details": measurement.details or None,
                            "analysis_key": measurement.analysis_key or None,
                        }
                    )
    return {
        "yields": yields,
        "conversions": conversions,
        "reaction_times": reaction_times,
        "analyses": analyses,
    }


def parse_reaction(reaction, dataset_id, dataset_name, source_file, max_source, max_target):
    reaction_id = reaction.reaction_id.strip()
    if not reaction_id:
        reaction_id = hashlib.sha256(reaction.SerializeToString()).hexdigest()
    patent = reaction.provenance.patent.strip().upper() or None
    doi = reaction.provenance.doi.strip().lower() or None
    publication_url = reaction.provenance.publication_url.strip() or None
    document_id = patent or doi or publication_url
    group_id = (
        f"patent:{patent}"
        if patent
        else f"doi:{doi}"
        if doi
        else f"url:{publication_url}"
        if publication_url
        else f"record:{dataset_id}:{reaction_id}"
    )

    parsed = None
    raw_smiles = [
        identifier.value
        for identifier in reaction.identifiers
        if identifier.type in (ReactionIdentifier.REACTION_SMILES, ReactionIdentifier.REACTION_CXSMILES)
        and identifier.value
    ]
    for value in raw_smiles:
        try:
            candidate = rdChemReactions.ReactionFromSmarts(value, useSmiles=True)
            if candidate and candidate.GetNumReactantTemplates():
                parsed = candidate
                break
        except (RuntimeError, ValueError):
            pass
    if parsed is None:
        try:
            generated = generate_reaction_smiles(
                reaction, allow_incomplete=True, allow_unspecified_roles=True, include_agents=True
            )
            parsed = rdChemReactions.ReactionFromSmarts(generated, useSmiles=True)
        except (RuntimeError, ValueError):
            return "unreadable_reaction", None
    if parsed is None or not parsed.GetNumReactantTemplates() or not parsed.GetNumProductTemplates():
        return "incomplete_reaction", None

    products = {}
    candidates = []
    for outcome in reaction.outcomes:
        for product in outcome.products:
            if product.reaction_role not in (ReactionRole.PRODUCT, ReactionRole.UNSPECIFIED):
                continue
            smiles = smiles_from_compound(product)
            normalized = canonical(smiles) if smiles else None
            if normalized is None:
                continue
            is_desired = product.HasField("is_desired_product") and product.is_desired_product
            explicitly_undesired = product.HasField("is_desired_product") and not product.is_desired_product
            if is_desired:
                products[normalized] = True
            elif not explicitly_undesired:
                candidates.append(normalized)
    selected = products if products else {item: False for item in candidates}
    if not selected:
        for molecule in parsed.GetProducts():
            normalized = canonical(Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True))
            if normalized:
                selected[normalized] = False
    if not selected:
        return "missing_product_structure", None
    if len(selected) != 1:
        return "multiple_or_ambiguous_products", None
    product = next(iter(selected))

    input_smiles = [
        Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        for molecule in (*parsed.GetReactants(), *parsed.GetAgents())
    ]
    source = canonical(".".join(input_smiles))
    if source is None:
        return "invalid_input_structure", None
    if len(source) + 2 > max_source or len(product) + 2 > max_target:
        return "over_length", None
    if product in source.split("."):
        return "product_already_in_input", None

    left_maps = {}
    right_maps = {}
    duplicate_maps = False
    for molecule in parsed.GetReactants():
        for atom in molecule.GetAtoms():
            atom_map = atom.GetAtomMapNum()
            if atom_map:
                duplicate_maps |= atom_map in left_maps
                left_maps[atom_map] = atom.GetSymbol()
    for molecule in parsed.GetProducts():
        for atom in molecule.GetAtoms():
            atom_map = atom.GetAtomMapNum()
            if atom_map:
                duplicate_maps |= atom_map in right_maps
                right_maps[atom_map] = atom.GetSymbol()
    has_mapping = bool(left_maps or right_maps)
    mapping_valid = None
    if has_mapping:
        shared = left_maps.keys() & right_maps.keys()
        mapping_valid = bool(left_maps and right_maps and shared) and not duplicate_maps
        mapping_valid &= all(left_maps[key] == right_maps[key] for key in shared)

    source_records = {
        "dataset": "ORD",
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "record_id": reaction_id,
        "file": source_file,
        "document_id": document_id,
        "patent": patent,
        "doi": doi,
        "publication_url": publication_url,
        "license": LICENSE,
        "group_id": group_id,
    }
    row = {
        "input": source,
        "product": product,
        "group_id": group_id,
        "source_groups": [group_id],
        "source_records": [source_records],
        "conditions": condition_values(reaction),
        "outcome": outcome_values(reaction, product),
        "quality": {
            "structure_valid": True,
            "mapping_valid": mapping_valid,
            "mapped_reactant_atoms": len(left_maps),
            "mapped_product_atoms": len(right_maps),
            "conditions_present": bool(reaction.conditions.ListFields()),
        },
    }
    return None, row


def create_table(connection):
    connection.execute("""
        CREATE TABLE IF NOT EXISTS records (
            split TEXT NOT NULL,
            input TEXT NOT NULL,
            product TEXT NOT NULL,
            group_id TEXT NOT NULL,
            source_record TEXT NOT NULL,
            conditions TEXT NOT NULL,
            outcome TEXT NOT NULL,
            quality TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            reaction_id TEXT NOT NULL,
            UNIQUE(dataset_id, reaction_id)
        )
    """)
    connection.execute("CREATE INDEX IF NOT EXISTS records_input_split ON records(input, split)")
    connection.execute("CREATE INDEX IF NOT EXISTS records_group_split ON records(group_id, split)")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS file_runs (
            path TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            dataset_name TEXT NOT NULL,
            raw_records INTEGER NOT NULL,
            accepted_messages INTEGER NOT NULL,
            rejections TEXT NOT NULL,
            raw_fields TEXT NOT NULL,
            accepted_fields TEXT NOT NULL
        )
    """)


def field_coverage(counts, total):
    return {
        field: {"count": counts[field], "fraction": round(counts[field] / total, 6) if total else 0.0}
        for field in sorted(counts)
    }


def prepare(raw_root, source_manifest, output, seed, max_source, max_target, limit_files=0):
    if output.exists():
        raise FileExistsError(f"Dataset output already exists: {output}")
    manifest = load_or_create_manifest(source_manifest)
    entries = manifest["files"][:limit_files] if limit_files else manifest["files"]
    for entry in entries:
        path = raw_root / Path(entry["path"]).relative_to("data")
        if not verify(path, entry):
            raise ValueError(f"Missing or invalid raw ORD file: {path}")

    output.parent.mkdir(parents=True, exist_ok=True)
    stage_config = {
        "pipeline": "ord-product-normalization-v3",
        "revision": manifest["revision"],
        "limit_files": limit_files,
        "seed": seed,
        "max_source": max_source,
        "max_target": max_target,
    }
    stage_id = hashlib.sha256(json.dumps(stage_config, sort_keys=True).encode()).hexdigest()[:16]
    stage_dir = Path("data/staging")
    stage_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = str(stage_dir.resolve())
    for variable in ("TMP", "TEMP", "TMPDIR"):
        os.environ[variable] = temp_dir
    database = stage_dir / f"ord-{stage_id}.sqlite"
    rejects = Counter()
    raw_fields = Counter()
    accepted_fields = Counter()
    datasets_seen = {}
    accepted_messages = raw_records = 0
    temporary_output_context = tempfile.TemporaryDirectory(prefix="ord-pipeline-", dir=output.parent)
    temporary_output = Path(temporary_output_context.name) / "splits"
    temporary_output.mkdir()
    connection = sqlite3.connect(database, timeout=120)
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    create_table(connection)
    try:
        with rdBase.BlockLogs():
            for entry in entries:
                previous = connection.execute(
                    "SELECT sha256, dataset_id, dataset_name, raw_records, accepted_messages, "
                    "rejections, raw_fields, accepted_fields FROM file_runs WHERE path=?",
                    (entry["path"],),
                ).fetchone()
                if previous:
                    if previous[0] != entry["sha256"]:
                        raise ValueError(f"Staging data source hash changed: {entry['path']}")
                    _, dataset_id, dataset_name, raw_count, accepted_count, rejects_json, raw_json, accepted_json = (
                        previous
                    )
                    file_rejects = json.loads(rejects_json)
                    file_raw_fields = json.loads(raw_json)
                    file_accepted_fields = json.loads(accepted_json)
                    raw_records += raw_count
                    accepted_messages += accepted_count
                    rejects.update(file_rejects)
                    raw_fields.update(file_raw_fields)
                    accepted_fields.update(file_accepted_fields)
                    datasets_seen[entry["path"]] = {
                        "dataset_id": dataset_id,
                        "name": dataset_name,
                        "records": raw_count,
                        "accepted": accepted_count,
                        "rejected": file_rejects,
                        "raw_fields": file_raw_fields,
                        "accepted_fields": file_accepted_fields,
                    }
                    print(json.dumps({"status": "resume_skip", "dataset": dataset_name}), flush=True)
                    continue

                path = raw_root / Path(entry["path"]).relative_to("data")
                view = datasets.load_dataset(path)
                dataset_id = view.dataset_id or Path(entry["path"]).stem
                dataset_name = view.name or dataset_id
                counts = Counter()
                local_rejects = Counter()
                local_raw_fields = Counter()
                local_accepted_fields = Counter()
                batch = []
                for reaction in view.reactions:
                    counts["raw"] += 1
                    local_raw_fields.update(
                        {key: 1 for key, present in raw_field_presence(reaction).items() if present}
                    )
                    reason, row = parse_reaction(
                        reaction, dataset_id, dataset_name, entry["path"], max_source, max_target
                    )
                    if reason:
                        local_rejects[reason] += 1
                        rejects[reason] += 1
                        continue
                    counts["accepted"] += 1
                    local_accepted_fields.update(accepted_field_presence(row))
                    group_id = row["group_id"]
                    batch.append(
                        (
                            split_for(group_id, seed),
                            row["input"],
                            row["product"],
                            group_id,
                            json.dumps(row["source_records"][0], sort_keys=True),
                            json.dumps(row["conditions"], sort_keys=True),
                            json.dumps(row["outcome"], sort_keys=True),
                            json.dumps(row["quality"], sort_keys=True),
                            dataset_id,
                            row["source_records"][0]["record_id"],
                        )
                    )
                    if len(batch) >= 10000:
                        connection.executemany(
                            "INSERT OR IGNORE INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", batch
                        )
                        connection.commit()
                        batch.clear()
                if batch:
                    connection.executemany("INSERT OR IGNORE INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", batch)
                connection.execute(
                    "INSERT INTO file_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        entry["path"],
                        entry["sha256"],
                        dataset_id,
                        dataset_name,
                        counts["raw"],
                        counts["accepted"],
                        json.dumps(dict(local_rejects), sort_keys=True),
                        json.dumps(dict(local_raw_fields), sort_keys=True),
                        json.dumps(dict(local_accepted_fields), sort_keys=True),
                    ),
                )
                connection.commit()
                raw_records += counts["raw"]
                accepted_messages += counts["accepted"]
                raw_fields.update(local_raw_fields)
                accepted_fields.update(local_accepted_fields)
                datasets_seen[entry["path"]] = {
                    "dataset_id": dataset_id,
                    "name": dataset_name,
                    "records": counts["raw"],
                    "accepted": counts["accepted"],
                    "rejected": dict(local_rejects),
                    "raw_fields": dict(local_raw_fields),
                    "accepted_fields": dict(local_accepted_fields),
                }
                print(
                    json.dumps({"status": "processed", "dataset": dataset_name, **datasets_seen[entry["path"]]}),
                    flush=True,
                )

        cross_split = connection.execute(
            "SELECT COUNT(*) FROM (SELECT input FROM records GROUP BY input HAVING COUNT(DISTINCT split) > 1)"
        ).fetchone()[0]
        cross_split_groups = connection.execute(
            "SELECT COUNT(*) FROM (SELECT group_id FROM records GROUP BY group_id HAVING COUNT(DISTINCT split) > 1)"
        ).fetchone()[0]
        if cross_split_groups:
            raise ValueError(f"Source groups cross partitions: {cross_split_groups}")
        cross_split_clause = "input NOT IN (SELECT input FROM records GROUP BY input HAVING COUNT(DISTINCT split) > 1)"
        duplicate_pairs = connection.execute(
            f"SELECT COALESCE(SUM(n - 1), 0) FROM (SELECT COUNT(*) AS n FROM records "
            f"WHERE {cross_split_clause} GROUP BY split, input, product)"
        ).fetchone()[0]
        grouped_counts = dict(
            connection.execute(
                f"SELECT split, COUNT(*) FROM (SELECT split, input, product FROM records "
                f"WHERE {cross_split_clause} GROUP BY split, input, product) GROUP BY split"
            ).fetchall()
        )
        if not limit_files and not all(grouped_counts.get(split, 0) for split in SPLITS):
            raise ValueError(f"At least one partition is empty: {grouped_counts}")

        retained = connection.execute(
            "SELECT split, input, product, COUNT(*), json_group_array(DISTINCT group_id), "
            "json_group_array(json_object('dataset_id', dataset_id, 'reaction_id', reaction_id, "
            "'source', json(source_record), 'conditions', json(conditions), 'outcome', json(outcome), "
            "'quality', json(quality))) "
            f"FROM records WHERE {cross_split_clause} "
            "GROUP BY split, input, product ORDER BY split, input, product"
        )
        split_paths = {split: temporary_output / f"{split}.jsonl" for split in SPLITS}
        files = {split: path.open("x", encoding="utf-8", newline="\n") for split, path in split_paths.items()}
        split_counts = Counter()
        try:
            for split, source, product, source_count, group_json, records_json in retained:
                groups = json.loads(group_json)
                row = {
                    "input": source,
                    "product": product,
                    "group_id": groups[0] if groups else None,
                    "source_groups": groups,
                    "source_records": json.loads(records_json),
                    "duplicate_source_count": source_count,
                }
                files[split].write(json.dumps(row, separators=(",", ":")) + "\n")
                split_counts[split] += 1
        finally:
            for file in files.values():
                file.close()
        unique_records = connection.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        unique_source_groups = connection.execute("SELECT COUNT(DISTINCT group_id) FROM records").fetchone()[0]
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        connection.close()

    split_specs = {split: {"count": split_counts[split], "sha256": sha256(path)} for split, path in split_paths.items()}
    raw_field_report = field_coverage(raw_fields, raw_records)
    accepted_field_report = field_coverage(accepted_fields, accepted_messages)
    quality_report = {
        "revision": manifest["revision"],
        "license": manifest["license"],
        "raw_records": raw_records,
        "accepted_reaction_messages": accepted_messages,
        "unique_source_records": unique_records,
        "raw_field_coverage": raw_field_report,
        "accepted_field_coverage": accepted_field_report,
        "rejections": dict(rejects),
        "cross_split_inputs_removed": cross_split,
        "remaining_cross_split_inputs": 0,
        "cross_split_source_groups": cross_split_groups,
        "duplicate_pairs_merged": duplicate_pairs,
        "unique_source_groups": unique_source_groups,
        "splits": split_specs,
        "source_datasets": datasets_seen,
    }
    (temporary_output / "quality_report.json").write_text(
        json.dumps(quality_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    output_manifest = {
        "source": manifest["source"],
        "repository": manifest["repository"],
        "revision": manifest["revision"],
        "catalog_revision": manifest["catalog_revision"],
        "license": manifest["license"],
        "license_url": manifest["license_url"],
        "normalization": stage_config["pipeline"],
        "rdkit": rdBase.rdkitVersion,
        "ord_schema": version("ord-schema"),
        "seed": seed,
        "max_source": max_source,
        "max_target": max_target,
        "staging_database": str(database),
        "source_manifest_file_count": manifest["file_count"],
        "raw_file_count": len(entries),
        "raw_bytes": sum(entry["bytes"] for entry in entries),
        "raw_sha256_by_path": {entry["path"]: entry["sha256"] for entry in entries},
        "raw_record_count": raw_records,
        "accepted_reaction_messages": accepted_messages,
        "unique_source_records": unique_records,
        "cross_split_inputs_removed": cross_split,
        "remaining_cross_split_inputs": 0,
        "cross_split_source_groups": cross_split_groups,
        "duplicate_pairs_merged": duplicate_pairs,
        "rejections": dict(rejects),
        "raw_field_coverage": raw_field_report,
        "accepted_field_coverage": accepted_field_report,
        "source_datasets": datasets_seen,
        "splits": split_specs,
        "quality_report_sha256": sha256(temporary_output / "quality_report.json"),
    }
    (temporary_output / "manifest.json").write_text(
        json.dumps(output_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_output.replace(output)
    temporary_output_context.cleanup()
    print(
        json.dumps(
            {
                "raw_records": raw_records,
                "accepted_reaction_messages": accepted_messages,
                "unique_source_records": unique_records,
                "cross_split_inputs_removed": cross_split,
                "duplicate_pairs_merged": duplicate_pairs,
                "rejections": dict(rejects),
                "splits": split_specs,
                "staging_database": str(database),
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Normalize a pinned full ORD corpus into product-prediction splits")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ord-full"))
    parser.add_argument(
        "--source-manifest", type=Path, default=Path("metadata/ord-data-5274485bd65df23794517aef6a3f6e0ac982a8ce.json")
    )
    parser.add_argument("--output", type=Path, default=Path("data/splits/ord-full-v1"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-source", type=int, default=256)
    parser.add_argument("--max-target", type=int, default=128)
    parser.add_argument("--limit-files", type=int, default=0)
    args = parser.parse_args()
    if args.limit_files < 0:
        parser.error("--limit-files cannot be negative")
    prepare(
        args.raw_dir, args.source_manifest, args.output, args.seed, args.max_source, args.max_target, args.limit_files
    )


if __name__ == "__main__":
    main()
