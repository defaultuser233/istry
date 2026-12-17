import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from chem_ai.chemistry.smiles import canonical

FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
CATEGORIES = (
    "exact_match",
    "stereochemistry_mismatch",
    "multi_component_prediction",
    "wrong_connectivity",
    "invalid_structure",
)


def canonical_without_stereo(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False)


def has_stereochemistry(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return False
    atoms = any(atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for atom in molecule.GetAtoms())
    bonds = any(bond.GetStereo() != Chem.BondStereo.STEREONONE for bond in molecule.GetBonds())
    return bool(atoms or bonds)


def fragment_count(smiles):
    return len(smiles.split("."))


def tanimoto_similarity(left, right):
    left_molecule = Chem.MolFromSmiles(left)
    right_molecule = Chem.MolFromSmiles(right)
    if left_molecule is None or right_molecule is None:
        return None
    left_fp = FINGERPRINT.GetFingerprintAsNumPy(left_molecule).astype(np.float32)
    right_fp = FINGERPRINT.GetFingerprintAsNumPy(right_molecule).astype(np.float32)
    intersection = float(left_fp @ right_fp)
    union = float(left_fp.sum() + right_fp.sum() - intersection)
    return intersection / union if union > 0 else 0.0


def classify_prediction(prediction, truth):
    if prediction is None or canonical(prediction) is None:
        return "invalid_structure"
    prediction_canonical = canonical(prediction)
    truth_canonical = canonical(truth)
    if truth_canonical is not None and prediction_canonical == truth_canonical:
        return "exact_match"
    prediction_flat = canonical_without_stereo(prediction_canonical)
    truth_flat = canonical_without_stereo(truth_canonical) if truth_canonical else None
    if prediction_flat is not None and truth_flat is not None and prediction_flat == truth_flat:
        return "stereochemistry_mismatch"
    if fragment_count(prediction_canonical) > 1:
        return "multi_component_prediction"
    return "wrong_connectivity"


def analyze_report(report, quality_report=None, examples_per_category=3):
    records = report.get("predictions", [])
    if not records:
        raise ValueError("Product report has no prediction records")
    predictions = []
    categories = {category: 0 for category in CATEGORIES}
    failures = {category: [] for category in CATEGORIES}
    truth_multi = truth_stereo = predicted_multi = predicted_stereo = 0
    valid = connectivity_matches = 0
    stereo_records = []
    multi_records = []
    for record in records:
        input_smiles = record.get("input", {}).get("smiles")
        metadata = record.get("metadata", {})
        truth = metadata.get("truth") or ""
        candidates = record.get("candidates") or []
        prediction = candidates[0].get("smiles") if candidates else None
        valid_flag = prediction is not None and canonical(prediction) is not None
        truth_is_stereo = has_stereochemistry(truth)
        truth_is_multi = fragment_count(truth) > 1
        prediction_is_stereo = bool(valid_flag and has_stereochemistry(prediction))
        prediction_is_multi = bool(valid_flag and fragment_count(prediction) > 1)
        truth_stereo += int(truth_is_stereo)
        truth_multi += int(truth_is_multi)
        predicted_stereo += int(prediction_is_stereo)
        predicted_multi += int(prediction_is_multi)
        valid += int(valid_flag)
        connectivity_match = False
        if valid_flag:
            prediction_flat = canonical_without_stereo(prediction)
            truth_flat = canonical_without_stereo(truth) if canonical(truth) else None
            connectivity_match = prediction_flat is not None and prediction_flat == truth_flat
            connectivity_matches += int(connectivity_match)
        category = classify_prediction(prediction, truth)
        categories[category] += 1
        similarity = tanimoto_similarity(prediction, truth) if valid_flag else None
        item = {
            "input": input_smiles,
            "truth": truth,
            "prediction": prediction,
            "category": category,
            "source_dataset": metadata.get("source_dataset"),
            "tanimoto_to_truth": similarity,
            "truth_fragment_count": fragment_count(truth),
            "prediction_fragment_count": fragment_count(prediction) if valid_flag else None,
            "truth_has_stereochemistry": truth_is_stereo,
            "prediction_has_stereochemistry": prediction_is_stereo,
        }
        predictions.append(item)
        if len(failures[category]) < examples_per_category:
            failures[category].append(item)
        if truth_is_stereo:
            stereo_records.append(
                {
                    "truth": truth,
                    "prediction": prediction,
                    "valid": valid_flag,
                    "exact_match": category == "exact_match",
                    "connectivity_match": connectivity_match,
                    "prediction_has_stereochemistry": prediction_is_stereo,
                }
            )
        if truth_is_multi:
            multi_records.append(
                {
                    "truth": truth,
                    "prediction": prediction,
                    "valid": valid_flag,
                    "exact_match": category == "exact_match",
                    "connectivity_match": connectivity_match,
                    "prediction_fragment_count": item["prediction_fragment_count"],
                }
            )
    count = len(records)
    result = {
        "count": count,
        "overall": {
            "valid": valid,
            "valid_rate": valid / count,
            "top1_exact": categories["exact_match"],
            "top1_exact_rate": categories["exact_match"] / count,
            "connectivity_match_ignoring_stereo": connectivity_matches,
            "connectivity_match_ignoring_stereo_rate": connectivity_matches / count,
        },
        "multi_product": {
            "truth_multi_component": truth_multi,
            "truth_multi_component_rate": truth_multi / count,
            "predicted_multi_component": predicted_multi,
            "predicted_multi_component_rate": predicted_multi / count,
            "truth_multi_component_subset": {
                "count": len(multi_records),
                "valid": sum(item["valid"] for item in multi_records),
                "exact_match": sum(item["exact_match"] for item in multi_records),
                "connectivity_match": sum(item["connectivity_match"] for item in multi_records),
            },
            "dataset_rejected_multiple_or_ambiguous_products": (
                (quality_report or {}).get("rejections", {}).get("multiple_or_ambiguous_products")
            ),
        },
        "stereochemistry": {
            "truth_with_stereochemistry": truth_stereo,
            "truth_with_stereochemistry_rate": truth_stereo / count,
            "predicted_with_stereochemistry": predicted_stereo,
            "predicted_with_stereochemistry_rate": predicted_stereo / count,
            "stereo_subset": {
                "count": len(stereo_records),
                "valid": sum(item["valid"] for item in stereo_records),
                "top1_exact": sum(item["exact_match"] for item in stereo_records),
                "top1_exact_rate": (
                    sum(item["exact_match"] for item in stereo_records) / len(stereo_records)
                    if stereo_records
                    else None
                ),
                "connectivity_match": sum(item["connectivity_match"] for item in stereo_records),
                "connectivity_match_rate": (
                    sum(item["connectivity_match"] for item in stereo_records) / len(stereo_records)
                    if stereo_records
                    else None
                ),
                "stereo_exact_among_connectivity_matches": (
                    sum(item["exact_match"] for item in stereo_records if item["connectivity_match"])
                    if stereo_records
                    else 0
                ),
                "prediction_has_stereochemistry": sum(
                    item["prediction_has_stereochemistry"] for item in stereo_records
                ),
            },
        },
        "failure_categories": categories,
        "typical_failures": failures,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate product multi-product, stereochemistry, and failure cases")
    parser.add_argument("--report", type=Path, default=Path("experiments/product-ord-full-local/report_test.json"))
    parser.add_argument("--quality-report", type=Path, default=Path("data/splits/ord-full-v1/quality_report.json"))
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/product-ord-full-local/product_diagnostics.json")
    )
    parser.add_argument("--examples-per-category", type=int, default=3)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    quality = None
    if args.quality_report.exists():
        quality = json.loads(args.quality_report.read_text(encoding="utf-8"))
    result = analyze_report(report, quality, args.examples_per_category)
    result["report"] = str(args.report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "count": result["count"],
                "overall": result["overall"],
                "multi_product": result["multi_product"],
                "stereochemistry": result["stereochemistry"],
                "failure_categories": result["failure_categories"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
