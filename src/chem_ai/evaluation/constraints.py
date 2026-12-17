import argparse
import json
import math
from pathlib import Path

TEMPERATURE_RANGE = (-100.0, 400.0)
TIME_HOURS_RANGE = (0.0, 10000.0)
YIELD_RANGE = (0.0, 100.0)


def check_yield_prediction(prediction, lower=None, upper=None, minimum=YIELD_RANGE[0], maximum=YIELD_RANGE[1]):
    violations = []
    if prediction is None or not math.isfinite(prediction):
        violations.append("nonfinite_prediction")
    elif not minimum <= prediction <= maximum:
        violations.append("prediction_out_of_range")
    if lower is not None and upper is not None:
        if not (math.isfinite(lower) and math.isfinite(upper)):
            violations.append("nonfinite_interval")
        elif lower > upper:
            violations.append("interval_inverted")
        elif lower < minimum or upper > maximum:
            violations.append("interval_out_of_range")
    return {"valid": not violations, "violations": violations}


def check_condition_prediction(solvents=None, catalysts=None, temperature=None, time_hours=None, allowed_labels=None):
    violations = []
    if allowed_labels is not None:
        allowed_solvents = allowed_labels.get("solvents")
        allowed_catalysts = allowed_labels.get("catalysts_or_reagents", allowed_labels.get("catalysts"))
        if allowed_solvents is not None and solvents is not None:
            if any(label not in allowed_solvents for label in solvents):
                violations.append("unknown_solvent_label")
        if allowed_catalysts is not None and catalysts is not None:
            if any(label not in allowed_catalysts for label in catalysts):
                violations.append("unknown_catalyst_or_reagent_label")
    if temperature is not None:
        if not math.isfinite(float(temperature)):
            violations.append("nonfinite_temperature")
        elif not TEMPERATURE_RANGE[0] <= float(temperature) <= TEMPERATURE_RANGE[1]:
            violations.append("temperature_out_of_range")
    if time_hours is not None:
        if not math.isfinite(float(time_hours)):
            violations.append("nonfinite_time")
        elif not TIME_HOURS_RANGE[0] <= float(time_hours) <= TIME_HOURS_RANGE[1]:
            violations.append("time_out_of_range")
    return {"valid": not violations, "violations": violations}


def annotate_condition_candidates(candidates, constraints):
    allowed_solvents = constraints.get("allowed_solvents")
    allowed_catalysts = constraints.get("allowed_catalysts")
    min_temperature = constraints.get("min_temperature")
    max_temperature = constraints.get("max_temperature")
    max_time_hours = constraints.get("max_time_hours")
    min_probability = constraints.get("min_probability")
    annotated = []
    for candidate in candidates:
        reasons = []
        kind = candidate.get("type")
        if min_probability is not None and "probability" in candidate:
            if candidate["probability"] < min_probability:
                reasons.append("probability_below_minimum")
        if kind == "solvent" and allowed_solvents is not None:
            if candidate.get("label") not in allowed_solvents:
                reasons.append("solvent_not_allowed")
        elif kind == "catalyst_or_reagent" and allowed_catalysts is not None:
            if candidate.get("label") not in allowed_catalysts:
                reasons.append("catalyst_not_allowed")
        elif kind == "numeric":
            temperature = candidate.get("temperature")
            time_hours = candidate.get("time_hours")
            if temperature is not None:
                if min_temperature is not None and temperature < min_temperature:
                    reasons.append("temperature_below_minimum")
                if max_temperature is not None and temperature > max_temperature:
                    reasons.append("temperature_above_maximum")
            if time_hours is not None:
                if time_hours < 0:
                    reasons.append("time_negative")
                if max_time_hours is not None and time_hours > max_time_hours:
                    reasons.append("time_above_maximum")
        annotated.append(
            {
                **candidate,
                "constraint_satisfied": not reasons,
                "constraint_violations": reasons,
            }
        )
    return annotated


def summarize_constraint_checks(results):
    checked = len(results)
    violated = sum(not result["valid"] for result in results)
    counts = {}
    for result in results:
        for violation in result["violations"]:
            counts[violation] = counts.get(violation, 0) + 1
    return {
        "checked": checked,
        "violations": violated,
        "violation_rate": violated / checked if checked else 0.0,
        "violation_counts": counts,
    }


def main():
    parser = argparse.ArgumentParser(description="Annotate condition candidates against hard constraints")
    parser.add_argument(
        "--candidates",
        type=Path,
        required=True,
        help="JSON file containing a candidates list or an object with a candidates field",
    )
    parser.add_argument("--allowed-solvents", nargs="*")
    parser.add_argument("--allowed-catalysts", nargs="*")
    parser.add_argument("--min-temperature", type=float)
    parser.add_argument("--max-temperature", type=float)
    parser.add_argument("--max-time-hours", type=float)
    parser.add_argument("--min-probability", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.candidates.read_text(encoding="utf-8"))
    candidates = payload["candidates"] if isinstance(payload, dict) else payload
    constraints = {
        "allowed_solvents": args.allowed_solvents,
        "allowed_catalysts": args.allowed_catalysts,
        "min_temperature": args.min_temperature,
        "max_temperature": args.max_temperature,
        "max_time_hours": args.max_time_hours,
        "min_probability": args.min_probability,
    }
    annotated = annotate_condition_candidates(candidates, constraints)
    result = {
        "constraints": constraints,
        "candidates": annotated,
        "selected": [item for item in annotated if item["constraint_satisfied"]],
        "rejected": [item for item in annotated if not item["constraint_satisfied"]],
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
