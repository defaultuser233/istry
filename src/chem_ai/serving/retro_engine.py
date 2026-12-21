import json
import threading
import time
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
import torch

from chem_ai.chemistry.retrosynthesis_templates import template_candidates
from chem_ai.chemistry.smiles import canonical
from chem_ai.evaluation.confidence import RefusalPolicy, sequence_mean_logprob
from chem_ai.evaluation.ood import TanimotoOODDetector
from chem_ai.models.product import UNK
from chem_ai.training.cli import device_for, load_checkpoint

DEFAULT_CHECKPOINT = Path("experiments/retro-ord-uspto-pretrain-v2/best.pt")
MAX_BEAM_SIZE = 10


def molecule_svg(smiles, width=420, height=260):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    rdDepictor.Compute2DCoords(molecule)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    options = drawer.drawOptions()
    options.clearBackground = True
    options.padding = 0.08
    options.bondLineWidth = 2
    options.minFontSize = 12
    options.maxFontSize = 18
    options.addStereoAnnotation = False
    drawer.DrawMolecule(molecule)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def molecule_properties(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return {
        "formula": rdMolDescriptors.CalcMolFormula(molecule),
        "molecular_weight": round(float(Descriptors.MolWt(molecule)), 2),
    }


class RetroService:
    def __init__(
        self,
        checkpoint=DEFAULT_CHECKPOINT,
        device="cuda",
        beam_size=5,
        ood_detector=None,
        refusal_policy=None,
        condition_model=None,
    ):
        self.checkpoint = Path(checkpoint)
        self.requested_device = device
        self.default_beam_size = int(beam_size)
        self.ood_detector_dir = Path(ood_detector) if ood_detector else self.checkpoint.parent / "ood_detector"
        self.refusal_policy_path = (
            Path(refusal_policy) if refusal_policy else self.checkpoint.parent / "refusal_policy.json"
        )
        self.condition_model_path = (
            Path(condition_model) if condition_model else self.checkpoint.parent / "condition_model.joblib"
        )
        self.device = None
        self.model = None
        self.vocab = None
        self.saved = None
        self.detector = None
        self.policy = None
        self.condition_bundle = None
        self._lock = threading.Lock()
        self._loaded = False

    def load(self):
        with self._lock:
            if self._loaded:
                return self
            if not self.checkpoint.exists():
                raise FileNotFoundError(f"Retro checkpoint not found: {self.checkpoint}")
            self.device = device_for(self.requested_device)
            self.model, self.vocab, self.saved = load_checkpoint(self.checkpoint, self.device)
            self.detector = TanimotoOODDetector.load(self.ood_detector_dir) if self.ood_detector_dir.exists() else None
            self.policy = RefusalPolicy.load(self.refusal_policy_path) if self.refusal_policy_path.exists() else None
            if self.condition_model_path.exists():
                from chem_ai.training.condition_retro import load_condition_bundle

                self.condition_bundle = load_condition_bundle(self.condition_model_path)
            self._loaded = True
            return self

    def _run_manifest(self):
        path = self.checkpoint.parent / "run.json"
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def status(self):
        run = self._run_manifest()
        config = (self.saved or {}).get("config") or run.get("model") or {}
        parameters = run.get("parameters")
        if parameters is None and self.saved is not None and self.model is not None:
            parameters = sum(parameter.numel() for parameter in self.model.parameters())
        metrics_path = self.checkpoint.parent / "metrics.json"
        metrics = {}
        if metrics_path.exists():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                metrics = {}
        return {
            "ready": self._loaded,
            "task": "single-step-retrosynthesis",
            "checkpoint": str(self.checkpoint),
            "device": str(self.device) if self.device is not None else self.requested_device,
            "model_epoch": (self.saved or {}).get("epoch") or run.get("best_epoch"),
            "run_id": run.get("run_id"),
            "parameters": parameters,
            "config": config,
            "best_validation_loss": metrics.get("best_validation_loss"),
            "ood_threshold": self.detector.threshold if self.detector is not None else None,
            "min_token_logprob": self.policy.min_token_logprob if self.policy is not None else None,
            "default_beam_size": self.default_beam_size,
            "conditions_available": self.condition_bundle is not None,
        }

    def predict(self, smiles, beam_size=None):
        if beam_size is None:
            beam_size = self.default_beam_size
        beam_size = int(beam_size)
        if not 1 <= beam_size <= MAX_BEAM_SIZE:
            raise ValueError(f"beam_size must be between 1 and {MAX_BEAM_SIZE}")
        self.load()
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("Invalid product SMILES")
        source_smiles = canonical(smiles.strip())
        if not source_smiles:
            raise ValueError("Invalid product SMILES")
        ids = self.vocab.encode(source_smiles)
        max_source = self.saved["config"]["max_source"]
        if len(ids) > max_source or UNK in ids:
            raise ValueError(
                f"Input product exceeds the trained length ({max_source} tokens) or contains unseen symbols"
            )
        started = time.perf_counter()
        with self._lock, torch.inference_mode(), rdBase.BlockLogs():
            source = torch.tensor([ids], dtype=torch.long, device=self.device)
            if beam_size > 1:
                token_lists = self.model.generate_beam(source, beam_size=beam_size, candidate_count=beam_size)
            else:
                token_lists = [self.model.generate(source)[0]]
            condition_predictor = None
            if self.condition_bundle is not None:
                from chem_ai.training.condition_retro import predict_conditions

                condition_predictor = predict_conditions
            model_candidates = []
            for rank, tokens in enumerate(token_lists, start=1):
                decoded = self.vocab.decode(tokens)
                normalized = canonical(decoded) if decoded else None
                logprob = sequence_mean_logprob(self.model, ids, tokens, self.device)
                self_included = bool(normalized is not None and source_smiles in normalized.split("."))
                fragments = normalized.split(".") if normalized else []
                reasons = []
                if normalized is None:
                    reasons.append("invalid_structure")
                if self_included:
                    reasons.append("input_product_in_reactants")
                if self.policy is not None and (logprob is None or logprob < self.policy.min_token_logprob):
                    reasons.append("low_sequence_confidence")
                conditions = None
                if condition_predictor is not None and normalized is not None:
                    conditions = condition_predictor(self.condition_bundle, source_smiles, normalized, top_k=3)
                model_candidates.append(
                    {
                        "rank": rank,
                        "smiles": normalized,
                        "raw": decoded,
                        "valid": normalized is not None,
                        "fragments": fragments,
                        "fragment_count": len(fragments),
                        "mean_token_logprob": logprob,
                        "self_included": self_included,
                        "refusal_reasons": reasons,
                        "svg": molecule_svg(normalized) if normalized else None,
                        "properties": molecule_properties(normalized) if normalized else None,
                        "conditions": conditions,
                        "source": "model",
                    }
                )
            template_entries = []
            for item in template_candidates(source_smiles):
                normalized = item["reactants"]
                conditions = None
                if condition_predictor is not None:
                    conditions = condition_predictor(self.condition_bundle, source_smiles, normalized, top_k=3)
                template_entries.append(
                    {
                        "rank": 0,
                        "smiles": normalized,
                        "raw": normalized,
                        "valid": True,
                        "fragments": normalized.split("."),
                        "fragment_count": len(normalized.split(".")),
                        "mean_token_logprob": None,
                        "self_included": False,
                        "refusal_reasons": [],
                        "svg": molecule_svg(normalized),
                        "properties": molecule_properties(normalized),
                        "conditions": conditions,
                        "source": "template",
                        "rule": item["rule"],
                        "rule_label": item["label"],
                    }
                )
            template_smiles = {entry["smiles"] for entry in template_entries}
            candidates = template_entries + [
                entry for entry in model_candidates if entry["smiles"] is None or entry["smiles"] not in template_smiles
            ]
            for index, entry in enumerate(candidates, start=1):
                entry["rank"] = index
            top = candidates[0] if candidates else None
            similarity = self.detector.score(source_smiles) if self.detector is not None else None
            valid = bool(top and top["valid"])
            if self.policy is not None and not (top and top.get("source") == "template"):
                decision = self.policy.decide(
                    valid,
                    similarity,
                    top["mean_token_logprob"] if top else None,
                )
            else:
                reasons = []
                if not valid:
                    reasons.append("invalid_structure")
                if self.detector is not None and (similarity is None or similarity < self.detector.threshold):
                    reasons.append("ood_input")
                if (
                    self.policy is not None
                    and top is not None
                    and top.get("source") != "template"
                    and (top["mean_token_logprob"] is None or top["mean_token_logprob"] < self.policy.min_token_logprob)
                ):
                    reasons.append("low_sequence_confidence")
                decision = {"refused": bool(reasons), "reasons": reasons}
            reasons = list(decision["reasons"])
            if top and top["self_included"] and "input_product_in_reactants" not in reasons:
                reasons.append("input_product_in_reactants")
            if self.detector is not None:
                if similarity is None or similarity < self.detector.threshold:
                    if "ood_input" not in reasons:
                        reasons.append("ood_input")
                else:
                    reasons = [reason for reason in reasons if reason != "ood_input"]
            for candidate in candidates:
                if self.detector is not None and (similarity is None or similarity < self.detector.threshold):
                    if "ood_input" not in candidate["refusal_reasons"]:
                        candidate["refusal_reasons"].append("ood_input")
            output = {
                "input_product": source_smiles,
                "reactants": top["smiles"] if valid else None,
                "candidates": candidates,
                "valid": valid,
                "self_included": bool(top["self_included"]) if top else False,
                "mean_token_logprob": top["mean_token_logprob"] if top else None,
                "input_max_train_similarity": similarity,
                "ood_input": (
                    bool(similarity is None or similarity < self.detector.threshold)
                    if self.detector is not None
                    else None
                ),
                "refused": bool(decision["refused"] or (top and top["self_included"])),
                "refusal_reasons": reasons,
                "conditions": top["conditions"] if top else None,
                "model_epoch": self.saved.get("epoch"),
                "run_id": self._run_manifest().get("run_id"),
                "beam_size": beam_size,
                "ood_threshold": self.detector.threshold if self.detector is not None else None,
                "min_token_logprob": self.policy.min_token_logprob if self.policy is not None else None,
                "target": {
                    "smiles": source_smiles,
                    "svg": molecule_svg(source_smiles),
                    "properties": molecule_properties(source_smiles),
                },
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        return output
