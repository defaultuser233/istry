import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

DEFAULT_BITS = 2048
DEFAULT_RADIUS = 2


class TanimotoOODDetector:
    def __init__(self, threshold=None, alpha=0.05, bits=DEFAULT_BITS, radius=DEFAULT_RADIUS):
        self.threshold = threshold
        self.alpha = alpha
        self.bits = bits
        self.radius = radius
        self.generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
        self.reference_fps = None
        self.reference_smiles = []

    def _fingerprint(self, smiles):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        return self.generator.GetFingerprintAsNumPy(molecule).astype(np.float32)

    @staticmethod
    def _similarity(left, right):
        intersection = left @ right.T
        union = left.sum(axis=1, keepdims=True) + right.sum(axis=1, keepdims=True).T - intersection
        return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)

    def fit(self, smiles_list, threshold=None):
        fps = []
        references = []
        for smiles in smiles_list:
            fp = self._fingerprint(smiles)
            if fp is None:
                continue
            fps.append(fp)
            references.append(smiles)
        if not fps:
            raise ValueError("OOD detector needs at least one valid reference SMILES")
        return self.fit_fingerprints(np.stack(fps), references, threshold=threshold)

    def fit_fingerprints(self, fps, smiles_list=None, threshold=None):
        fps = np.asarray(fps, dtype=np.float32)
        if fps.ndim != 2 or fps.shape[0] == 0:
            raise ValueError("OOD detector needs a non-empty 2D fingerprint matrix")
        self.reference_fps = fps
        if smiles_list is not None:
            self.reference_smiles = list(smiles_list)
        else:
            self.reference_smiles = [f"reference-{index}" for index in range(len(fps))]
        if threshold is not None:
            self.threshold = float(threshold)
        elif self.threshold is None:
            if len(fps) > 1:
                similarity = self._similarity(self.reference_fps, self.reference_fps)
                np.fill_diagonal(similarity, -1.0)
                nearest = similarity.max(axis=1)
                self.threshold = float(np.quantile(nearest, self.alpha))
            else:
                self.threshold = 1.0
        return self

    def score_fingerprint(self, fp):
        if self.reference_fps is None:
            raise RuntimeError("Detector is not fitted")
        fp = np.asarray(fp, dtype=np.float32)
        return float(self._similarity(fp[None, :], self.reference_fps)[0].max())

    def score(self, smiles):
        if self.reference_fps is None:
            raise RuntimeError("Detector is not fitted")
        fp = self._fingerprint(smiles)
        if fp is None:
            raise ValueError(f"Invalid SMILES for OOD scoring: {smiles!r}")
        return self.score_fingerprint(fp)

    def is_ood(self, smiles):
        return self.score(smiles) < self.threshold

    def evaluate(self, smiles_list):
        return [
            {"smiles": smiles, "max_train_similarity": self.score(smiles), "ood": self.is_ood(smiles)}
            for smiles in smiles_list
        ]

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.reference_fps is None:
            raise RuntimeError("Detector is not fitted")
        np.save(directory / "reference_fps.npy", self.reference_fps)
        (directory / "metadata.json").write_text(
            json.dumps(
                {
                    "threshold": self.threshold,
                    "alpha": self.alpha,
                    "bits": self.bits,
                    "radius": self.radius,
                    "reference_smiles": self.reference_smiles,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        detector = cls(
            threshold=metadata["threshold"], alpha=metadata["alpha"], bits=metadata["bits"], radius=metadata["radius"]
        )
        detector.reference_fps = np.load(directory / "reference_fps.npy")
        detector.reference_smiles = metadata["reference_smiles"]
        return detector
