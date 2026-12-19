# Model Card — Reaction Condition Suggestions (condition-retro-v1)

## Version and provenance

- Run: `experiments/condition-retro-v1` (`condition_model.joblib`, `metrics.json`, `run.json`).
- Data: `data/splits/ord-retro-v3` condition variants (product SMILES + curated reactant SMILES → solvents / reagents / catalysts / temperature / time), ORD revision `5274485bd65df23794517aef6a3f6e0ac982a8ce`, CC-BY-SA-4.0.
- Sampling: reservoir sample 80,000 train / 8,000 validation / 8,000 test condition examples; source file totals 649,480 / 47,932 / 47,098.

## Model

- Features: Morgan fingerprints (radius 2, 1024 bits) of the target product and of the predicted reactants string, concatenated to 2,048 sparse bits.
- Solvents: top 15 canonical solvent SMILES by training frequency, each a one-vs-rest logistic regression.
- Reagents/catalysts: top 15 canonical REAGENT/CATALYST SMILES by training frequency, each a one-vs-rest logistic regression.
- Temperature (deg C): Ridge regression on standardized targets.
- Time (hours): Ridge regression on log1p(time hours), inverse-transformed and clipped.

## Metrics (test split, 8,000 examples)

| Task | Metric | Value |
|---|---|---:|
| Solvents | Top-3 hit | 0.687 |
| Solvents | micro-F1 | 0.229 |
| Reagents/catalysts | Top-3 hit | 0.846 |
| Reagents/catalysts | micro-F1 | 0.309 |
| Temperature | MAE / R² | 36.6 deg C / 0.316 |
| Time | MAE / R² | 7.23 h / -0.048 |

At serving time entries with predicted probability < 0.1 are omitted; temperature and time are always shown with a note.

## Limitations

- Condition labels are sparse and source-biased in ORD; the top reagent/catalyst vocabulary is dominated by metal-catalyzed coupling datasets (Pd, Cu, Ni, Fe complexes), so suggestions for esterification/amide chemistry can be missing or biased.
- Time regression has near-zero R²; treat time predictions as weak priors.
- Inputs are only product and predicted reactants; reaction type, scale, safety constraints, and lab equipment are not modeled.
- Suggestions are not experimentally verified and must be reviewed by a qualified chemist before any laboratory use.
