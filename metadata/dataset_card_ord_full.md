# ORD full-corpus product-prediction dataset

## Version

This dataset is generated from the 94 Parquet files in the ORD data repository at GitHub revision `5274485bd65df23794517aef6a3f6e0ac982a8ce`. The Hugging Face catalog revision used to enumerate and cross-check paths is `6eab1584f228ef2a814c6a63569cb6c842cea2cb`. The raw corpus is covered by CC-BY-SA-4.0. The exact file sizes and SHA-256 values are recorded in `metadata/ord-data-5274485bd65df23794517aef6a3f6e0ac982a8ce.json`.

## Intended use

The derived JSONL splits are for research on single-step product prediction and later quality analysis. They preserve the source record IDs and provenance needed to trace a prediction back to the serialized ORD Reaction message.

## Transformation

The pipeline reads Parquet rows through `ord-schema`, parses recorded or generated reaction SMILES, canonicalizes readable structures with RDKit, preserves stereochemistry, keeps input agents in the model input, and selects one desired product when the source record identifies one. Records with multiple unresolved products, unreadable structures, product/input identity, or configured sequence lengths outside the model limit are rejected and counted.

Records are grouped by patent, DOI, publication URL, or source record. A canonical input appearing in multiple split groups is removed from all splits. Identical canonical input/product pairs are represented once in a split while retaining all source records. The resulting `train.jsonl`, `validation.jsonl`, `test.jsonl`, `manifest.json`, and `quality_report.json` are generated under `data/splits/ord-full-v1`. The full run contains 2,429,275 raw Reaction messages, 2,342,288 retained reaction messages, 186,506 cross-split input removals, and 560,417 duplicate input/product merges. The final splits contain 982,307 training, 60,863 validation, and 58,563 test records.

## Strict generalization splits

Additional split directories are derived from `ord-full-v1` and retain all 1,101,733 records:

- `data/splits/ord-full-source-v1`: connected components of ORD dataset IDs and source groups; train/validation/test = 1,100,882 / 678 / 173; `source_group_leakage = 0`. The test split is a single small source component, so sampling error is large.
- `data/splits/ord-full-scaffold-v1`: product Murcko scaffold grouping; train/validation/test = 905,130 / 89,848 / 106,755; `scaffold_leakage = 0`. The manifest records `source_group_leakage = 58418`; this split isolates scaffolds, not patents/DOIs.
- `data/splits/ord-full-temporal-v1`: source groups assigned by the earliest release year parsed from ORD dataset names; train/validation/test = 892,593 / 117,786 / 91,354; test years 2015–2016, validation years 2013–2014, undated groups kept in train; `source_group_leakage = 0`.

Quality rejection counts for the pipeline include 45,650 multiple/ambiguous-product records, 20,954 over-length, 14,807 unreadable, 4,894 product-already-in-input, 655 invalid-input, and 27 missing-product records. Field coverage on retained messages: conditions 80.25%, temperature 42.79%, reaction time 43.21%, yield 44.11%, pressure 4.67%, mapping present 94.91%, mapping valid 91.88%, conversion 0.13%.

## Retrosynthesis derivation

- `data/splits/ord-retro-v1`: role-aware reverse pairs (input = single canonical product SMILES, target = canonical sorted ORD REACTANT-role component SMILES) built from 6 USPTO grants Parquet files (2011–2016); 750,594 raw reactions scanned, 150,000 pairs sampled, 104,659 / 13,329 / 13,222 after deduplication and cross-split product cleaning; source group leakage 0 and product overlap across splits 0.
- `data/splits/ord-retro-v2`: curated organic reactants (contains carbon, heavy atoms >= 2, excludes inorganic ions/carbonates and common solvents/reagents, at most 4 components); 103,445 / 13,221 / 13,098 records; source group leakage 0.

## Retained fields

Each JSONL record contains `input`, `product`, `group_id`, `source_groups`, `source_records`, and `duplicate_source_count`. Each source record retains the ORD dataset ID, dataset name, original Parquet path, reaction ID, patent/DOI/publication provenance, and license. Conditions and outcomes retain normalized fields plus raw ORD condition data where available.

## Evaluation boundaries

The product-prediction split measures retrospective structure prediction on the selected ORD records. It does not establish experimental success, reaction discovery, or safe experimental procedure generation. The report must be interpreted together with source-level coverage, mapping quality, duplicate removal, and rejection counts.

## Known limitations

The current product baseline accepts a single product target. Multi-product records remain in the quality rejection counts for this task and are available in the raw ORD corpus. The grouping policy is conservative for records without patent, DOI, or publication URL. License review is required before redistributing derived data or model weights.
