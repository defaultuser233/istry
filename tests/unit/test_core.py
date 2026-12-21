import csv
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from rdkit import Chem

from chem_ai.ingestion.base import DatasetConnector
from chem_ai.ingestion.ord_connector import OrdsConnector

from chem_ai.chemistry.smiles import canonical
from chem_ai.datasets.ord import SPLITS, split_for
from chem_ai.datasets.strict_splits import DisjointSet, product_scaffold
from chem_ai.discovery.active_learning import (
    diversity_sampling,
    expected_improvement_sampling,
    query_by_committee,
    uncertainty_sampling,
)
from chem_ai.discovery.baseline import check_constraints
from chem_ai.discovery.review import read_queue, update_review
from chem_ai.discovery.schema import CandidateRecord
from chem_ai.evaluation.framework import (
    PredictionRecord,
    binary_metrics,
    bootstrap_ci,
    create_report,
    dataset_version,
    interval_metrics,
    rate_metrics,
    regression_metrics,
    save_report,
)
from chem_ai.evaluation.calibration import (
    apply_interval_scale,
    calibrate_interval_scale,
    expected_calibration_error,
    platt_calibrate,
)
from chem_ai.evaluation.confidence import RefusalPolicy, calibrate_policy, candidate_confidence
from chem_ai.evaluation.constraints import (
    annotate_condition_candidates,
    check_condition_prediction,
    check_yield_prediction,
    summarize_constraint_checks,
)
from chem_ai.evaluation.ood import TanimotoOODDetector
from chem_ai.evaluation.product_diagnostics import (
    analyze_report,
    canonical_without_stereo,
    classify_prediction,
    has_stereochemistry,
)
from chem_ai.models.foundation import SharedChemistryModel, graph_batch
from chem_ai.models.product import BOS, EOS, PAD, Vocabulary
from chem_ai.training.foundation_real import (
    build_model,
    condition_loss,
    encode_smiles,
    make_features,
    product_loss,
    vocabulary_for,
    yield_loss,
)


def test_canonical_smiles_order_and_invalid():
    assert canonical("O.CCBr") == canonical("CCBr.O")
    assert canonical("C[C@H](O)Cl") != canonical("C[C@@H](O)Cl")
    assert canonical("C1=CC=CC=C1") == "c1ccccc1"
    assert canonical("not-a-smiles") is None
    assert canonical("") is None


def test_split_for_is_deterministic_and_balanced_partitions():
    values = [split_for(f"patent:bulk-{i}", 42) for i in range(500)]
    assert set(values) <= set(SPLITS)
    assert set(values) == set(SPLITS)
    assert values == [split_for(f"patent:bulk-{i}", 42) for i in range(500)]


def test_strict_split_helpers():
    disjoint = DisjointSet()
    disjoint.union("a", "b")
    disjoint.union("b", "c")
    assert disjoint.find("a") == disjoint.find("c")
    assert disjoint.find("d") == "d"
    assert product_scaffold("Cc1ccccc1") == product_scaffold("CCc1ccccc1")
    assert product_scaffold("CCO").startswith("acyclic:")


def test_constraint_check():
    product = Chem.MolFromSmiles("CCO")
    inputs = [Chem.MolFromSmiles("CCBr"), Chem.MolFromSmiles("O")]
    passed, details = check_constraints(product, inputs)
    assert passed and details["heavy_atoms"] == 3
    passed, details = check_constraints(product, [Chem.MolFromSmiles("CCBr")])
    assert not passed and details["new_elements"] == ["O"]
    passed, details = check_constraints(Chem.MolFromSmiles("CCBr"), [Chem.MolFromSmiles("CCBr")])
    assert not passed and details["same_as_input"]


def test_vocabulary_roundtrip():
    vocab = Vocabulary.build([{"input": "CCO", "product": "CC=O"}])
    ids = vocab.encode("CCO")
    assert vocab.decode(ids) == "CCO"
    assert vocab.decode([1, 3, 2]) == ""


def make_shared_model():
    vocab = Vocabulary(tuple(["<pad>", "<bos>", "<eos>", "<unk>", "C", "O", "N", "c", "1", "(", ")", "="]))
    model = SharedChemistryModel(
        vocab_size=len(vocab.tokens),
        d_model=32,
        layers=1,
        heads=2,
        max_length=32,
        max_target=16,
        condition_labels=4,
        condition_numeric=2,
    )
    graph = graph_batch(["CCO", "c1ccccc1"])
    batch = {
        "smiles_ids": torch.tensor([[1, 4, 4, 5, 2], [1, 4, 5, 2, 0]]),
        "smiles_mask": torch.tensor([[True, True, True, True, True], [True, True, True, True, False]]),
        "graph": graph,
        "condition_continuous": torch.randn(2, 8),
        "condition_categorical": torch.randint(0, 16, (2, 3)),
    }
    return model, batch


def test_shared_model_all_four_heads_and_checkpoint_roundtrip(tmp_path):
    model, batch = make_shared_model()
    memory = model.encode(batch)
    assert memory.shape == (2, 32)
    product = model(batch, "product", target_ids=torch.tensor([[1, 4, 5, 2], [1, 5, 4, 2]]))
    assert product.shape == (2, 4, 12)
    condition = model(batch, "condition")
    assert condition["label_logits"].shape == (2, 4)
    assert condition["numeric_mean"].shape == (2, 2)
    yield_output = model(batch, "yield")
    assert yield_output["point"].shape == (2,)
    assert yield_output["quantiles"].shape == (2, 3)
    assert model(batch, "discovery")["scores"].shape == (2, 3)
    path = tmp_path / "shared.pt"
    config = {
        "vocab_size": 12,
        "d_model": 32,
        "layers": 1,
        "heads": 2,
        "max_length": 32,
        "max_target": 16,
        "condition_labels": 4,
        "condition_numeric": 2,
    }
    torch.save({"weights": model.state_dict(), "config": config}, path)
    reloaded = SharedChemistryModel(**config)
    reloaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["weights"])
    model.eval()
    reloaded.eval()
    with torch.inference_mode():
        assert torch.allclose(model.encode(batch), reloaded.encode(batch), atol=1e-6)


def test_shared_encoder_real_task_losses_are_finite_and_trainable():
    from types import SimpleNamespace

    vocab = vocabulary_for(["CCBr.O", "CCO", "CC=O"])
    truncated = encode_smiles(vocab, "CCBr.OCCO", 6)
    assert len(truncated) == 6 and truncated[0] == BOS and truncated[-1] == EOS
    args = SimpleNamespace(d_model=32, layers=1, heads=2, max_length=16, max_target=16)
    model, _ = build_model(args, vocab, condition_labels_count=3)
    features = make_features(
        [encode_smiles(vocab, "CCBr.O", 16), encode_smiles(vocab, "CCO", 16)],
        ["CCBr.O", "CCO"],
    )
    targets = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(vocab.encode(smiles)) for smiles in ("CCO", "CC=O")],
        batch_first=True,
        padding_value=PAD,
    )
    product = product_loss(model, features, targets)
    condition = condition_loss(
        model,
        features,
        {
            "labels": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            "numeric": torch.tensor([[0.1, 0.0], [-0.2, 0.3]]),
            "numeric_mask": torch.tensor([[True, False], [True, True]]),
        },
    )
    yields = yield_loss(model, features, torch.tensor([40.0, 80.0]))
    assert torch.isfinite(product) and torch.isfinite(condition) and torch.isfinite(yields)
    (product + condition + yields).backward()
    assert model.encoder.smiles.embedding.weight.grad is not None


def test_evaluation_metrics_and_report(tmp_path):
    metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.5, 2.5])
    assert metrics["count"] == 3
    assert metrics["mae"] == pytest.approx(1 / 3)
    assert metrics["spearman"] > 0.8
    interval = interval_metrics([1, 2, 3], [0, 1, 2], [1.5, 2.5, 4])
    assert interval["coverage"] == 1.0
    assert interval["mean_width"] == pytest.approx(5 / 3)
    binary = binary_metrics([True, False, True], [0.9, 0.1, 0.6])
    assert binary["accuracy"] == 1.0
    record = PredictionRecord(
        task="yield", input={"smiles": "CCO"}, candidates=[{"value": 50.0}], model_version="m1", dataset_version="d1"
    )
    report = create_report(
        "test-report", "yield", "m1", "d1", "test", {"summary": metrics}, predictions=[record.as_dict()]
    )
    assert report["report_version"] == "evaluation-v1"
    path = save_report(tmp_path, report)
    assert path.exists() and "report_version" in path.read_text(encoding="utf-8")
    named = save_report(tmp_path, report, filename="report_test.json")
    assert named.name == "report_test.json"
    interval = bootstrap_ci(regression_metrics, [1.0, 2.0, 3.0, 4.0], [1.1, 1.9, 3.2, 3.8], n_boot=50)
    assert interval["point"]["mae"] < 0.2 and interval["intervals"]["mae"][0] >= 0
    rates = bootstrap_ci(rate_metrics, [True, False, True, True], n_boot=50)
    assert rates["point"]["rate"] == pytest.approx(0.75)
    assert (
        dataset_version({"revision": "abc", "splits": {"test": {"sha256": "1234567890abcdef"}}}, "test")
        == "abc:test:1234567890ab"
    )
    assert PredictionRecord(task="yield", input={}).as_dict()["metadata"] == {}


def test_dataset_connector_interface_and_ord_connector(tmp_path):
    assert inspect.isabstract(DatasetConnector)
    manifest = Path("metadata/ord-data-5274485bd65df23794517aef6a3f6e0ac982a8ce.json")
    log_path = tmp_path / "ingestion.jsonl"
    connector = OrdsConnector(manifest, tmp_path / "raw", log_path=log_path)
    assert connector.manifest()["file_count"] == 94
    with patch("chem_ai.ingestion.ord_connector.verify", return_value=True):
        summary = connector.verify()
    assert summary["verified"] == 94 and summary["failed"] == 0
    with patch("chem_ai.ingestion.ord_connector.download_all", return_value={"downloaded": 2, "already_verified": 92}):
        result = connector.download()
    assert result["downloaded"] == 2 and result["skipped"] == 92 and result["failed"] == 0
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [line["event"] for line in lines] == ["verify", "download"]


def test_tanimoto_ood_detector(tmp_path):
    detector = TanimotoOODDetector(threshold=0.5).fit(["CCO", "CCN", "CCCl"])
    assert detector.score("CCO") == pytest.approx(1.0)
    assert not detector.is_ood("CCO")
    assert detector.is_ood("c1ccccc1")
    detector.save(tmp_path)
    loaded = TanimotoOODDetector.load(tmp_path)
    assert loaded.threshold == 0.5
    assert loaded.is_ood("c1ccccc1")
    with pytest.raises(ValueError):
        detector.score("not-a-smiles")


def test_refusal_policy_and_low_confidence_review(tmp_path):
    policy = calibrate_policy([-0.2, -0.4, -0.6, -1.0], [True, True, True, False], 0.3, coverage=0.75)
    assert policy.ood_threshold == 0.3
    assert policy.decide(True, 0.8, -0.3)["refused"] is False
    refused = policy.decide(False, 0.1, -2.0)
    assert refused["refused"] and set(refused["reasons"]) == {
        "invalid_structure",
        "ood_input",
        "low_sequence_confidence",
    }
    policy.save(tmp_path / "policy.json")
    assert RefusalPolicy.load(tmp_path / "policy.json").min_token_logprob == pytest.approx(policy.min_token_logprob)
    confidence = candidate_confidence(0.1, 0.3, False)
    assert confidence["low_confidence"] and confidence["reasons"] == ["ood_input", "constraint_failed"]
    queue = tmp_path / "queue.csv"
    fields = [
        "query_index",
        "input",
        "candidate_product",
        "review_status",
        "experiment_status",
        "low_confidence",
        "refusal_reasons",
    ]
    with queue.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "query_index": "0",
                "input": "CCO",
                "candidate_product": "CC=O",
                "review_status": "pending",
                "experiment_status": "not_tested",
                "low_confidence": "True",
                "refusal_reasons": "ood_input",
            }
        )
    with pytest.raises(ValueError):
        update_review(queue, 0, "CC=O", "accept", "chemist-A", "looks reasonable")
    result = update_review(queue, 0, "CC=O", "accept", "chemist-A", "manual override", override_low_confidence=True)
    assert result["updated"] == 1


def test_product_diagnostics_categorizes_stereo_multi_and_failures():
    assert canonical_without_stereo("C[C@H](O)Cl") == canonical_without_stereo("C[C@@H](O)Cl")
    assert has_stereochemistry("C[C@H](O)Cl") and not has_stereochemistry("CCO")
    assert classify_prediction("C[C@H](O)Cl", "C[C@@H](O)Cl") == "stereochemistry_mismatch"
    assert classify_prediction("CC.O", "CCO") == "multi_component_prediction"
    assert classify_prediction("CCO", "CCC") == "wrong_connectivity"
    assert classify_prediction(None, "CCO") == "invalid_structure"
    report = {
        "predictions": [
            {
                "input": {"smiles": "C[C@H](O)Cl"},
                "candidates": [{"smiles": "C[C@@H](O)Cl"}],
                "metadata": {"truth": "C[C@H](O)Cl", "source_dataset": "test"},
            },
            {
                "input": {"smiles": "CCBr.O"},
                "candidates": [{"smiles": "CC.O"}],
                "metadata": {"truth": "CCO", "source_dataset": "test"},
            },
        ]
    }
    result = analyze_report(report, {"rejections": {"multiple_or_ambiguous_products": 5}})
    assert result["stereochemistry"]["stereo_subset"]["count"] == 1
    assert result["stereochemistry"]["stereo_subset"]["top1_exact"] == 0
    assert result["failure_categories"]["stereochemistry_mismatch"] == 1
    assert result["failure_categories"]["multi_component_prediction"] == 1
    assert result["multi_product"]["dataset_rejected_multiple_or_ambiguous_products"] == 5


def test_retro_candidate_metrics():
    from chem_ai.training.retro import candidate_metrics

    metrics = candidate_metrics("CCBr.O", "O.CCBr", "CCO")
    assert metrics["valid"] and metrics["exact"]
    assert metrics["fragment_recall"] == pytest.approx(1.0)
    assert not metrics["self_included"]
    partial = candidate_metrics("CCBr", "CCBr.O", "CCO")
    assert partial["valid"] and not partial["exact"]
    assert partial["fragment_recall"] == pytest.approx(0.5)
    assert partial["fragment_precision"] == pytest.approx(1.0)
    own = candidate_metrics("CCO.Cl", "CCO", "CCO")
    assert own["self_included"] and not own["exact"]
    invalid = candidate_metrics("not-a-smiles", "CCBr.O", "CCO")
    assert not invalid["valid"] and invalid["fragment_f1"] == 0.0


def test_retro_cli_attaches_conditions_per_candidate(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from chem_ai.models.product import ProductTransformer
    from chem_ai.training import condition_retro, retro

    vocab = Vocabulary.build([{"input": "CC(=O)O", "product": "CCO"}])
    config = {
        "size": len(vocab.tokens),
        "width": 8,
        "layers": 1,
        "heads": 2,
        "max_source": 32,
        "max_target": 16,
    }
    torch.manual_seed(0)
    model = ProductTransformer(**config)
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {"weights": model.state_dict(), "tokens": list(vocab.tokens), "config": config, "epoch": 1},
        checkpoint,
    )
    (tmp_path / "condition_model.joblib").write_bytes(b"fake")
    candidates = [
        {"smiles": "CCO", "raw": "CCO", "valid": True, "fragments": 1},
        {"smiles": "CC=O", "raw": "CC=O", "valid": True, "fragments": 1},
    ]
    monkeypatch.setattr(
        retro,
        "generate_candidates",
        lambda *args, **kwargs: (
            vocab.encode("CC(=O)O"),
            candidates,
            [vocab.encode("CCO"), vocab.encode("CC=O")],
        ),
    )
    monkeypatch.setattr(retro, "sequence_mean_logprob", lambda *args, **kwargs: -0.1)
    monkeypatch.setattr(condition_retro, "load_condition_bundle", lambda path: {"fake": True})
    monkeypatch.setattr(
        condition_retro,
        "predict_conditions",
        lambda bundle, product, reactants, top_k=3: {
            "solvents": [{"smiles": reactants, "probability": 0.7}],
            "reagents_catalysts": [],
            "temperature_c": 25.0,
            "time_hours": 2.0,
            "note": "fake",
        },
    )
    args = SimpleNamespace(
        checkpoint=checkpoint,
        device="cpu",
        input="CC(=O)O",
        beam_size=2,
        ood_detector=None,
        refusal_policy=None,
        condition_model=None,
    )
    retro.predict(args)
    output = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert [candidate["smiles"] for candidate in output["candidates"]] == ["CCO", "CC=O"]
    assert output["candidates"][0]["conditions"]["solvents"][0]["smiles"] == "CCO"
    assert output["candidates"][1]["conditions"]["solvents"][0]["smiles"] == "CC=O"
    assert output["conditions"] == output["candidates"][0]["conditions"]


def test_temporal_split_groups_by_release_year(tmp_path):
    from chem_ai.datasets.temporal_split import build_temporal_split

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    rows_by_year = {2010: 8, 2014: 5, 2015: 5, 2016: 2}
    rows = []
    for year, count in rows_by_year.items():
        for index in range(count):
            rows.append(
                {
                    "input": "CCO",
                    "product": "CC=O",
                    "group_id": f"patent:US{year}{index}",
                    "source_groups": [f"patent:US{year}{index}"],
                    "source_records": [{"source": {"dataset_name": f"uspto-grants-{year}"}}],
                }
            )
    # a group spanning two years must stay together using its earliest year
    rows.append(
        {
            "input": "CCN",
            "product": "CC=O",
            "group_id": "patent:USspan",
            "source_groups": ["patent:USspan"],
            "source_records": [{"source": {"dataset_name": "uspto-grants-2010"}}],
        }
    )
    rows.append(
        {
            "input": "CCN",
            "product": "CC=O",
            "group_id": "patent:USspan",
            "source_groups": ["patent:USspan"],
            "source_records": [{"source": {"dataset_name": "uspto-grants-2016"}}],
        }
    )
    for split in SPLITS:
        (input_dir / f"{split}.jsonl").write_text("", encoding="utf-8")
    with (input_dir / "train.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    (input_dir / "manifest.json").write_text(
        json.dumps(
            {
                "revision": "abc",
                "normalization": "v3",
                "splits": {split: {"count": len(rows) if split == "train" else 0} for split in SPLITS},
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "temporal"
    manifest = build_temporal_split(input_dir, output_dir, 0.2, 0.2)
    assert manifest["temporal_policy"]["test_years"] == [2015, 2016]
    assert manifest["temporal_policy"]["validation_years"] == [2014]
    assert manifest["source_group_leakage"] == 0
    assert manifest["output_records"] == len(rows)
    assert manifest["splits"]["test"]["count"] == 7
    assert manifest["splits"]["validation"]["count"] == 5
    assert manifest["splits"]["train"]["count"] == 10
    train_rows = [json.loads(line) for line in (output_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {row["temporal_split_year"] for row in train_rows} == {2010}


def test_constraint_checks_and_candidate_filtering():
    assert check_yield_prediction(50.0, 30.0, 70.0)["valid"]
    bad = check_yield_prediction(120.0, 80.0, 60.0)
    assert not bad["valid"] and "prediction_out_of_range" in bad["violations"]
    assert "interval_inverted" in bad["violations"]
    ok = check_condition_prediction(
        solvents=["CCO"],
        catalysts=["O"],
        temperature=25.0,
        time_hours=2.0,
        allowed_labels={"solvents": ["CCO"], "catalysts_or_reagents": ["O"]},
    )
    assert ok["valid"]
    bad_condition = check_condition_prediction(
        solvents=["invalid"],
        temperature=500.0,
        time_hours=-1.0,
        allowed_labels={"solvents": ["CCO"]},
    )
    assert {"unknown_solvent_label", "temperature_out_of_range", "time_out_of_range"} <= set(
        bad_condition["violations"]
    )
    candidates = [
        {"type": "solvent", "label": "CCO", "probability": 0.9},
        {"type": "solvent", "label": "CCN", "probability": 0.2},
        {"type": "numeric", "temperature": 80.0, "time_hours": 4.0},
    ]
    annotated = annotate_condition_candidates(
        candidates,
        {
            "allowed_solvents": ["CCO"],
            "max_temperature": 50.0,
            "min_probability": 0.5,
        },
    )
    assert annotated[0]["constraint_satisfied"]
    assert not annotated[1]["constraint_satisfied"]
    assert not annotated[2]["constraint_satisfied"]
    summary = summarize_constraint_checks([{"valid": True, "violations": []}, {"valid": False, "violations": ["x"]}])
    assert summary["checked"] == 2 and summary["violations"] == 1 and summary["violation_counts"] == {"x": 1}


def test_calibration_helpers():
    truth = np.array([0.0, 1.0, 2.0, 3.0])
    point = np.array([0.5, 1.0, 2.5, 3.0])
    lower = np.array([0.0, 0.5, 2.0, 2.5])
    upper = np.array([1.0, 1.5, 3.0, 3.5])
    calibration = calibrate_interval_scale(truth, point, lower, upper, target_coverage=0.75)
    assert calibration["scale"] >= 1.0
    cal_lower, cal_upper = apply_interval_scale(point, lower, upper, calibration["scale"], 0.0, 100.0)
    assert np.all(cal_lower <= cal_upper) and np.all(cal_lower >= 0)
    ece = expected_calibration_error([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0])
    assert ece["ece"] == pytest.approx(0.1)
    calibrated = platt_calibrate(
        np.array([[0.1], [0.2], [0.8], [0.9]]),
        np.array([[0], [0], [1], [1]]),
        np.array([[0.05], [0.95]]),
    )
    assert calibrated.shape == (2, 1) and 0 <= calibrated.min() and calibrated.max() <= 1


def test_active_learning_strategies():
    probabilities = np.array([[0.5, 0.5], [1.0, 0.0], [0.8, 0.2]])
    assert uncertainty_sampling(probabilities, 1) == [0]
    committee = np.array([[0.1, 0.2, 0.9], [0.2, 0.8, 0.85], [0.1, 0.7, 0.88]])
    assert query_by_committee(committee, 1) == [1]
    scores = expected_improvement_sampling([0.0, 1.0], [0.1, 0.1], 1, best=0.5)
    assert scores == [1]
    features = np.array([[0.0, 0.0], [0.1, 0.0], [10.0, 10.0]])
    assert diversity_sampling(features, 2, metric="euclidean") == [0, 2]
    with pytest.raises(ValueError):
        uncertainty_sampling([0.5], 1)


def test_candidate_record_separates_status_fields():
    record = CandidateRecord(
        query_index=0,
        input="CCO",
        candidate_product="CC=O",
        generator="product_transformer_beam",
        generation_status="model_generated",
        valid=True,
        constraint_passed=True,
        known_reaction_match=False,
        nearest_neighbor_similarity=0.2,
        max_train_product_tanimoto=0.3,
        novelty_score=0.7,
    )
    payload = record.as_dict()
    assert payload["review_status"] == "pending"
    assert payload["experiment_status"] == "not_tested"
    assert payload["generation_status"] == "model_generated"


def test_review_queue_update_and_experiment_export(tmp_path):
    queue = tmp_path / "review_queue.csv"
    fieldnames = ["query_index", "input", "candidate_product", "review_status", "experiment_status"]
    rows = [
        {
            "query_index": "0",
            "input": "CCO",
            "candidate_product": "CC=O",
            "review_status": "pending",
            "experiment_status": "not_tested",
        },
        {
            "query_index": "0",
            "input": "CCO",
            "candidate_product": "CCC=O",
            "review_status": "pending",
            "experiment_status": "not_tested",
        },
    ]
    with queue.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    experiment = tmp_path / "experiment_queue.csv"
    result = update_review(queue, 0, "CC=O", "accept", "chemist-A", "reasonable candidate", experiment_queue=experiment)
    assert result["updated"] == 1 and result["queued_for_experiment"] == 1
    assert experiment.exists()
    updated, fields = read_queue(queue)
    accepted = [row for row in updated if row["candidate_product"] == "CC=O"][0]
    assert accepted["review_status"] == "accepted"
    assert accepted["experiment_status"] == "queued_for_experiment"
    assert accepted["reviewer"] == "chemist-A" and accepted["reviewed_at_utc"]
    assert "reviewer" in fields
    with pytest.raises(ValueError):
        update_review(queue, 1, "missing", "accept", "chemist-A", "x")


def test_retro_condition_prediction_returns_ranked_conditions():
    import numpy as np

    from chem_ai.training.condition_retro import predict_conditions

    class FakeClassifier:
        def __init__(self, probability):
            self.probability = probability

        def predict_proba(self, matrix):
            return np.asarray([[1 - self.probability, self.probability]] * matrix.shape[0])

    class FakeRegressor:
        def __init__(self, value):
            self.value = value

        def predict(self, matrix):
            return np.asarray([self.value] * matrix.shape[0])

    bundle = {
        "feature": {"radius": 2, "n_bits": 64},
        "solvent_labels": ["CCO", "O"],
        "reagent_labels": ["CC(=O)Cl", "CCN(CC)CC"],
        "solvent_models": [FakeClassifier(0.1), FakeClassifier(0.8)],
        "reagent_models": [FakeClassifier(0.7), FakeClassifier(0.2)],
        "temperature": {"model": FakeRegressor(25.0), "mean": 0.0, "std": 1.0},
        "time_hours_log1p": {"model": FakeRegressor(1.0), "mean": 0.0, "std": 1.0},
        "temperature_range": [-50.0, 300.0],
        "time_hours_range": [0.0, 168.0],
    }
    result = predict_conditions(bundle, "CC(=O)Oc1ccccc1", "CC(=O)O.Oc1ccccc1", top_k=2)
    assert result["solvents"][0]["smiles"] == "O"
    assert result["reagents_catalysts"][0]["smiles"] == "CC(=O)Cl"
    assert result["temperature_c"] == 25.0
    assert result["time_hours"] > 0


def test_retrosynthesis_templates_cover_ester_and_amide_hydrolysis():
    from chem_ai.chemistry.retrosynthesis_templates import template_candidates

    esters = template_candidates("CC(=O)Oc1ccccc1")
    assert esters[0]["reactants"] == "CC(=O)O.Oc1ccccc1"
    assert esters[0]["rule"] == "ester_hydrolysis"
    amides = template_candidates("CC(=O)Nc1ccc(O)cc1")
    assert amides[0]["reactants"] == "CC(=O)O.Nc1ccc(O)cc1"
    assert template_candidates("O=C1CCCCCO1") == []
    assert template_candidates("not-a-smiles") == []


def test_chembl_molecule_dataset_builder(tmp_path):
    import gzip

    from chem_ai.datasets.molecules import build_molecule_dataset

    ord_dir = tmp_path / "ord"
    ord_dir.mkdir()
    (ord_dir / "validation.jsonl").write_text(
        json.dumps({"input": "CC", "product": "CCC"}) + "\n",
        encoding="utf-8",
    )
    chemreps = tmp_path / "chemreps.txt.gz"
    with gzip.open(chemreps, "wt", encoding="utf-8") as file:
        file.write("chembl_id\tcanonical_smiles\tstandard_inchi\tstandard_inchi_key\n")
        file.write("CHEMBL1\tCCO\tx\ty\n")
        file.write("CHEMBL2\tOCC\tx\ty\n")
        file.write("CHEMBL3\tnot-a-smiles\tx\ty\n")
        file.write("CHEMBL4\t" + "C" * 20 + "\tx\ty\n")
        file.write("CHEMBL5\tCC\tx\ty\n")
        file.write("CHEMBL6\tCCN\tx\ty\n")
    output = tmp_path / "molecules"
    manifest = build_molecule_dataset(
        chemreps,
        output,
        max_length=10,
        seed=42,
        exclude_dir=ord_dir,
    )
    assert manifest["unique_molecules"] == 2
    assert manifest["rejections"]["duplicate_smiles"] == 1
    assert manifest["rejections"]["invalid_smiles"] == 1
    assert manifest["rejections"]["over_length"] == 1
    assert manifest["rejections"]["excluded_eval_molecule"] == 1
    assert sum(manifest["splits"][split]["count"] for split in SPLITS) == 2


def test_uspto_lowe_parser_filters_and_normalizes():
    from chem_ai.datasets.uspto_lowe import parse_uspto_line

    line = "[CH3:1][C:2](=[O:3])[OH:4].[CH3:5][OH:6]>CCO>[CH3:1][C:2](=[O:3])[O:5][CH3:6]\tus0123456\t001\t2001\t\t\n"
    reason, row = parse_uspto_line(line, 2, "sample.rsmi", "uspto-grants", 128, 192, 4)
    assert reason is None
    assert row["input"] == "COC(C)=O"
    assert row["product"] == "CC(=O)O.CO"
    assert row["group_id"] == "patent:US0123456"
    assert row["source_records"][0]["patent"] == "US0123456"

    assert (
        parse_uspto_line("bad\tUS1\t001\t2001\t\t\n", 2, "x.rsmi", "d", 128, 192, 4)[0] == "malformed_reaction_smiles"
    )
    assert (
        parse_uspto_line(
            "CC(=O)O>CC(=O)O>CC(=O)O.Oc1ccccc1\tUS1\t001\t2001\t\t\n",
            2,
            "x.rsmi",
            "d",
            128,
            192,
            4,
        )[0]
        == "ambiguous_product"
    )
    assert (
        parse_uspto_line("O.O>N>CC(=O)Oc1ccccc1\tUS1\t001\t2001\t\t\n", 2, "x.rsmi", "d", 128, 192, 4)[0]
        == "no_organic_reactant"
    )
    assert (
        parse_uspto_line(
            "CCO.CCN.CCC.CCCC.CC>N>CC(=O)Oc1ccccc1\tUS1\t001\t2001\t\t\n",
            2,
            "x.rsmi",
            "d",
            128,
            192,
            4,
        )[0]
        == "too_many_reactants"
    )
    assert (
        parse_uspto_line("CCO>N>CCO\tUS1\t001\t2001\t\t\n", 2, "x.rsmi", "d", 128, 192, 4)[0] == "product_in_reactants"
    )
