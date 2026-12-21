import json
import threading
import urllib.error
import urllib.request

import pytest
import torch

from chem_ai.models.product import ProductTransformer, Vocabulary
from chem_ai.serving.retro_engine import RetroService, molecule_svg
from chem_ai.serving.webui import WebUIServer


class FakeService:
    default_beam_size = 5

    def __init__(self):
        self.calls = []

    def status(self):
        return {"ready": True, "task": "single-step-retrosynthesis", "device": "cpu"}

    def predict(self, smiles, beam_size=None):
        self.calls.append((smiles, beam_size))
        if smiles == "bad":
            raise ValueError("Invalid product SMILES")
        return {"input_product": smiles, "candidates": [], "refused": False}


@pytest.fixture
def web_server(tmp_path):
    web_dir = tmp_path / "web"
    vendor_dir = web_dir / "vendor" / "reactio"
    vendor_dir.mkdir(parents=True)
    (vendor_dir / "index.html").write_text(
        '<!doctype html><style>body{}</style><title>ok</title><aside class="info"></aside>',
        encoding="utf-8",
    )
    (web_dir / "retro_panel.js").write_text("console.log('ok');", encoding="utf-8")
    (web_dir / "retro_panel.css").write_text(".retro-pane{}", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    service = FakeService()
    server = WebUIServer(("127.0.0.1", 0), service, web_dir=web_dir)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", service
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def request_json(url, payload):
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def test_webui_serves_injected_reactio_page_and_status(web_server):
    base, _ = web_server
    with urllib.request.urlopen(base + "/", timeout=5) as response:
        html = response.read().decode("utf-8")
    assert response.status == 200
    assert "<title>ok</title>" in html
    assert html.index("</style>") < html.index("/static/retro_panel.css")
    assert "/static/retro_panel.js" in html
    with urllib.request.urlopen(base + "/static/retro_panel.js", timeout=5) as response:
        assert response.status == 200
        assert b"console.log('ok')" in response.read()
    with urllib.request.urlopen(base + "/api/status", timeout=5) as response:
        payload = json.loads(response.read().decode("utf-8"))
    assert payload["ready"] is True
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(base + "/static/%2e%2e/secret.txt", timeout=5)
    assert error.value.code == 404


def test_webui_renders_svg_and_validates_requests(web_server):
    base, service = web_server
    with urllib.request.urlopen(base + "/api/render?smiles=CCO&width=200&height=120", timeout=5) as response:
        svg = response.read().decode("utf-8")
    assert "<svg" in svg and "viewBox" in svg
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(base + "/api/render?smiles=not-a-smiles", timeout=5)
    assert error.value.code == 400

    status, payload = request_json(base + "/api/retrosynthesis", {"smiles": "CCO", "beam_size": 3})
    assert status == 200
    assert payload["input_product"] == "CCO"
    assert service.calls == [("CCO", 3)]

    status, payload = request_json(base + "/api/retrosynthesis", {"smiles": "bad", "beam_size": 3})
    assert status == 400
    assert "SMILES" in payload["error"]

    status, payload = request_json(base + "/api/retrosynthesis", {"smiles": " ", "beam_size": 3})
    assert status == 400
    status, payload = request_json(base + "/api/retrosynthesis", {"smiles": "CCO", "beam_size": True})
    assert status == 400


def build_tiny_service(tmp_path):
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
    service = RetroService(checkpoint=checkpoint, device="cpu", beam_size=1)
    service.load()
    return service, vocab


def test_retro_service_predicts_and_renders(tmp_path, monkeypatch):
    service, vocab = build_tiny_service(tmp_path)
    monkeypatch.setattr(service.model, "generate", lambda source: [vocab.encode("CCO")])
    result = service.predict("CC(=O)O", beam_size=1)
    assert result["input_product"] == "CC(=O)O"
    assert result["valid"] is True
    assert result["reactants"] == "CCO"
    assert result["refused"] is False
    assert result["self_included"] is False
    assert result["target"]["properties"]["formula"] == "C2H4O2"
    assert "<svg" in result["target"]["svg"]
    candidate = result["candidates"][0]
    assert candidate["rank"] == 1
    assert candidate["valid"] is True
    assert candidate["fragments"] == ["CCO"]
    assert candidate["svg"] and "<svg" in candidate["svg"]
    assert candidate["properties"]["formula"] == "C2H6O"
    assert result["beam_size"] == 1
    with pytest.raises(ValueError):
        service.predict("not-a-smiles")
    with pytest.raises(ValueError):
        service.predict("CC(=O)O", beam_size=11)


def test_retro_service_flags_self_included_product(tmp_path, monkeypatch):
    service, vocab = build_tiny_service(tmp_path)
    monkeypatch.setattr(service.model, "generate", lambda source: [vocab.encode("CC(=O)O")])
    result = service.predict("CC(=O)O", beam_size=1)
    assert result["valid"] is True
    assert result["self_included"] is True
    assert result["refused"] is True
    assert "input_product_in_reactants" in result["refusal_reasons"]
    assert "input_product_in_reactants" in result["candidates"][0]["refusal_reasons"]


def test_molecule_svg_handles_invalid_smiles():
    assert molecule_svg("not-a-smiles") is None
    svg = molecule_svg("c1ccccc1O", width=300, height=180)
    assert svg and "<svg" in svg


def test_retro_service_prepends_template_candidates(tmp_path, monkeypatch):
    vocab = Vocabulary.build([{"input": "CC(=O)Oc1ccccc1", "product": "CC(=O)OC(C)=O.Oc1ccccc1"}])
    config = {
        "size": len(vocab.tokens),
        "width": 8,
        "layers": 1,
        "heads": 2,
        "max_source": 64,
        "max_target": 64,
    }
    torch.manual_seed(0)
    model = ProductTransformer(**config)
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {"weights": model.state_dict(), "tokens": list(vocab.tokens), "config": config, "epoch": 1},
        checkpoint,
    )
    service = RetroService(checkpoint=checkpoint, device="cpu", beam_size=1)
    service.load()
    monkeypatch.setattr(service.model, "generate", lambda source: [vocab.encode("CC(=O)OC(C)=O.Oc1ccccc1")])
    result = service.predict("CC(=O)Oc1ccccc1", beam_size=1)
    assert result["reactants"] == "CC(=O)O.Oc1ccccc1"
    assert result["candidates"][0]["source"] == "template"
    assert result["candidates"][0]["rule"] == "ester_hydrolysis"
    assert result["candidates"][0]["rank"] == 1
    assert result["candidates"][1]["source"] == "model"
    assert result["conditions"] is None


def test_retro_service_attaches_conditions_per_candidate(tmp_path, monkeypatch):
    from chem_ai.training import condition_retro

    service, vocab = build_tiny_service(tmp_path)
    monkeypatch.setattr(
        service.model,
        "generate_beam",
        lambda source, beam_size, candidate_count: [vocab.encode("CCO"), vocab.encode("CC=O")],
    )
    service.condition_bundle = {"fake": True}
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
    result = service.predict("CC(=O)O", beam_size=2)
    assert len(result["candidates"]) == 2
    assert result["candidates"][0]["conditions"]["solvents"][0]["smiles"] == result["candidates"][0]["smiles"]
    assert result["candidates"][1]["conditions"]["solvents"][0]["smiles"] == result["candidates"][1]["smiles"]
    assert result["conditions"] == result["candidates"][0]["conditions"]
