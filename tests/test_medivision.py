"""Offline tests with random weights; no download."""
import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

import medivision
from medivision import Predictor, cli, list_available_models, list_datasets, model_info, xray
from medivision.nets import build


OWN = [n for n in list_available_models() if not n.startswith("xrayzoo/")]


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    out = {}
    for name in OWN:
        m = model_info(name)
        torch.manual_seed(0)
        out[name] = str(tmp_path_factory.mktemp("w") / m["file"])
        save_file(build(m["architecture"], len(m["classes"])).state_dict(), out[name])
    return out


def test_registry():
    for d in list_datasets():
        assert model_info(medivision.predictor.REGISTRY["datasets"][d]["default_model"])["dataset"] == d
    for n in OWN:
        m = model_info(n)
        assert m["file"] == f"{n}.safetensors" and m["score"] != "TODO" and m["limits"] != "TODO"


@pytest.mark.parametrize("name", OWN)
def test_predict(name, weights):
    p = Predictor(model_name=name, weights=weights[name], device="cpu")
    image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (300, 260, 3), dtype=np.uint8))
    r = p.predict(image)
    scores = [q["score"] for q in r["predictions"]]
    assert len(scores) == len(p.classes) and scores == sorted(scores, reverse=True)
    if p.multilabel:
        assert r["label"] is None
    else:
        assert r["label"] == r["predictions"][0]["label"] and abs(sum(scores) - 1) < 1e-4
    assert len(p.predict(image, top_k=2)["predictions"]) == 2
    f = p.extract_features([image, image])
    assert f.shape[0] == 2 and f.shape[1] in (512, 768, 1024, 2048)


def test_inputs(weights, tmp_path):
    p = Predictor("brain_mri", weights=weights["brain_mri_resnet50_se_v1"], device="cpu")
    a = np.random.default_rng(0).integers(0, 256, (224, 224), dtype=np.uint8)
    Image.fromarray(a).save(tmp_path / "a.png")
    x = p.preprocess(tmp_path / "a.png")
    assert torch.equal(x, p.preprocess(a)) and torch.equal(x, p.preprocess(Image.fromarray(a)))
    assert torch.allclose(x[0], torch.from_numpy(a).float() / 127.5 - 1, atol=1e-6)
    with pytest.raises(TypeError):
        p.preprocess(a.astype(np.float32))
    with pytest.raises(ValueError, match="8 bits"):
        p.preprocess(Image.fromarray(a.astype(np.uint16) * 200))


def test_wrong_names():
    for kw in ({}, {"dataset": "x"}, {"model_name": "x"}, {"dataset": "pbc", "model_name": "malaria_resnet50_v1"}):
        with pytest.raises(ValueError):
            Predictor(**kw)


def test_xrayzoo_bridge(monkeypatch):
    from xrayzoo.model_loader import build_model
    names = [n for n in list_available_models() if n.startswith("xrayzoo/")]
    assert "xrayzoo/swin_tiny_chestxray14_v1" in names and names[0] in list_available_models("chestxray14")
    monkeypatch.setattr(xray, "load", lambda n, d: (build_model(model_info(n)["architecture"], 14).eval(), model_info(n)["classes"]))
    p = Predictor(model_name="xrayzoo/swin_tiny_chestxray14_v1", device="cpu")
    image = np.random.default_rng(0).integers(0, 256, (300, 260), dtype=np.uint8)
    r = p.predict(image, top_k=3)
    assert r["label"] is None and len(r["predictions"]) == 3 and p.extract_features([image]).shape == (1, 768)


def test_cli(capsys):
    assert cli.main(["models"]) == 0 and "brain_mri_resnet50_se_v1" in capsys.readouterr().out
    assert cli.main(["info", "nothing"]) == 1
