import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from . import xray
from .hub import download
from .nets import build

REGISTRY = json.loads((Path(__file__).parent / "registry.json").read_text(encoding="utf-8"))
RESAMPLE = {"bilinear": Image.Resampling.BILINEAR, "bicubic": Image.Resampling.BICUBIC}


def list_datasets():
    return list(REGISTRY["datasets"])


def list_available_models(dataset=None):
    if dataset is not None and dataset not in REGISTRY["datasets"]:
        raise ValueError(f"unknown dataset {dataset!r}; available: {list_datasets()}")
    own = [n for n, m in REGISTRY["models"].items() if dataset in (None, m["dataset"])]
    return own + [n for n in xray.models() if dataset in (None, xray.info(n)["dataset"])]


def model_info(model_name):
    """Dataset, classes, preprocessing, measured scores and known limits of a model."""
    if model_name.startswith(xray.PREFIX) and model_name in xray.models():
        return xray.info(model_name)
    if model_name not in REGISTRY["models"]:
        raise ValueError(f"unknown model {model_name!r}; available: {list_available_models()}")
    m = REGISTRY["models"][model_name]
    d = REGISTRY["datasets"][m["dataset"]]
    return json.loads(json.dumps({"name": model_name, **{k: v for k, v in d.items() if k != "default_model"}, **m}))


class Predictor:
    """Predictor(dataset="brain_mri").predict("scan.png")

    dataset      uses the default model of that dataset; or choose one with model_name
    device       "cpu", "cuda", ...; the default is cuda if there is one
    weights      path of a local .safetensors file, instead of the download

    Names that start with "xrayzoo/" run through the package xrayzoo and its own weights; results have the same form.
    """

    def __init__(self, dataset=None, model_name=None, device=None, weights=None):
        if model_name is None:
            if dataset is None:
                raise ValueError(f"choose a dataset {list_datasets()} or a model_name {list_available_models()}")
            list_available_models(dataset)                  # checks the name
            model_name = REGISTRY["datasets"][dataset]["default_model"]
        self.info = model_info(model_name)
        if dataset not in (None, self.info["dataset"]):
            raise ValueError(f"{model_name} belongs to the dataset {self.info['dataset']!r}, not {dataset!r}")
        self.model_name, self.classes = model_name, self.info["classes"]
        self.multilabel = self.info["task"] == "multilabel"
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.external = model_name.startswith(xray.PREFIX)
        if self.external:
            if weights:
                raise ValueError("weights works only with medivision's own models")
            self.model, self.classes = xray.load(model_name, self.device)
            return
        path = weights or download(REGISTRY["repo"], self.info["file"], REGISTRY["revision"])
        self.model = build(self.info["architecture"], len(self.classes))
        self.model.load_state_dict(load_file(path))
        self.model.to(self.device).eval()

    def preprocess(self, image):
        """A path, a PIL image or a uint8 array (H, W) or (H, W, 3) -> (3, H, W), prepared as in training."""
        if isinstance(image, np.ndarray):
            if image.dtype != np.uint8:
                raise TypeError(f"arrays must be uint8 with values 0-255, not {image.dtype}")
            image = Image.fromarray(image)
        if not isinstance(image, Image.Image):
            with Image.open(image) as f:
                f.load()
                image = f
        if image.mode.startswith(("I", "F")):               # converting these to 8 bits would clip them without a warning
            raise ValueError(f"the image has mode {image.mode!r} (more than 8 bits). Convert it to 8 bits first")
        p = self.info["preprocessing"]
        if self.external:
            return xray.preprocess(image, p)
        image, size = image.convert(p["mode"]), p["size"]
        if "shorter_side" in p:                             # resize with the shape kept, then cut out the centre
            (w, h), s = image.size, p["shorter_side"]
            w, h = (s, int(s * h / w)) if w <= h else (int(s * w / h), s)
            left, top = round((w - size) / 2), round((h - size) / 2)
            image = image.resize((w, h), RESAMPLE[p["resize"]]).crop((left, top, left + size, top + size))
        else:
            image = image.resize((size, size), RESAMPLE[p["resize"]])
        x = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float() / 255
        return (x - torch.tensor(p["mean"]).view(3, 1, 1)) / torch.tensor(p["std"]).view(3, 1, 1)

    def _batch(self, images):
        return torch.stack([self.preprocess(i) for i in images]).to(self.device)

    @torch.inference_mode()
    def predict_proba(self, images):
        """List of images -> array (images, classes). Multi-label models give one independent score per finding."""
        z = self.model(self._batch(images)).float()
        return (z.sigmoid() if self.multilabel else z.softmax(-1)).cpu().numpy()

    def predict(self, image, top_k=None):
        """{"label", "confidence", "predictions"}, with predictions sorted by score. Multi-label models have no single
        label, so label and confidence are None there. The scores are not calibrated probabilities."""
        p = self.predict_proba([image])[0]
        ranked = [{"label": self.classes[i], "score": float(p[i])} for i in np.argsort(-p)[:top_k]]
        best = {"label": None, "score": None} if self.multilabel else ranked[0]
        return {"model": self.model_name, "label": best["label"], "confidence": best["score"], "predictions": ranked}

    @torch.inference_mode()
    def extract_features(self, images):
        """List of images -> array (images, features), the input of the classifier."""
        x = self._batch(images)
        return (xray.features(self.model, x) if self.external else self.model.features(x)).float().cpu().numpy()
