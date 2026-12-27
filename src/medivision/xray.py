"""Bridge to the package xrayzoo. Its models are called "xrayzoo/<name>" here and download from xrayzoo's own repository."""
PREFIX = "xrayzoo/"


def _registry():
    from xrayzoo import ModelRegistry
    return ModelRegistry()


def models():
    """Names of the xrayzoo models that have weights; entries with a placeholder repository are left out."""
    r = _registry()
    return [PREFIX + n for n in r.list_models() if not r.get_hf_repo(n).startswith("your-hf-username")]


def info(name):
    r, n = _registry(), name[len(PREFIX):]
    c, d = r.get_model_config(n), r.get_model_dataset(n)
    return {"name": name, "dataset": d, "title": r.get_dataset(d)["name"], "task": r.get_dataset_task(d), "classes": r.get_dataset_labels(d),
            "architecture": c["architecture"], "file": c["model_filename"], "repo": c["hf_repo"],
            "preprocessing": r.get_model_preprocessing_config(n), "score": "see xrayzoo",
            "limits": "Runs through the package xrayzoo. medivision did not measure this entry."}


def load(name, device):
    """-> (model, classes)"""
    from xrayzoo import XRayPredictor
    p = XRayPredictor(name[len(PREFIX):], device=device, verbose=False)
    return p.get_model(), list(p.labels)


def features(model, x):
    return model.backbone(x).flatten(1)


def preprocess(image, config):
    from xrayzoo.preprocessing import preprocess_image
    return preprocess_image(image, config)[0]
