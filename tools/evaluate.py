"""Scores of the exported weights on the test images of their training runs, through medivision itself. Not in the package.

    python tools/evaluate.py <model>      -> tools/scores/<model>.scores.json
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from medivision import Predictor

torch.set_num_threads(4)
name = sys.argv[1]
src = json.loads((Path(__file__).parent / "sources.json").read_text(encoding="utf-8"))
weights = Path(__file__).resolve().parent.parent / "weights"
p = Predictor(model_name=name, weights=weights / f"{name}.safetensors", device="cpu")
data = p.info["dataset"]
if data in src["splits"]:
    s = json.loads(Path(src["splits"][data]).read_text())
    assert s["classes"] == p.classes
    paths, y = zip(*s["test"])
else:
    cache = Path(src["caches"]) / f"{data}_224"
    assert json.loads((cache / "meta.json").read_text())["classes"] == p.classes
    z = np.load(cache / "index.npz")
    test = z["split"] == 2
    paths, y = [Path(src["datasets"]) / q for q in z["paths"][test]], z["labels"][test]
y, probs = np.array(y), []
with ThreadPoolExecutor(3) as pool, torch.inference_mode():
    for i in range(0, len(paths), 32):
        x = torch.stack(list(pool.map(p.preprocess, paths[i:i + 32])))
        probs.append(p.model(x).softmax(-1).numpy())
        if i % 640 == 0:
            print(i, len(paths), flush=True)
q = np.concatenate(probs).astype(np.float64)
q /= q.sum(1, keepdims=True)
pred = q.argmax(1)
r = dict(images=len(y), accuracy=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"),
         balanced_accuracy=balanced_accuracy_score(y, pred),
         auc=roc_auc_score(y, q[:, 1]) if q.shape[1] == 2 else roc_auc_score(y, q, multi_class="ovr"))
(Path(__file__).parent / f"scores/{name}.scores.json").write_text(json.dumps(r))
print(name, r)
