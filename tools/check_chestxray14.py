"""Mean AUC of a ChestX-ray14 model on 2,000 random images of NIH's official test list. Not in the package.

    python tools/check_chestxray14.py <model>
"""
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from medivision import Predictor

torch.set_num_threads(4)
name = sys.argv[1]
base = Path(json.loads((Path(__file__).parent / "sources.json").read_text(encoding="utf-8"))["datasets"]) / "CXR8/CXR8"
weights = Path(__file__).resolve().parent.parent / "weights"
files = {f.name: f for d in sorted((base / "images").glob("images_*/images")) for f in d.iterdir()}
with open(base / "Data_Entry_2017_v2020.csv", newline="", encoding="utf-8-sig") as f:
    rows = csv.reader(f)
    next(rows)
    finding = {r[0]: r[1].split("|") for r in rows if r}
test = np.random.default_rng(0).permutation(sorted((base / "test_list.txt").read_text().split()))[:2000]
p = Predictor(model_name=name, weights=weights / f"{name}.safetensors", device="cpu")
y = np.array([[c in finding[t] for c in p.classes] for t in test])
q = []
with ThreadPoolExecutor(4) as pool, torch.inference_mode():
    for i in range(0, len(test), 32):
        q.append(p.model(torch.stack(list(pool.map(lambda t: p.preprocess(files[t]), test[i:i + 32])))).sigmoid().numpy())
q = np.concatenate(q)
auc = {c: round(float(roc_auc_score(y[:, i], q[:, i])), 3) for i, c in enumerate(p.classes) if y[:, i].sum() >= 10}
r = dict(images=len(test), mean_auc=float(np.mean(list(auc.values()))), findings=len(auc), auc=auc, above_half=float((q >= 0.5).any(1).mean()))
(Path(__file__).parent / f"scores/{name}.nihtest.json").write_text(json.dumps(r))
print(name, r)
