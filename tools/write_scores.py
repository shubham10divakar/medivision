"""Writes the measured scores and the limits into registry.json and the tables into README.md and MODEL_CARD.md. Not in the package."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REG = ROOT / "src/medivision/registry.json"


def measured(name):
    s = json.loads((ROOT / f"tools/scores/{name}.scores.json").read_text())
    return f"test accuracy {100 * s['accuracy']:.1f}, macro-F1 {100 * s['macro_f1']:.1f} ({s['images']:,} images)"


def nih(name):
    s = json.loads((ROOT / f"tools/scores/{name}.nihtest.json").read_text())
    return f"mean AUC {s['mean_auc']:.3f} (2,000 images of NIH's test list; may overlap with training)"


CXR = ("The labels were extracted from reports by software and contain errors. Rare findings seldom reach 0.5, so rank images by "
       "score or choose a threshold per finding on your own data.")
COVID = ("The score was recorded during training and has not been measured again. The images of each class come from different sources, so "
         "the model may recognise the source and not the disease. The database contains images from the RSNA challenge, so RSNA is no "
         "independent test for it.")
MALARIA = "Expects one cropped cell, not a whole smear. The split is by image, so cells of one patient are in training and in test."
VALUES = {
    "brain_mri_resnet50_se_v1": (measured, "Expects single 2D slices. Tells three tumour types and no tumour apart; other diseases are unknown to it."),
    "brain_mri_resnet50_v1": (measured, "The same network without SE, for comparison. Expects single 2D slices."),
    "pbc_resnet18_se_v1": (measured, "Expects one centred cell per image. Trained on a quarter of the training images, for 15 epochs. All images are from one "
                                     "hospital and one analyser."),
    "malaria_resnet50_v1": (measured, MALARIA),
    "malaria_swinv2_tiny_v1": (lambda n: "test accuracy 95.6, macro-F1 95.6 (4,134 images)", MALARIA + " Only the classifier was trained; the backbone "
                               "is frozen ImageNet weights."),
    "rsna_densenet121_v1": (measured, "The hard class is 'No Lung Opacity - Not Normal'. An opacity is not proof of pneumonia."),
    "chestxray14_resnet50_v1": (lambda n: "validation mean AUC 0.838 (21,716 images, other patients)",
                                "The epoch was chosen on the same images, so the score is slightly optimistic. " + CXR),
    "chestxray14_densenet121_v1": (nih, "The training split was not recorded, so the score can include training images. " + CXR),
    "chestxray14_swin_tiny_v1": (nih, "The training split was not recorded, so the score can include training images. The same weights as "
                                      "xrayzoo/swin_tiny_chestxray14_v1. " + CXR),
    "covid_swin_base_v1": (lambda n: "validation accuracy 95.3, macro-F1 95.5 (recorded in training)", COVID),
    "covid_densenet121_v1": (lambda n: "validation accuracy 95.1, macro-F1 95.3 (recorded in training)", COVID),
}

reg = json.loads(REG.read_text(encoding="utf-8"))
assert set(VALUES) == set(reg["models"])
for n, (score, limits) in VALUES.items():
    reg["models"][n].update(score=score(n), limits=limits)
order = list(reg["datasets"])
reg["models"] = dict(sorted(reg["models"].items(), key=lambda kv: (order.index(kv[1]["dataset"]), kv[0] != reg["datasets"][kv[1]["dataset"]]["default_model"])))
REG.write_text(json.dumps(reg, indent=1) + "\n", encoding="utf-8")

rows = ["| Dataset | Model | Network | Score |", "|---|---|---|---|"]
for n, m in reg["models"].items():
    d = reg["datasets"][m["dataset"]]
    default = " (default)" if d["default_model"] == n else ""
    rows.append(f"| {d['title']}: `{m['dataset']}` | `{n}`{default} | `{m['architecture']}` | {m['score']} |")
classes = [f"- `{k}`: {', '.join(d['classes'])}" for k, d in reg["datasets"].items()]
blocks = {"table": rows, "classes": classes, "limits": [f"- `{n}`: {m['limits']}" for n, m in reg["models"].items()]}
for f in ("README.md", "MODEL_CARD.md"):
    s = (ROOT / f).read_text(encoding="utf-8")
    for k, lines in blocks.items():
        a, b = f"<!-- {k} -->", f"<!-- /{k} -->"
        head, rest = s.split(a)
        s = head + a + "\n" + "\n".join(lines) + "\n" + b + rest.split(b)[1]
    (ROOT / f).write_text(s, encoding="utf-8")
print("\n".join(rows))
