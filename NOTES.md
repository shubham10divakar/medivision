# Working notes

Everything needed to continue this project in a new session. Users should read [README.md](README.md).
Paths, source checkpoints and private to-dos are in `LOCAL_NOTES.md`, which exists only on the training computer.

## State (2026-12-27)

- Version 0.1.0 is on [PyPI](https://pypi.org/project/medivision/), tested by installing it from there and predicting.
- Version **0.1.1** only adds links to the PyPI page; code and weights are those of 0.1.0. See "Pick up here".
- 11 models are in the public Hugging Face repo [sdmlai/medivision](https://huggingface.co/sdmlai/medivision), tag `v0.1.0`. No login needed.
- Models of the package [xrayzoo](https://pypi.org/project/xrayzoo/) also work, as `xrayzoo/<name>`.

## Pick up here: finish 0.1.1

Done: version raised, 16 tests passed, built, `twine check` passed, the wheel tried in a separate environment, release commit `ea6221a` pushed.

Open, in this order:

1. See whether 0.1.1 is on [PyPI](https://pypi.org/project/medivision/#history). If not, the owner uploads it from the package folder:
   `python -m twine upload dist/*`. `dist/` holds only the two 0.1.1 files. It is not in git; if it is gone, check out `ea6221a` and run
   `python -m build`.
2. Install 0.1.1 from PyPI in a new environment, run one prediction, and check that the page shows the GitHub and Hugging Face links.
3. Tag the release commit, not the newest one: `git tag -a v0.1.1 ea6221a -m "medivision 0.1.1, as released on PyPI"`, then
   `git push origin v0.1.1`.
4. Remove this section and update "State". Then go on with "Next".

Optional, on the GitHub website: publish a release page for each tag, and add the Hugging Face link under "About".

## Layout

| File | Purpose |
|---|---|
| `src/medivision/predictor.py` | `Predictor`, `list_datasets`, `list_available_models`, `model_info`; image preparation |
| `src/medivision/nets.py` | The networks: ResNet with and without SE, DenseNet121, timm backbones. New ones go into `ARCHITECTURES` |
| `src/medivision/registry.json` | Datasets, classes, models, preprocessing, scores, limits; the Hugging Face repo and its tag |
| `src/medivision/hub.py` | Download from Hugging Face |
| `src/medivision/xray.py` | Bridge to xrayzoo |
| `src/medivision/cli.py` | Commands `medivision models`, `info`, `predict` |
| `tests/` | Offline tests with random weights |
| `tools/export_weights.py` | Training checkpoints to `weights/*.safetensors` |
| `tools/evaluate.py`, `tools/check_chestxray14.py` | Measure scores through medivision itself, into `tools/scores/` |
| `tools/write_scores.py` | Scores and limits into the registry, `README.md` and `MODEL_CARD.md` |

Not in git: `weights/`, `dist/`, `tools/sources.json` (where the checkpoints and datasets are), `LOCAL_NOTES.md`.

## Decisions

- Weights are safetensors, so loading them runs no code. The registry pins a Hugging Face tag, so a released version always gets the same weights.
- Each model prepares images exactly as in its training. This differs between models (grey or colour, bilinear or bicubic, stretched or
  cropped, normalisation) and is stored in the registry.
- medivision keeps its own copies of X-ray weights and also calls xrayzoo. The duplicates are intended.
- xrayzoo models without published weights are hidden.
- Every score says what it was measured on. Scores that were only recorded in training say so.
- The table and limits in `README.md` and `MODEL_CARD.md` are generated. Change them in `tools/write_scores.py`.

## What was checked

- Six conversions (malaria ResNet50 and SwinV2, both COVID models, the ChestX-ray14 DenseNet121 and Swin-T) give exactly the same outputs as
  the original networks.
- `chestxray14_resnet50_v1` matches its saved validation predictions on 200 images (mean difference 0.0001, largest 0.007).
- The brain MRI scores equal those of the training runs. The blood cell score is 96.76 here and 96.69 in training; the cause was not
  looked into. RSNA was measured on its full test set but not compared with the original code.
- `xrayzoo/swin_tiny_chestxray14_v1` and `chestxray14_swin_tiny_v1` agree exactly on a test image.

Not checked: Linux, a computer without torch, Python versions other than 3.14, GPU.

## Known weaknesses

- **ChestX-ray14:** the three AUCs cannot be compared. The ResNet50's epoch was chosen on the images it is scored on; the split of the other two
  was not recorded.
- **COVID:** the scores were recorded in training, and the classes come from different image sources. The database appears to contain RSNA
  images: both models separate RSNA images with an AUC of 0.99, which is no independent evidence.
- **Malaria:** split by image, not by patient.
- All scores are on data from the same source as the training data. No model has had an external test.

## Develop

```bash
pip install -e . pytest
python -m pytest tests
```

## Add a model

1. Add the network to `nets.py` if it is new, and dataset, preprocessing and file name to `registry.json`.
2. Add the checkpoint to `tools/sources.json`, and a rule for its layer names to `RENAME` in `tools/export_weights.py` if needed. Run it.
3. Compare the outputs with the original network on real images. They should be equal.
4. Measure it with `tools/evaluate.py <model>`, describe score and limits in `tools/write_scores.py`, and run that.

## Release

1. Raise the version in `pyproject.toml` and `src/medivision/__init__.py`. PyPI never accepts the same version twice.
2. If weights or the model card changed: upload them (`MODEL_CARD.md` is `README.md` on Hugging Face), create a new tag there, and set
   `revision` in `registry.json` to it. Never move an old tag.
3. Run the tests. Empty `dist/`, then `python -m build` and `python -m twine check dist/*`.
4. `python -m twine upload dist/*`, with a PyPI token limited to this project.
5. Install from PyPI in a new environment and run one prediction.
6. Tag the released commit: `git tag -a v0.1.1 -m "medivision 0.1.1"`, then `git push origin v0.1.1`.

## Next

- Check the terms of every dataset for sharing trained weights, RSNA and COVID first.
- Test on Linux or Colab.
- Later: external tests, thresholds per finding for ChestX-ray14, Grad-CAM, batch export to CSV, skin and eye images.
