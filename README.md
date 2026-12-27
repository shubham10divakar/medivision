# MediVision

Pretrained PyTorch models for medical images, behind one small API: brain MRI, blood cells, malaria and chest X-rays.

- **Weights on Hugging Face:** https://huggingface.co/sdmlai/medivision
- **Package on PyPI:** https://pypi.org/project/medivision/

> **For research only.** These models are not medical devices, have not been validated in a clinic, and must not be used for
> diagnosis or treatment. Their scores are not calibrated probabilities.

```bash
pip install medivision
```

The first use of a model downloads its weights (28 to 347 MB) from [Hugging Face](https://huggingface.co/sdmlai/medivision); later uses
read the local cache. No login is needed.

## Use

```python
from medivision import Predictor, list_available_models, list_datasets, model_info

p = Predictor(dataset="brain_mri")                  # the default model of that dataset
r = p.predict("scan.png", top_k=3)                  # a path, a PIL image or a uint8 array
r["label"], r["confidence"], r["predictions"]

p = Predictor(model_name="malaria_resnet50_v1", device="cpu")
p.predict_proba(["a.png", "b.png"])                 # array (images, classes)
p.extract_features(["a.png", "b.png"])              # array (images, features), for your own classifier
p.model                                             # the PyTorch module, for fine-tuning

list_datasets(), list_available_models("brain_mri"), model_info("malaria_resnet50_v1")
```

```bash
medivision models
medivision info brain_mri_resnet50_se_v1
medivision predict scan.png --dataset brain_mri --top-k 3
```

`chestxray14` is multi-label: one image can have several findings, so every finding gets a score of its own and `label` is `None`.

## XRayZoo

[XRayZoo](https://pypi.org/project/xrayzoo/) is installed with MediVision. Its models work through the same class, with results in the same
form; put `xrayzoo/` before the name:

```python
Predictor(model_name="xrayzoo/swin_tiny_chestxray14_v1").predict("xray.png")
```

These use XRayZoo's own code and weights. Only XRayZoo models that have published weights are listed. MediVision also hosts X-ray models
of its own, in the table below.

## Models

<!-- table -->
| Dataset | Model | Network | Score |
|---|---|---|---|
| Brain tumour MRI slices: `brain_mri` | `brain_mri_resnet50_se_v1` (default) | `resnet50_se` | test accuracy 98.8, macro-F1 98.8 (1,811 images) |
| Brain tumour MRI slices: `brain_mri` | `brain_mri_resnet50_v1` | `resnet50` | test accuracy 98.2, macro-F1 98.1 (1,811 images) |
| Peripheral blood cells: `pbc` | `pbc_resnet18_se_v1` (default) | `resnet18_se` | test accuracy 96.8, macro-F1 96.6 (2,565 images) |
| Malaria, single red blood cells: `malaria` | `malaria_resnet50_v1` (default) | `resnet50` | test accuracy 96.7, macro-F1 96.7 (4,134 images) |
| Malaria, single red blood cells: `malaria` | `malaria_swinv2_tiny_v1` | `swinv2_tiny_mlp` | test accuracy 95.6, macro-F1 95.6 (4,134 images) |
| Chest X-ray, lung opacity (RSNA 2018): `rsna_pneumonia` | `rsna_densenet121_v1` (default) | `densenet121` | test accuracy 72.4, macro-F1 71.4 (4,003 images) |
| Chest X-ray, 14 findings (NIH): `chestxray14` | `chestxray14_resnet50_v1` (default) | `resnet50` | validation mean AUC 0.838 (21,716 images, other patients) |
| Chest X-ray, 14 findings (NIH): `chestxray14` | `chestxray14_densenet121_v1` | `densenet121` | mean AUC 0.838 (2,000 images of NIH's test list; may overlap with training) |
| Chest X-ray, 14 findings (NIH): `chestxray14` | `chestxray14_swin_tiny_v1` | `swin_tiny` | mean AUC 0.849 (2,000 images of NIH's test list; may overlap with training) |
| Chest X-ray, COVID-19 Radiography Database: `covid_radiography` | `covid_swin_base_v1` (default) | `swin_base` | validation accuracy 95.3, macro-F1 95.5 (recorded in training) |
| Chest X-ray, COVID-19 Radiography Database: `covid_radiography` | `covid_densenet121_v1` | `densenet121` | validation accuracy 95.1, macro-F1 95.3 (recorded in training) |
<!-- /table -->

- Test images were not used for training or for choosing the epoch. Scores marked *validation* or *may overlap* are weaker evidence.
- **The images behind every score come from the same source as the training images.** Expect lower scores on images from another hospital
  or scanner.
- A model always answers with its own classes, also for an image that shows something else.
- `resnet50_se` and `resnet18_se` are ResNets with [Squeeze-and-Excitation](https://arxiv.org/abs/1709.01507) blocks.

Classes:

<!-- classes -->
- `brain_mri`: glioma, meningioma, notumor, pituitary
- `pbc`: basophil, eosinophil, erythroblast, ig, lymphocyte, monocyte, neutrophil, platelet
- `malaria`: Parasitized, Uninfected
- `rsna_pneumonia`: Lung Opacity, No Lung Opacity - Not Normal, Normal
- `chestxray14`: Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural_Thickening, Hernia
- `covid_radiography`: COVID, Lung_Opacity, Normal, Viral Pneumonia
<!-- /classes -->

Limits of each model, also in `model_info(name)["limits"]`:

<!-- limits -->
- `brain_mri_resnet50_se_v1`: Expects single 2D slices. Tells three tumour types and no tumour apart; other diseases are unknown to it.
- `brain_mri_resnet50_v1`: The same network without SE, for comparison. Expects single 2D slices.
- `pbc_resnet18_se_v1`: Expects one centred cell per image. Trained on a quarter of the training images, for 15 epochs. All images are from one hospital and one analyser.
- `malaria_resnet50_v1`: Expects one cropped cell, not a whole smear. The split is by image, so cells of one patient are in training and in test.
- `malaria_swinv2_tiny_v1`: Expects one cropped cell, not a whole smear. The split is by image, so cells of one patient are in training and in test. Only the classifier was trained; the backbone is frozen ImageNet weights.
- `rsna_densenet121_v1`: The hard class is 'No Lung Opacity - Not Normal'. An opacity is not proof of pneumonia.
- `chestxray14_resnet50_v1`: The epoch was chosen on the same images, so the score is slightly optimistic. The labels were extracted from reports by software and contain errors. Rare findings seldom reach 0.5, so rank images by score or choose a threshold per finding on your own data.
- `chestxray14_densenet121_v1`: The training split was not recorded, so the score can include training images. The labels were extracted from reports by software and contain errors. Rare findings seldom reach 0.5, so rank images by score or choose a threshold per finding on your own data.
- `chestxray14_swin_tiny_v1`: The training split was not recorded, so the score can include training images. The same weights as xrayzoo/swin_tiny_chestxray14_v1. The labels were extracted from reports by software and contain errors. Rare findings seldom reach 0.5, so rank images by score or choose a threshold per finding on your own data.
- `covid_swin_base_v1`: The score was recorded during training and has not been measured again. The images of each class come from different sources, so the model may recognise the source and not the disease. The database contains images from the RSNA challenge, so RSNA is no independent test for it.
- `covid_densenet121_v1`: The score was recorded during training and has not been measured again. The images of each class come from different sources, so the model may recognise the source and not the disease. The database contains images from the RSNA challenge, so RSNA is no independent test for it.
<!-- /limits -->

## Develop

```bash
git clone https://github.com/shubham10divakar/medivision.git && cd medivision
pip install -e . pytest
python -m pytest tests
```

[NOTES.md](https://github.com/shubham10divakar/medivision/blob/main/NOTES.md) describes the code, how to add a model and how to release.

## Licence

The code is under the MIT licence. The weights are for research. They were trained on public datasets with terms of their own; check those
before you use a model for anything else. Links are in `model_info(name)["source"]`.
