---
library_name: medivision
pipeline_tag: image-classification
tags: [medical, chest-x-ray, brain-mri, malaria, blood-cells, pytorch]
---
# MediVision weights

Weights of the Python package [medivision](https://pypi.org/project/medivision/) (`pip install medivision`), as safetensors.

> **For research only.** Not medical devices, not validated in a clinic, not for diagnosis or treatment.

```python
from medivision import Predictor
Predictor(dataset="brain_mri").predict("scan.png")
```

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

Classes:

<!-- classes -->
- `brain_mri`: glioma, meningioma, notumor, pituitary
- `pbc`: basophil, eosinophil, erythroblast, ig, lymphocyte, monocyte, neutrophil, platelet
- `malaria`: Parasitized, Uninfected
- `rsna_pneumonia`: Lung Opacity, No Lung Opacity - Not Normal, Normal
- `chestxray14`: Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural_Thickening, Hernia
- `covid_radiography`: COVID, Lung_Opacity, Normal, Viral Pneumonia
<!-- /classes -->

Limits:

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

The models were trained on public datasets with terms of their own; check those before you use a model for anything else.
