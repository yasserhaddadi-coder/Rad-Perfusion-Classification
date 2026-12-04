# Radiomics and Perfusion Kinetics from DCE-MRI for NAC Response Prediction

A machine learning pipeline that predicts **pathological response to neoadjuvant chemotherapy (NAC)** in breast cancer, classifying patients as **complete response (CR)** or **partial response (PR)**. It combines radiomic and perfusion features from DCE-MRI.

Published in *Computer Methods and Programs in Biomedicine* 287 (2026) 109628: [doi:10.1016/j.cmpb.2026.109628](https://doi.org/10.1016/j.cmpb.2026.109628)

## Overview

The framework uses three feature streams:

1. **Perfusion and geometry:** parameters from time–intensity curves (maximum and relative enhancement, time to peak, wash-in and wash-out rates, AUC) and lesion area and perimeter.
2. **Delta radiomics:** 107 PyRadiomics features covering shape, first-order statistics, GLCM, GLDM, GLRLM, GLSZM and NGTDM. These are computed as changes between sequences.
3. **Modal-aware late fusion:** a separate classifier for each modality produces a probability, and a **Bayesian logistic regression** meta-learner (NUTS sampler) combines them and returns 95% credible intervals.

## Data

The data come from 33 patients (17 CR, 16 PR) at **Annunziata Hospital, Cosenza**, scanned on a 1.5 T Philips Ingenia. The dataset is not public.

- **Input:** `merged_breast_cancer_features.csv`
- **Columns:** `PatientID`, `Name`, `ClassLabel` (CR/PR), plus the feature columns.
- **Privacy:** remove `Name` and any other patient identifiers before sharing.

## Usage

1. Open `breast_Cancer_Classification_Response_After_Chemotherapy.ipynb` in Google Colab.
2. Set `data_path` to point to the CSV.
3. Run all cells.

The notebook covers:

- Logistic Regression, RBF SVM and Random Forest with standardisation pipelines.
- Stratified 5-fold CV, repeated 5×20 CV and LOOCV.
- Grid-search hyperparameter tuning.
- SelectKBest feature selection (mutual information, k = 5, 8, 10, 12).
- A final evaluation of the tuned Random Forest with feature selection under LOOCV.

**Requirements:** Python 3.10+, scikit-learn, pandas, numpy, matplotlib. Feature extraction used 3D Slicer with SlicerRadiomics (PyRadiomics).

## Results (paper, nested LOOCV)

| Feature set | Best model | Accuracy | F1 | AUC |
|---|---|---|---|---|
| Perfusion | RF | 0.8955 | 0.8787 | 0.91 |
| Radiomics (Mann–Whitney + RFE) | SVM | 0.8982 | 0.8809 | — |
| **Late fusion (Bayesian)** | **RF** | **0.9115** | **0.9054** | **0.9488** |

Fusion improves significantly over both single modalities (McNemar's test, p < 0.05). The Brier score is 0.121.

## Citation

```bibtex
@article{haddadi2026nac,
  title   = {Integrating radiomic and perfusion kinetics from DCE-MRI for accurate prediction
             of pathological response to neoadjuvant chemotherapy},
  author  = {Haddadi, Yasser Radouane and Hazarika, Ruhul Amin and Raza, Asaf and others},
  journal = {Computer Methods and Programs in Biomedicine},
  volume  = {287},
  pages   = {109628},
  year    = {2026},
  doi     = {10.1016/j.cmpb.2026.109628}
}
```

## Acknowledgements

Supported by the POS RADIOAMICA project, Italian Ministry of Health (CUP H53C22000650006).

## Contact

Yasser Radouane Haddadi: yasser.haddadi@dimes.unical.it (DIMES, University of Calabria)
