# Lightweight Hybrid Vision Transformer and Regularized Gradient Boosting with Dual Explainability for Retinal OCT Classification

## Authors
- **Jayden Tan**
- **Yuhsaku Nakai**
- **Phuong Dang Cao**
- **Tuan Hiep Pham**

---

## Abstract & Motivation

Optical Coherence Tomography (OCT) is the non-invasive clinical imaging gold standard for diagnosing sight-threatening macular pathologies, including Choroidal Neovascularization (CNV / Wet AMD), Diabetic Macular Edema (DME), and Drusen (Dry AMD). Existing automated diagnostic paradigms suffer from a critical dichotomy:
- **Full End-to-End Deep Learning (CNNs & Vision Transformers)**: Yields high diagnostic accuracy (>96–98%) but requires substantial GPU hardware, long multi-epoch training regimes, and functions largely as a clinical black box with high risk of overfitting on imbalanced cohorts.
- **Traditional Machine Learning (e.g., HOG/LBP + SVM)**: Highly compute-efficient, but lacks the representational power required to resolve subtle morphological biomarkers (<80–90% accuracy).

To bridge this gap, this project develops a **lightweight, clinically interpretable hybrid framework** that couples the representational strength of pretrained Vision Transformers with the efficiency, tabular interpretability, and robust regularization of Gradient Boosted Decision Trees (XGBoost).

---

## Methodology & Architecture

The framework operates via a modular, leak-free pipeline:

```text
Raw Retinal OCT Scan (84,484 Images)
   │
   ▼
[Step 1] Contrast-Limited Adaptive Histogram Equalization (CLAHE)
   │     Enhances local layer contrast and reduces speckle noise
   ▼
[Step 2] Frozen Vision Transformer (ViT-Base/16)
   │     Single forward pass extraction -> 768-dimensional latent vector per scan
   ▼
[Step 3] Leak-Free 5-Fold Stratified Cross-Validation Partitioning
   │     Strict partition isolation to prevent feature or distribution leakage
   ▼
[Step 4] Orthogonal PCA Dimensionality Compression (k = 150)
   │     Captures 88.19% of latent variance while reducing dimensionality by 80.47%
   ▼
[Step 5] Latent-Space SMOTE Class Balancing
   │     Synthesizes minority class representations strictly within training folds
   ▼
[Step 6] Regularized Gradient Tree Boosting (XGBoost)
   │     Multi-class classification (max_depth=6, lr=0.10, 1,200 trees) with early stopping
   ▼
[Step 7] Dual Explainability & Attribution
         Global: Exploratory TreeSHAP attribution across top PCA components
         Local:  14x14 ViT Attention Rollout spatial visualization
```

---

## Dataset

Evaluated on the standardized **Mendeley OCT2017 Benchmark** (Kermany et al., 2018):

| Class | Clinical Pathology | Raw Training Set | Benchmark Test Set |
| :--- | :--- | :---: | :---: |
| **0: CNV** | Choroidal Neovascularization (Wet AMD) | 37,205 (44.57%) | 250 (25.00%) |
| **1: DME** | Diabetic Macular Edema (Intraretinal Fluid) | 11,348 (13.59%) | 250 (25.00%) |
| **2: DRUSEN** | Sub-RPE Drusen Deposits (Dry AMD) | 8,616 (10.32%) | 250 (25.00%) |
| **3: NORMAL** | Healthy Macular Contour | 26,315 (31.52%) | 250 (25.00%) |
| **Total** | **All 4 Phenotypes** | **83,484 (100%)** | **1,000 (100%)** |

*Note: All feature standardization, PCA projections, and SMOTE balancing are fitted strictly within internal training partitions; validation and test features are never used during fitting.*

---

## Experimental Results

### 1. Overall & Per-Class Performance
Evaluated across leak-free 5-fold stratified cross-validation and the untouched 1,000-image official test set (`250` scans per class):

| Metric | 5-Fold Stratified CV (Mean ± SD) | Hold-Out Test Set (1,000 Scans) |
| :--- | :---: | :---: |
| **Accuracy** | **97.94% ± 0.37%** *(Val: 90.36% ± 0.17%)* | **98.30%** *(95% CI: 97.50% – 99.10%)* |
| **Macro Sensitivity (Recall)** | **97.94% ± 0.37%** | **98.30%** |
| **Macro Specificity** | **99.31% ± 0.12%** | **99.43%** |
| **Macro F1-Score** | **97.94% ± 0.37%** | **98.30%** |
| **Macro OVR ROC-AUC** | — | **99.94%** |

| Pathology Class | Precision (%) | Sensitivity / Recall (%) | Specificity (%) | F1-Score (%) | OVR ROC-AUC (95% CI %) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **0: CNV (Wet AMD)** | 96.89 | 99.60 | 98.93 | **98.22** | 99.97 (99.91 – 100.00) |
| **1: DME** | 99.17 | 96.00 | 99.73 | **97.56** | 99.87 (99.72 – 99.99) |
| **2: Drusen (Dry AMD)** | 99.59 | 98.00 | 99.87 | **98.79** | 99.97 (99.92 – 100.00) |
| **3: Normal Retina** | 97.65 | 99.60 | 99.20 | **98.61** | 99.95 (99.89 – 99.99) |
| **Macro Average** | **98.33** | **98.30** | **99.43** | **98.30** | **99.94** |

### 2. Brief Analysis
- **Diagnostic reliability & fold stability**: The hybrid pipeline correctly classifies **983 / 1,000** test scans (**98.30%** accuracy, **99.94%** macro ROC-AUC) and maintains tight stability across all 5 cross-validation folds (**97.94% ± 0.37%**). Both sight-threatening **CNV** and **Normal** retinas reach **99.60%** sensitivity (`249 / 250`), minimizing missed urgent referrals and false alarms.
- **Robust minority-class recognition**: Despite representing only `10.32%` and `13.59%` of raw training scans, **Drusen** and **DME** achieve **98.79%** and **97.56%** F1-scores with zero mutual confusion. Combining CLAHE contrast enhancement (`+0.70%` accuracy gain) with fold-isolated latent SMOTE (`+1.60%` accuracy gain) nearly halves minority-class errors; the `17` remaining misclassifications largely stem from severe fluid-rich DME or confluent soft Drusen morphologically mimicking exudative CNV.
- **Computational efficiency**: Compressing frozen 768-D ViT embeddings to $k = 150$ orthogonal PCA components retains **88.19%** visual variance while accelerating CPU tree training nearly $8\times$. With zero trainable deep parameters, the tuned XGBoost classifier trains in **58.11 s** on a standard laptop CPU with **0.019 ms** tabular decision latency per scan.

---

## Repository Structure

```text
Research-Methodology/
├── configs/
│   └── config.yaml                     # Global configurations, hyperparameters, paths
├── src/
│   ├── data/
│   │   └── clahe_preprocessor.py       # CLAHE contrast enhancement & image loader
│   ├── models/
│   │   ├── vit_extractor.py            # Pretrained ViT-Base/16 feature extractor
│   │   ├── dim_reduction.py            # Orthogonal PCA compression module
│   │   ├── balancer.py                 # Latent-space SMOTE balancer
│   │   └── classifiers.py              # XGBoost, LightGBM, SVM, RF wrappers
│   ├── utils/
│   │   ├── seed.py                     # Deterministic random seed controller
│   │   └── metrics.py                  # Multi-class metrics and bootstrap CI computation
│   └── pipeline/
│       ├── step1_extract_features.py   # GPU feature extraction (CLAHE & Raw)
│       ├── step2_train_evaluate.py     # PCA sweep, 5-Fold CV & benchmark training
│       └── ablation_and_figures.py     # Ablation study (M0-M5), Dual XAI & IEEE figures
├── outputs/                            # Generated at runtime (features, tables, figures, logs)
├── requirements.txt                    # Project dependencies
├── venue.txt                           # Selected publication venue specification
├── .gitignore                          # Git exclusions (data, large arrays, caches)
└── README.md                           # Project documentation
```

---

## Getting Started

### 1. Environment Setup

Python 3.10+ is recommended.

```bash
# Clone the repository
git clone https://github.com/notjrt/Research-Methodology.git
cd Research-Methodology

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate       # On Linux/macOS
# .\.venv\Scripts\Activate.ps1  # On Windows PowerShell

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

*For GPU acceleration in PyTorch (NVIDIA CUDA 12.1):*
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 2. Pipeline Execution

The core experiment runs in two modular steps, accompanied by an ablation and figure generation module:

#### **Step 1: Feature Extraction** *(Run once on GPU or Google Colab)*
Extracts 768-D ViT embeddings for all 84,484 scans with and without CLAHE:
```bash
python -m src.pipeline.step1_extract_features --mode both
```
*Outputs: Saved in `outputs/features/`.*

#### **Step 2: PCA Sweep & 5-Fold Cross-Validation** *(Runs on CPU, ~3–5 min)*
Performs PCA trade-off analysis ($k \in \{64, 150, 256, 768\}$) and runs leak-free 5-Fold Stratified CV:
```bash
python -m src.pipeline.step2_train_evaluate
```
*Outputs: `outputs/tables/table1_dataset_distribution.csv`, `outputs/tables/table2_pca_tradeoff.csv`, `outputs/benchmark_results.txt`, and `outputs/benchmark_results.json`.*

#### **Ablation Study, Dual XAI & Publication Figures** *(Runs on CPU)*
Runs the M0–M5 internal ablation study, exports per-class ROC-AUC and error analysis tables, and generates TreeSHAP, ViT Attention Rollout, and publication figures:
```bash
python -m src.pipeline.ablation_and_figures
```
*Outputs: `outputs/tables/table3_ablation.csv` through `table8_treeshap_attribution.csv` and `outputs/figures/`.*

---

## References

[1] D. S. Kermany, M. Goldbaum, W. Cai, et al., "Identifying medical diagnoses and treatable diseases by image-based deep learning," *Cell*, vol. 172, no. 5, pp. 1122–1131, 2018.

[2] A. Wali and A. Sipani, "Effects of filters in retinal disease detection on optical coherence tomography images using machine learning classifiers," *International Journal of Innovations in Science and Technology*, vol. 6, no. 1, pp. 83–97, 2024.

[3] A. Dosovitskiy, L. Beyer, A. Kolesnikov, et al., "An image is worth 16x16 words: Transformers for image recognition at scale," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021.

[4] E. Akça, Z. Garip, E. Ekinci, and F. Atban, "Automated classification of CNV, DME, and Drusen from retinal OCT images using Vision Transformers: A comparative study," *Lasers in Medical Science*, vol. 39, Art. no. 140, 2024.

[5] P. D. Barua et al., "Multilevel deep feature generation framework for automated detection of retinal abnormalities using OCT images," *Entropy*, vol. 23, Art. no. 1651, 2021.

[6] M. Opoku, C. Weyori, and A. F. Adekoya, "CLAHE-CapsNet: Efficient retina OCT classification using capsule networks with contrast limited adaptive histogram equalization," *PLoS ONE*, 2023.

[7] Y. Luo et al., "Self-supervised based clustering for retinal optical coherence tomography images," *Eye*, vol. 39, pp. 331–336, 2025.

[8] A. Y. Salik et al., "Language assisted learnable hyperdimensional computing framework for retinal disease classification," *Scientific Reports*, vol. 16, 2026.

[9] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, 2002.

[10] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.*, pp. 785–794, 2016.

[11] S. M. Lundberg, G. Erion, H. Chen, et al., "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, vol. 2, no. 1, pp. 56–67, 2020.

[12] S. Abnar and W. Zuidema, "Quantifying attention flow in transformers," in *Proc. 58th Annu. Meeting Assoc. Comput. Linguist. (ACL)*, pp. 4190–4197, 2020.

[13] L. Fang et al., "Iterative fusion convolutional neural networks for classification of optical coherence tomography images," *Journal of Visual Communication and Image Representation*, vol. 59, pp. 327–333, 2019.

[14] L. Hamid et al., "A deep learning LSTM-based approach for AMD classification using OCT images," *Neural Computing and Applications*, vol. 36, 2024.

[15] P. K. Karn and W. H. Abdulla, "Dual scale twin Vision Transformer and hybrid dilated convolution-Vision Transformer for retinal OCT classification," *Computers in Biology and Medicine*, 2025.

[16] R. Yusupov et al., "Patient-aware sequential partition learning with a progressive sparse mixture-of-experts architecture for imbalanced retinal OCT classification," *Medical Image Analysis*, 2026.

[17] M. J. Umer, M. Sharif, M. Raza, and S. Kadry, "A deep feature fusion and selection-based retinal eye disease detection from OCT images," *Expert Systems*, vol. 40, Art. no. e13232, 2023.

[18] O. Akinniyi et al., "Multi-stage classification of retinal OCT using multi-scale ensemble deep architecture," *Bioengineering*, vol. 10, Art. no. 823, 2023.

[19] E. Hassan et al., "Enhanced optical coherence tomography retinal disease classification using ResNet-50 and Random Forest," *Biomedical Signal Processing and Control*, 2026.

[20] K. Gidijala et al., "Leveraging CNN and transfer learning with EfficientNet for enhanced optical coherence tomography retinal disease identification," *IEEE Access*, 2026.

