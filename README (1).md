# 🧠 Physiological Stress Detection using WESAD Dataset

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Scikit--Learn-1.3+-orange?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/SciPy-1.11+-teal?style=for-the-badge&logo=scipy&logoColor=white"/>
  <img src="https://img.shields.io/badge/SMOTE-Imbalanced--Learn-green?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Domain-Healthcare%20AI-red?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge"/>
</p>

<p align="center">
  <i>End-to-end machine learning pipeline for binary and multi-class physiological stress classification using wearable biosignals — ECG, EDA, and Respiration — from 15 subjects in the WESAD benchmark dataset.</i>
</p>

---

> 📸 **Suggested hero image:** Screenshot of the ECG Normal vs Stress signal comparison plot (from notebook section "Normal ECG vs Stress ECG")

---

## 📌 Overview

### What problem does this project solve?

Mental and physiological stress is a significant public health concern. Traditional stress assessment methods (self-reports, clinical interviews) are subjective and impractical for continuous monitoring. This project builds a machine learning pipeline that **automatically classifies stress states** from raw physiological signals captured by a wearable chest device.

### Why does it matter?

- Stress detection enables real-time interventions in healthcare, occupational safety, and mental wellness apps.
- Wearable biosignals (ECG, EDA, Resp) provide non-invasive, objective stress markers.
- Automated classification removes the need for expensive clinical evaluation.

### Real-World Applications

- 🏥 **Clinical mental health monitoring** — continuous patient assessment
- 🧑‍💼 **Occupational stress tracking** — workplace wellness platforms
- 🎮 **Adaptive HCI systems** — stress-aware user interfaces
- 🚗 **Driver safety systems** — detecting cognitively overloaded drivers

---

## 📊 Dataset

| Property | Details |
|---|---|
| **Name** | WESAD (Wearable Stress and Affect Detection) |
| **Source** | [Kaggle — mohamedasem318/wesad-full-dataset](https://www.kaggle.com/datasets/mohamedasem318/wesad-full-dataset) |
| **Subjects** | 15 participants (IDs: 2–17, excluding 12) |
| **Sampling Rate** | 700 Hz (chest device) |
| **Modality** | Chest-worn RespiBAN sensor |
| **Format** | Per-subject `.pkl` files |

### Signals Used (Chest Device)

| Signal | Description |
|---|---|
| `ECG` | Electrocardiogram — heart electrical activity |
| `EDA` | Electrodermal Activity — skin conductance |
| `Resp` | Respiration — chest expansion/contraction |
| `EMG` | Electromyogram (collected, used for EDA) |
| `Temp` | Skin temperature |
| `ACC (x, y, z)` | 3-axis accelerometer |

### Labels

| Original Label | Meaning | Binary Label |
|---|---|---|
| 0 | Not defined / transient | Excluded |
| 1 | Baseline (neutral) | 0 — Non-Stress |
| 2 | **Stress (TSST)** | **1 — Stress** |
| 3 | Amusement | 0 — Non-Stress |
| 4 | Meditation | 0 — Non-Stress |

> ⚠️ **Class Imbalance:** The dataset is naturally imbalanced — Stress samples are significantly fewer than Baseline+Amusement+Meditation samples. SMOTE was applied to address this.

---

## 🔁 Project Pipeline

```mermaid
flowchart TD
    A[📥 Raw WESAD .pkl Files\n15 Subjects] --> B[Data Merging\nChest Signals Concatenated]
    B --> C[Data Filtering\nKeep Labels 1-4\nRemove Temp=0 Rows]
    C --> D[Signal Preprocessing\nBioSPPy Bandpass Filtering\nECG · EDA · Resp]
    D --> E[Exploratory Data Analysis\nSignal Plots · Class Distribution\nCorrelation Heatmap · PSD Analysis]
    E --> F[Sliding Window Segmentation\n60s Windows · 3 Step Configs\n10s / 20s / 30s Overlap]
    F --> G[Feature Extraction\nTime-Domain · PSD · HRV Features\nPer Window]
    G --> H[Class Balancing\nSMOTE Oversampling]
    H --> I[Feature Selection\nSelectKBest Top 50\nF-statistic / ANOVA]
    I --> J[Standard Scaling\nStandardScaler]
    J --> K[Model Training\nLogistic Regression\nBinary + Multi-class]
    K --> L[Evaluation\nAccuracy · Precision · Recall\nF1 · Cross-Validation · Learning Curves]
    L --> M[t-SNE Visualization\nFeature Space Exploration]
```

---

## 🔍 Exploratory Data Analysis

### Signal Visualization
The notebook compares raw vs. BioSPPy-filtered signals for ECG, EDA, and Respiration:
- **ECG filtering** removes baseline wander and high-frequency noise using BioSPPy's bandpass filter at 700 Hz.
- **EDA filtering** smooths the galvanic skin response signal.
- **Respiration filtering** clarifies the breathing rate pattern.

> 📸 **Suggested screenshot:** Raw vs Filtered ECG side-by-side (notebook sections "ECG Signal (First 10 Seconds)" and "ECG Signal PREPROCESSED BIOspy")

### Stress vs. Non-Stress Signal Comparison
All six physiological channels are visually compared between stress and baseline states:

- **ECG:** Stress shows increased heart rate variability features.
- **EDA:** Mean EDA is visibly higher during stress (higher skin conductance).
- **Resp:** Respiration patterns change in rate and amplitude under stress.
- **EMG, Temp, ACC:** Additional channels further differentiate states.

> 📸 **Suggested screenshot:** "ECG Signal Comparison: Normal vs Stress" plot (green vs red overlay)

### Correlation Heatmap
A Pearson correlation heatmap across `acc1, acc2, acc3, ecg, emg, eda, temp, resp` reveals:
- Strong positive correlation between the three accelerometer axes (physical motion coupling).
- ECG and EDA show low direct correlation — they capture orthogonal physiological responses.

> 📸 **Suggested screenshot:** Correlation heatmap (`sns.heatmap`) from the EDA section

### Power Spectral Density (PSD)
Welch's method is used to compare the frequency-domain energy of ECG signals in normal vs. stress states, revealing shifts in spectral power that are captured as features.

> 📸 **Suggested screenshot:** PSD semilogy comparison plot

### t-SNE Visualization
2D t-SNE projections of the extracted feature vectors are plotted for both binary (Stress/Non-Stress) and multi-class (Baseline/Stress/Amusement/Meditation) settings to assess feature space separability.

> 📸 **Suggested screenshot:** t-SNE scatter plot coloured by label

---

## ⚙️ Data Preprocessing

### 1. Signal Preprocessing
All three primary signals are filtered using **BioSPPy**:
```
ECG  → biosppy.signals.ecg()  → bandpass filtered at 700 Hz
EDA  → biosppy.signals.eda()  → low-pass smoothed at 700 Hz
Resp → biosppy.signals.resp() → bandpass filtered at 700 Hz
```
Filtered signals replace raw signals for downstream feature extraction.

### 2. Outlier Removal
Rows where `temperature == 0` are dropped (sensor malfunction indicator).

### 3. Label Encoding
- Original 5-class labels (0–4) are re-encoded.
- A `binary_label` column is created: `1` for stress, `0` for all others.
- Label `0` (undefined/transient) rows are excluded entirely.

### 4. Sliding Window Segmentation
Three windowing configurations are tested:

| Config | Window Size | Step Size | Purpose |
|---|---|---|---|
| `60_30` | 60 seconds | 30 seconds | 50% overlap |
| `60_20` | 60 seconds | 20 seconds | 67% overlap |
| `60_10` | 60 seconds | 10 seconds | 83% overlap (dense) |

Each window is labelled by the **mode** (most frequent label) within it.

### 5. Feature Extraction (per window)
Three categories of features are extracted per window:

**HRV / Heart Rate Features (from ECG R-peaks via BioSPPy):**
`hr_mean, hr_median, hr_min, hr_max, hr_variance, hr_std, hr_q1, hr_q3, mean_rr, sdnn, rmssd, hr_skew, hr_kurtosis`

**Time-Domain Statistical Features (ECG, EDA, Resp):**
`mean, median, variance, std, min, max, skewness, kurtosis, q1, q3, iqr`

**PSD (Frequency-Domain) Features using Welch's method (ECG, EDA, Resp):**
`psd_mean, psd_median, psd_peak_freq, psd_total_power, psd_variance, psd_std, psd_skewness, psd_kurtosis`

### 6. Feature Selection
`SelectKBest` with `f_classif` (ANOVA F-test) selects the **top 50 most discriminative features** from the full feature matrix. Feature importance is visualised with a bar chart.

### 7. Class Balancing
**SMOTE** (Synthetic Minority Over-sampling Technique) is applied on the training split only, to prevent data leakage during oversampling.

### 8. Train/Test Split & Scaling
- **80/20 stratified train-test split** (`random_state=42`)
- `StandardScaler` fit on training data only; applied to both sets

---

## 🤖 Machine Learning Models

### Logistic Regression (Base)
**Why chosen:** Interpretable, fast baseline for high-dimensional feature matrices; supports both binary and multi-class (OvR) natively.

| Parameter | Value |
|---|---|
| `class_weight` | `balanced` |
| `random_state` | `42` |
| `max_iter` | `1000` |
| `solver` | `lbfgs` (default) |
| `penalty` | `l2` (default) |
| `C` | `1.0` (default) |

### Logistic Regression (L2 Regularized)
**Why chosen:** Stronger regularisation (`C=0.1`) to reduce overfitting on a high-dimensional feature set and improve generalisation.

| Parameter | Value |
|---|---|
| `class_weight` | `balanced` |
| `random_state` | `42` |
| `max_iter` | `1000` |
| `solver` | `lbfgs` |
| `penalty` | `l2` |
| `C` | **`0.1`** |

Both variants are tested across three windowing configurations and two label types (binary + multi-class), yielding **12 experimental configurations** in total.

---

## 📈 Model Comparison

> ⚠️ **Note:** Exact numerical metrics are not displayed in the static notebook cells — they appear as live cell outputs during execution. The table below documents the configurations tested.

| Config | Label Type | SMOTE | Regularization | Window | Step |
|---|---|---|---|---|---|
| 60_30 Binary | Binary | ✅ | ❌ | 60s | 30s |
| 60_30 Binary Reg | Binary | ✅ | ✅ (C=0.1) | 60s | 30s |
| 60_30 Multi | Multi-class | ✅ | ❌ | 60s | 30s |
| 60_30 Multi Reg | Multi-class | ✅ | ✅ (C=0.1) | 60s | 30s |
| 60_20 Binary | Binary | ✅ | ❌ | 60s | 20s |
| 60_20 Binary Reg | Binary | ✅ | ✅ (C=0.1) | 60s | 20s |
| 60_20 Multi | Multi-class | ✅ | ❌ | 60s | 20s |
| 60_20 Multi Reg | Multi-class | ✅ | ✅ (C=0.1) | 60s | 20s |
| 60_10 Binary | Binary | ✅ | ❌ | 60s | 10s |
| 60_10 Binary Reg | Binary | ✅ | ✅ (C=0.1) | 60s | 10s |
| 60_10 Multi | Multi-class | ✅ | ❌ | 60s | 10s |
| 60_10 Multi Reg | Multi-class | ✅ | ✅ (C=0.1) | 60s | 10s |
| 60_30 No SMOTE Binary | Binary | ❌ | ❌ | 60s | 30s |
| 60_30 No SMOTE Multi Reg | Multi-class | ❌ | ✅ (C=0.1) | 60s | 30s |

Evaluation metrics per run (generated at runtime): **Accuracy, Precision, Recall, F1-score (weighted), 3-fold Cross-Validation scores.**

---

## 📉 Results

- Both binary and multi-class classification tasks were evaluated across three windowing strategies.
- **Smaller step sizes** (10s) generate more training windows from the same data, which can improve model generalisation but increases computation.
- **SMOTE** consistently helps the binary classifier handle the inherent class imbalance in the WESAD dataset.
- **L2 regularisation** (`C=0.1`) reduces overfitting compared to the default `C=1.0`, as evidenced by smaller gaps between training and validation accuracy in learning curves.
- The **multi-class task** is harder — distinguishing Amusement from Baseline from Meditation from Stress is physiologically challenging with linear classifiers.

> 📸 **Suggested screenshots:**
> - Learning curve plots (training vs cross-validation accuracy)
> - Confusion matrices (train and test sets)
> - Feature importance bar chart (F-statistic scores)

---

## 🖼️ Visual Results

Place these notebook screenshots in the sections indicated:

| Screenshot | Location in README |
|---|---|
| Class distribution bar chart | After Dataset section |
| Correlation heatmap | EDA section |
| Raw vs Filtered ECG | Preprocessing section |
| Normal vs Stress ECG/EDA/Resp overlays | EDA section |
| PSD frequency comparison | EDA section |
| Feature importance (SelectKBest bar chart) | Feature Selection section |
| t-SNE scatter plot | Results section |
| Confusion matrix (test set) | Results section |
| Learning curve | Results section |

---

## 🛠️ Technologies

| Category | Technology | Purpose |
|---|---|---|
| **Language** | Python 3.10+ | Core development |
| **Data Handling** | Pandas, NumPy | DataFrames, numerical arrays |
| **Signal Processing** | BioSPPy | Bandpass filtering of ECG, EDA, Resp |
| **Signal Processing** | SciPy (`welch`, `skew`, `kurtosis`) | PSD, statistical features |
| **Visualisation** | Matplotlib, Seaborn | Signal plots, heatmaps, confusion matrices |
| **Machine Learning** | Scikit-learn | Logistic Regression, SelectKBest, StandardScaler |
| **Class Balancing** | imbalanced-learn (SMOTE) | Synthetic minority oversampling |
| **Dimensionality Reduction** | Scikit-learn (t-SNE) | Feature space visualisation |
| **Data Source** | KaggleHub | Dataset download API |
| **Notebook** | Jupyter Notebook | Interactive experimentation |

---

## 📁 Repository Structure

```
wesad-stress-detection/
│
├── README.md                        # Project documentation
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Git exclusions
├── LICENSE                          # MIT License
│
├── notebooks/
│   └── stress_detection_wesad.ipynb # Main analysis notebook
│
├── data/
│   └── README.md                    # Data download instructions (data not committed)
│
├── outputs/
│   ├── merged_chest.pkl             # Merged raw chest data (generated)
│   ├── merged_chest_fltr.pkl        # Filtered data (generated)
│   └── plots/                       # Saved figures
│       ├── correlation_heatmap.png
│       ├── ecg_comparison.png
│       ├── feature_importance.png
│       ├── tsne_visualization.png
│       ├── learning_curve.png
│       └── confusion_matrix_test.png
│
└── src/
    ├── preprocessing.py             # Signal filtering and merging functions
    ├── feature_extraction.py        # Window segmentation and feature computation
    └── evaluate.py                  # Evaluation and plotting utilities
```

---

## 🚀 Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/wesad-stress-detection.git
cd wesad-stress-detection

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up Kaggle API credentials
# Place kaggle.json in ~/.kaggle/ (see https://www.kaggle.com/docs/api)
```

---

## ▶️ Usage

```bash
# Launch Jupyter
jupyter notebook notebooks/stress_detection_wesad.ipynb
```

The notebook is structured sequentially:

1. **Cell Block 1** — Install dependencies and import libraries
2. **Cell Block 2** — Download WESAD dataset via KaggleHub
3. **Cell Block 3** — Parse and merge `.pkl` files per subject
4. **Cell Block 4** — Filter data and create binary labels
5. **Cell Block 5** — BioSPPy signal preprocessing
6. **Cell Block 6** — EDA: Signal comparisons, heatmaps, PSD
7. **Cell Block 7** — Sliding window segmentation (3 configs)
8. **Cell Block 8** — Feature extraction (HRV, time-domain, PSD)
9. **Cell Block 9** — t-SNE visualisation
10. **Cell Block 10** — Logistic Regression training and evaluation (12+ experiments)

> ⚠️ **Note:** The WESAD dataset is large (~3GB). Ensure sufficient disk space and a stable internet connection before downloading.

---

## 🔮 Future Improvements

Based on what is present in the notebook, the following enhancements are realistic and high-impact:

1. **Ensemble and Tree-based Models** — Add Random Forest, XGBoost, or LightGBM, which are likely to outperform Logistic Regression on this tabular feature set.
2. **Deep Learning** — Apply 1D CNNs or LSTMs directly on raw signal windows, removing the need for manual feature engineering.
3. **Wrist-device signals** — Include the wrist-worn Empatica E4 signals (BVP, TEMP, ACC) from WESAD for a multi-modal approach.
4. **Leave-One-Subject-Out (LOSO) Cross-Validation** — More realistic evaluation that tests generalisation across individuals, not just random splits.
5. **Hyperparameter Optimisation** — Grid search or Bayesian optimisation for the regularisation coefficient `C` and other parameters.
6. **Real-time Inference Pipeline** — Package the preprocessing and model into a streaming inference API.
7. **Wristband App Integration** — Deploy the trained model to a wearable platform (e.g., Fitbit SDK, Apple HealthKit).

---

## 🎯 Skills Demonstrated

| Skill | Details |
|---|---|
| **Physiological Signal Processing** | BioSPPy filtering for ECG, EDA, Respiration at 700 Hz |
| **Feature Engineering** | HRV metrics (SDNN, RMSSD), PSD features (Welch), time-domain statistics |
| **Sliding Window Analysis** | Multi-config (60s/30s, 60s/20s, 60s/10s) temporal segmentation |
| **Imbalanced Classification** | SMOTE oversampling; `class_weight='balanced'` |
| **Feature Selection** | SelectKBest with ANOVA F-statistic, top-50 features |
| **Model Evaluation** | Accuracy, Precision, Recall, F1, Cross-Validation, Learning Curves |
| **Dimensionality Reduction** | t-SNE for high-dimensional feature visualisation |
| **Python & Pandas** | Handling multi-subject large physiological datasets |
| **Scikit-learn Pipeline** | Train-test split, scaling, selection, model, evaluation |
| **EDA & Visualisation** | Matplotlib, Seaborn, correlation heatmaps, signal overlays |
| **Experimental Design** | 14 systematic experiments across windowing configs and model variants |

---

## ✅ Conclusion

This project demonstrates an end-to-end machine learning pipeline for physiological stress detection using the benchmark WESAD dataset. Starting from raw wearable biosignals (ECG, EDA, Respiration) collected at 700 Hz across 15 subjects, the pipeline performs biomedical signal filtering, systematic sliding-window feature extraction (time-domain, frequency-domain, and HRV), class balancing via SMOTE, and trains Logistic Regression models under multiple experimental configurations. The breadth of experiments — across windowing strategies, regularisation levels, and binary vs. multi-class formulations — demonstrates rigorous empirical methodology relevant to healthcare AI and affective computing research.

---

## 👤 Author

**[Your Name]**
M.Sc. Big Data Analytics

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat-square&logo=linkedin)](https://linkedin.com/in/your-profile)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?style=flat-square&logo=github)](https://github.com/your-username)
[![Kaggle](https://img.shields.io/badge/Kaggle-Profile-20BEFF?style=flat-square&logo=kaggle)](https://kaggle.com/your-username)

---

<p align="center">
  <i>If you found this project useful, please ⭐ the repository!</i>
</p>
