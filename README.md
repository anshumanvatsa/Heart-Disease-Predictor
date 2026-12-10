# 🫀 Heart Disease Predictor

> A machine learning pipeline that compares 4 classification models for predicting heart disease — with SHAP-based explainability to understand *why* the model makes each prediction.

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-HeartSense%20AI-ef4444?style=for-the-badge)](https://github.com/anshumanvatsa/Heart-Disease-Predictor#-deployment)

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-green)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)
![Vercel](https://img.shields.io/badge/Deployed-Vercel-black?logo=vercel&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 What This Project Does

Heart disease is one of the leading causes of death worldwide. Early and accurate prediction using patient clinical data can save lives.

This project:
1. **Loads** the UCI Cleveland Heart Disease dataset (303 patients, 13 features)
2. **Explores** the data through visualizations (class balance, correlations, age distribution)
3. **Trains 4 ML models** and evaluates them head-to-head
4. **Visualizes results** with ROC curves, confusion matrices, and performance charts
5. **Explains predictions** using SHAP — showing *which features matter most* for a diagnosis

---

## 📂 Project Structure

```
Heart-Disease-Predictor/
│
├── data/
│   └── heart.csv                        # UCI Cleveland dataset (303 patients)
│
├── outputs/
│   ├── feature_descriptions.csv         # Table 1: Feature reference sheet
│   ├── model_comparison_results.csv     # Table 2: All model metrics
│   ├── shap_feature_importance.csv      # Table 3: SHAP feature rankings
│   └── figures/
│       ├── 01_class_distribution.png    # Disease vs No-Disease count
│       ├── 02_correlation_heatmap.png   # Feature correlation matrix
│       ├── 03_age_distribution.png      # Age split by disease status
│       ├── 04_model_comparison.png      # Bar chart: all model metrics
│       ├── 05_roc_curves.png            # ROC curves for all 4 models
│       ├── 06_confusion_matrix_best_model.png
│       ├── 07_shap_summary.png          # SHAP beeswarm plot
│       └── 08_shap_feature_importance.png
│
├── heart_disease_prediction.py          # Main script (run this)
├── heart_disease_prediction.ipynb       # Jupyter notebook version
├── requirements.txt                     # All dependencies
├── ROADMAP_AND_PAPER_GUIDE.md           # Guide for writing a research paper
└── README.md
```

---

## 📊 Dataset

- **Source:** [UCI Machine Learning Repository — Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/heart+disease)
- **Subset used:** Cleveland (most complete)
- **Patients:** 303
- **Features:** 13 clinical attributes
- **Target:** Binary — `1` = Heart Disease Present, `0` = No Disease

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | Sex (1 = male, 0 = female) |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `restecg` | Resting ECG results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression (exercise vs rest) |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Major vessels colored by fluoroscopy (0–3) |
| `thal` | Thalassemia type (0–3) |

---

## 🤖 Models Compared

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|---|---|---|---|---|---|
| **Random Forest** 🏆 | **82.0%** | 76.2% | **97.0%** | **85.3%** | **0.912** |
| Logistic Regression | 80.3% | **76.9%** | 90.9% | 83.3% | 0.869 |
| XGBoost | 80.3% | 75.6% | 93.9% | 83.8% | 0.856 |
| Neural Network (MLP) | 77.1% | 75.7% | 84.9% | 80.0% | 0.825 |

> 🏆 **Random Forest** achieved the highest accuracy (82%) and AUC-ROC (0.912), meaning it is best at distinguishing patients with and without heart disease.

---

## 🧠 SHAP Explainability

SHAP (SHapley Additive exPlanations) reveals which features push the model toward a "Disease" or "No Disease" prediction for each patient.

**Top 5 most important features:**

| Rank | Feature | Clinical Meaning |
|---|---|---|
| 1 | `cp` | Chest pain type — strongest predictor |
| 2 | `ca` | Number of major vessels — higher = more risk |
| 3 | `thal` | Thalassemia — blood disorder linked to heart disease |
| 4 | `oldpeak` | ST depression — cardiac stress indicator |
| 5 | `chol` | Cholesterol level |

> SHAP is applied on XGBoost (tree-based SHAP is exact and fast). This makes the model's decisions interpretable and trustworthy — critical for medical applications.

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/anshumanvatsa/Heart-Disease-Predictor.git
cd Heart-Disease-Predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the pipeline
```bash
python heart_disease_prediction.py
```

All outputs (figures + CSVs) will be saved to the `outputs/` folder automatically.

### Or open the notebook
```bash
jupyter notebook heart_disease_prediction.ipynb
```

---

## 🚀 Deployment

- **Frontend** (`frontend/`): Vercel, root directory `frontend`. Set `VITE_API_URL` to the backend URL. Without it the app runs in demo mode.
- **Backend** (`backend/`): Render, via `render.yaml`. The build step runs `train_models.py`, which trains all 4 models from `data/heart.csv`, so no `.pkl` files need to be committed.

## 📈 Output Figures

| Figure | Description |
|---|---|
| `01_class_distribution.png` | How balanced is the dataset? |
| `02_correlation_heatmap.png` | Which features correlate with disease? |
| `03_age_distribution.png` | Age patterns in diseased vs healthy patients |
| `04_model_comparison.png` | Side-by-side accuracy/F1/AUC for all models |
| `05_roc_curves.png` | ROC curves — higher = better discrimination |
| `06_confusion_matrix_best_model.png` | True/false positives for Random Forest |
| `07_shap_summary.png` | SHAP beeswarm — feature impact per patient |
| `08_shap_feature_importance.png` | Global feature importance by mean SHAP |

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `pandas` / `numpy` | Data loading and manipulation |
| `scikit-learn` | ML models, preprocessing, evaluation |
| `xgboost` | Gradient boosting classifier |
| `shap` | Model explainability |
| `matplotlib` / `seaborn` | Visualizations |

---

## 📋 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
shap
jupyter
```

Install all with: `pip install -r requirements.txt`

---

## 📄 License

This project is open-source under the [MIT License](LICENSE).

---

## 🙋‍♂️ Author

**Anshuman Mishra**  
[GitHub](https://github.com/anshumanvatsa) · Built for academic research and ML portfolio

---

> ⭐ If this project helped you, consider giving it a star on GitHub!
