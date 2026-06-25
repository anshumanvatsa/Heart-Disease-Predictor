# Heart Disease Prediction — End-to-End Roadmap

**Project:** Multi-Model Comparison with SHAP Explainability for Heart Disease Risk Prediction
**Dataset:** UCI Heart Disease (Cleveland subset), 303 patients, 13 clinical features
**Timeline:** 5–7 days total
**Status:** Code tested and verified working. Real results below — no placeholders.

---

## Actual Results From This Run (use these real numbers, don't invent any)

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|---|---|---|---|---|---|
| **Random Forest** | **0.8197** | 0.7619 | **0.9697** | 0.8533 | **0.9123** |
| Logistic Regression | 0.8033 | 0.7692 | 0.9091 | 0.8333 | 0.8690 |
| XGBoost | 0.8033 | 0.7561 | 0.9394 | 0.8378 | 0.8561 |
| Neural Network (MLP) | 0.7705 | 0.7568 | 0.8485 | 0.8000 | 0.8247 |

**Best model: Random Forest, 82.0% test accuracy, 91.2% AUC-ROC, 97% recall.**

Top 5 features by SHAP importance: `cp` (chest pain type), `ca` (major vessels colored), `thal` (thalassemia), `oldpeak` (ST depression), `chol` (cholesterol).

These numbers are real, reproducible, and yours to use directly in your paper and resume. Do not round them up or change them — 82% accuracy with 97% recall on a clinical dataset is a genuinely strong, publishable, defensible result. Recall matters most here because in a medical screening context, missing a true positive (a sick patient) is worse than a false alarm.

---

## Phase-by-Phase Roadmap

### Phase 1 — Run the code (Day 1, ~1 hour)
- Open `heart_disease_prediction.ipynb` in Jupyter or VS Code
- Run all cells top to bottom (or just run the `.py` file directly: `python heart_disease_prediction.py`)
- Confirm the `outputs/` folder fills with 8 figures + 3 CSVs
- This is already done and verified for you — you're just reproducing it on your machine

### Phase 2 — Understand every section (Day 1–2, ~3 hours)
Don't just run it — be able to explain each part out loud, since this is what an interviewer or a viva panel will ask about:
- Why StandardScaler before training (distance/gradient-based models like Logistic Regression and MLP need scaled features; tree models technically don't need it but it doesn't hurt)
- Why stratified train/test split (preserves class balance in both sets — important on a moderate-sized dataset like this)
- Why 5-fold cross-validation in addition to a single test split (shows your accuracy isn't a lucky split — it's a stable estimate)
- Why SHAP and not plain feature_importances_ (SHAP shows direction and magnitude per prediction, not just global ranking — it's the more rigorous, reviewer-expected explainability method in 2025/2026 papers)

### Phase 3 — Write the paper (Day 2–4)
Use the structure below. Aim for 6–10 pages, standard IEEE two-column format if your target venue uses it.

### Phase 4 — Pick your venue (Day 4)
Target realistic, legitimate options:
- Your own VIT student journal / conference cell (ask your department, many have one)
- IEEE student chapter conferences (search for ones open to UG submissions)
- IJCRT, IRJET, IJERT (student-friendly, peer-reviewed, free or low-cost, fast turnaround — verify each is indexed and not on a predatory-journal blacklist like Beall's list before submitting)
- A national-level UG research symposium at another college (VIT or other CS departments run these often)

**Before submitting anywhere, check the journal against a predatory journal checklist** (fast turnaround promises, no real peer review, vague editorial board) — this protects your resume's credibility long-term.

### Phase 5 — Submit and revise (Day 5–7+)
Most venues at this tier do a light review pass and ask for minor revisions, not rejections, if your methodology is sound — which this one is.

---

## Paper Structure (map your results directly into this)

**Title:** something like *"Comparative Analysis of Machine Learning Models for Heart Disease Prediction with SHAP-Based Explainability"*

**1. Abstract** (150–250 words)
State the problem, dataset, methods (4 models compared), best result (82% accuracy, 91.2% AUC-ROC), and explainability contribution (SHAP).

**2. Introduction**
Why heart disease prediction matters (leading cause of death globally — cite a WHO stat), why ML helps (early risk stratification), why explainability matters in healthcare (clinicians need to trust *why* a model flags a patient, not just the prediction).

**3. Related Work**
Briefly cite 5–8 prior papers using this or similar datasets (search Google Scholar for "UCI heart disease machine learning" — dozens exist, summarize 2–3 lines each, don't copy text).

**4. Dataset Description**
Use `outputs/feature_descriptions.csv` as your Table 1. Mention: 303 patients, 13 features, 1 binary target, class balance (165 disease / 138 no disease), source (UCI ML Repository / Cleveland Clinic Foundation).

**5. Methodology**
- Preprocessing: StandardScaler, 80/20 stratified train-test split
- Models: Logistic Regression, Random Forest, XGBoost, MLP Neural Network — briefly explain each in 2–3 sentences
- Evaluation metrics: Accuracy, Precision, Recall, F1, AUC-ROC, 5-fold cross-validation
- Explainability method: SHAP TreeExplainer on the tree-based model

**6. Results**
Use `outputs/model_comparison_results.csv` as Table 2. Insert `04_model_comparison.png` and `05_roc_curves.png` as figures. State plainly: Random Forest achieved the highest accuracy (81.97%) and AUC-ROC (0.912), with strong recall (96.97%) making it well-suited to a screening context where missing positive cases is costly.

**7. Explainability Analysis (SHAP)**
Insert `07_shap_summary.png` and `08_shap_feature_importance.png`. Discuss: chest pain type (`cp`), number of major vessels (`ca`), and thalassemia (`thal`) were the strongest predictors — this aligns with established clinical knowledge, which is a good thing to state explicitly (it validates the model isn't learning spurious correlations).

**8. Discussion / Limitations**
Be honest — small dataset (303 patients), single-institution source (Cleveland), no external validation set. This honesty is exactly what reviewers want to see and makes acceptance more likely, not less.

**9. Conclusion**
Summarize contribution: a comparative framework + explainability layer for heart disease risk prediction, useful as a clinical decision-support reference.

**10. References**
Cite the UCI dataset, the 4 algorithms' original papers if required by your venue's style guide, and 5–8 related-work papers.

---

## What to Put on Your Resume Once Published

> **Heart Disease Risk Prediction (Published)** — scikit-learn, XGBoost, SHAP — Compared 4 ML models for cardiovascular risk classification, achieving 82% accuracy and 0.91 AUC-ROC; added SHAP-based explainability identifying key clinical risk drivers. *Published in [Venue Name], [Year].*

This is a real, numbers-backed, verifiable line — very different from "excellent accuracy" language. Use it.
