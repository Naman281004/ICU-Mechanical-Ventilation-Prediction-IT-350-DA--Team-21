# ICU Mechanical Ventilation Prediction

**IT-350 Data Analytics — Team 21**

> A comparative machine learning study for predicting mechanical ventilation in ICU patients using the MIMIC-III Clinical Database Demo.

---

## Team Members

| Name | Roll No. |
|------|----------|
| Anshu Kumar | 231IT009 |
| Adithya A | 231IT002 |
| Naman Sinha | 231IT041 |
| Tushar Wadiwa | 231IT081 |

---

## Project Overview

This project builds and compares three machine learning models to predict whether an ICU patient will require **mechanical ventilation**, using clinical data from the **MIMIC-III Demo dataset (v1.4)**:

- **Random Forest** (Bagging ensemble)
- **XGBoost** (Gradient Boosting ensemble)
- **Neural Network / MLP** (Multi-Layer Perceptron)

An interactive **Streamlit dashboard** allows live prediction and full result visualization.

---

## Project Structure

```
DA/
├── src/
│   ├── data_processing.py    # Cohort extraction & feature engineering
│   ├── model_training.py     # Model definitions, tuning, SHAP, evaluation
│   └── main.py               # End-to-end pipeline orchestrator
├── app.py                    # Streamlit dashboard
├── .streamlit/
│   └── config.toml           # Streamlit theme config
├── output/
│   ├── plots/                # All generated visualizations (PNG)
│   └── models/               # Saved model artifacts (.pkl)
├── mimic-iii-clinical-database-demo-1.4/   # Source data (not tracked in git)
├── requirements.txt
└── README.md
```

---

## Setup & Usage

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add the MIMIC-III Demo dataset

Place the MIMIC-III Clinical Database Demo v1.4 CSV files inside:

```
mimic-iii-clinical-database-demo-1.4/
```

Required files: `PATIENTS.csv`, `ADMISSIONS.csv`, `ICUSTAYS.csv`, `CHARTEVENTS.csv`, `LABEVENTS.csv`, `DIAGNOSES_ICD.csv`

Download from: [PhysioNet MIMIC-III Clinical Database Demo](https://physionet.org/content/mimiciii-demo/1.4/)

### 3. Run the ML pipeline

```bash
python src/main.py
```

This runs all 5 phases:
1. Data loading & processing
2. Model training with hyperparameter tuning (RandomizedSearchCV)
3. Evaluation & comparison
4. 5-fold cross-validation
5. SHAP interpretability analysis

Outputs are saved to `output/plots/` and `output/models/`.

### 4. Launch the dashboard

```bash
streamlit run app.py
```

---

## Features

- **79 engineered features** from vitals, labs, and demographics
- **RandomizedSearchCV** (40 iterations, 5-fold stratified CV) for each model
- **SHAP analysis** for model interpretability (bar + beeswarm plots)
- **Live prediction** interface with patient parameter sliders
- Auto-generated `REPORT.md` with full metrics table

---

## Results Summary

| Metric | Random Forest | XGBoost | Neural Network |
|--------|:---:|:---:|:---:|
| Accuracy | 0.8929 | 0.8214 | 0.8929 |
| Precision | 1.0000 | 1.0000 | 1.0000 |
| Recall | 0.8125 | 0.6875 | 0.8125 |
| F1-Score | 0.8966 | 0.8148 | 0.8966 |
| ROC-AUC | **0.9792** | 0.9375 | 0.9115 |

**Recommended model: Random Forest** — highest ROC-AUC and F1-Score.

---

## Reference Paper

> Xu et al., *"Predicting ICU Interventions: A Transparent Decision Support Model Based on Multivariate Time Series Graph Convolutional Neural Network"*, IEEE JBHI, 2024.
