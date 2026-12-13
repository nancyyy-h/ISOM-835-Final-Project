# Proactive Telecom Customer Churn Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/PhucHoang_milestone3.ipynb)

> **Predicting 30-day subscriber cancellation risk at the start of each monthly billing cycle so retention teams can intervene proactively before customers call to cancel.**

---

## 1. Project Summary & Business Objectives

Telecom customer acquisition is significantly more expensive than retention, yet traditional retention workflows are reactive—teams only offer discounts after a customer initiates a cancellation request.

* **Decision Owner:** Customer Retention Manager
* **Prediction Moment:** Start of each monthly billing cycle for active subscribers
* **Core Objectives:**
  1. **Rank Churn Risk:** Build a leak-free classification pipeline to score active customers by 30-day cancellation probability.
  2. **Validate Probability Reliability:** Assess probability calibration so predicted scores can be used directly in expected-value formulas (`P(Churn) × P(Save | Offer) × Customer Value > Offer Cost`).
  3. **Explain Predictions & Audit Segments:** Use SHAP values to explain individual risk drivers and slice-based error analysis to uncover blind spots across contract types and internet tiers.

---

## 2. Dataset & Feature Overview

* **Source:** [IBM Telco Customer Churn Dataset](https://raw.githubusercontent.com/harslan/isom-835/master/public/data/telco_churn.csv)
* **Size & Split:** 7,043 customer records (`26.5%` positive churn base rate), partitioned via an 80/20 stratified train-test split (`5,634` training rows / `1,409` test rows).
* **Feature Groups (19 predictors):**
  * **Account & Billing:** `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
  * **Service Bundle:** `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
  * **Demographics:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`
* **Leakage Prevention:** Dropped `customerID` (non-generalizing identifier) and isolated `Churn` prior to fitting preprocessing transformers (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`).

---

## 3. Modeling, Calibration & Key Findings

All models were evaluated on the held-out test set after tuning via 5-fold stratified cross-validation (`RandomizedSearchCV` optimizing `ROC AUC`):

| Model | Test Accuracy | Test ROC AUC | Notes |
| :--- | :---: | :---: | :--- |
| **Naive Baseline** (Predict No Churn) | 73.46% | 0.5000 | Majority-class benchmark |
| **Logistic Regression** (L2 + Scaling) | 80.55% | 0.8419 | Interpretable linear benchmark |
| **Tuned Gradient Boosting** | **80.27%** | **0.8440** | Best ranking performance (`ROC AUC`) |

### Key Insights
* **Top Churn Drivers (SHAP):** Month-to-month contracts, short customer tenure, fiber-optic internet service, and lack of tech support/online security push predicted churn risk highest.
* **Segment Performance:** Two-year contract holders are predicted with **~94% accuracy**, whereas **Fiber Optic** subscribers exhibit a higher False Negative Rate (FNR), signaling an opportunity to incorporate real-time support ticket or usage telemetry in future iterations.

### Visual Diagnostics
* `figures/01_calibration_curve.png` — Reliability diagram comparing predicted vs. observed churn frequencies
* `figures/02_shap_waterfall_confident_churn.png` — Local SHAP breakdown for a high-risk subscriber
* `figures/03_shap_waterfall_confident_loyal.png` — Local SHAP breakdown for a retained subscriber
* `figures/04_shap_waterfall_ambiguous.png` — Local SHAP breakdown near the `0.50` decision boundary

---

## 4. Tech Stack & Tools

* **Language:** Python 3
* **Data & ML:** `pandas`, `numpy`, `scikit-learn` (`ColumnTransformer`, `Pipeline`, `GradientBoostingClassifier`, `RandomizedSearchCV`, `calibration_curve`)
* **Explainability & Visualization:** `shap`, `matplotlib`
* **Environment:** Google Colab / Jupyter Notebook

---

## 5. Repository Structure

```text
├── PhucHoang_milestone3.ipynb   # Main end-to-end modeling, calibration & SHAP notebook
├── PhucHoang_dryrun.pdf         # Executive presentation deck summarizing business framing & ROI
├── figures/                     # Exported calibration and SHAP waterfall plots
├── data/                        # Dataset reference / local copy
└── README.md                    # Project documentation
