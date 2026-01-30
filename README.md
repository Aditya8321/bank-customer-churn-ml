# Bank Customer Churn Prediction & Retention Impact Analysis

## Overview
This project builds an **end-to-end traditional machine learning pipeline** to predict customer churn in a retail banking context and translate model predictions into **actionable business decisions**.

Beyond classification accuracy, the project emphasizes **decision quality** through lift analysis and a **retention campaign ROI simulator**, demonstrating how churn models are used in real-world data science roles to drive profitability.

---

## Problem Statement
Customer churn represents a direct revenue risk for banks. The goal of this project is to:
1. Accurately predict the probability of customer churn
2. Identify high-risk customers for targeted interventions
3. Quantify the **financial impact** of retention strategies

---

## Dataset
- Bank customer dataset containing demographic, financial, and behavioral features
- Target variable: **Exited** (1 = churned, 0 = retained)

### Key Features
- CreditScore, Age, Tenure, Balance
- Number of products, credit card ownership, activity status
- Geography and Gender (categorical)
- Estimated Salary

Identifier columns (CustomerId, Surname, RowNumber) are excluded from modeling.

---

## Modeling Approach

### Preprocessing
- Missing value imputation (median for numeric, mode for categorical)
- One-hot encoding for categorical variables
- Feature scaling using standardization
- Stratified train–test split to preserve churn rate

### Models Evaluated
- Logistic Regression (baseline)
- Random Forest
- Gradient Boosting (best performing)

### Model Selection
- Primary metric: **ROC-AUC**
- Secondary metrics: PR-AUC, F1-score, Precision, Recall, Brier score

---

## Model Performance (Test Set)

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Brier |
|-----|--------|--------|----|-----------|--------|--------|
| **Gradient Boosting** | **0.86** | **0.71** | **0.63** | 0.64 | 0.63 | **0.10** |
| Random Forest | 0.86 | 0.69 | 0.62 | 0.61 | 0.63 | 0.11 |
| Logistic Regression | 0.77 | 0.48 | 0.51 | 0.45 | 0.58 | 0.13 |

Gradient Boosting achieved the best overall discrimination and probability calibration.

---

## Lift & Targeting Effectiveness

Lift analysis evaluates how well the model prioritizes churn risk compared to random selection.

| Target Segment | Churners Captured | Capture Rate | Lift |
|---------------|------------------|--------------|------|
| Top 5% | 91 / 407 | 22.4% | **4.47×** |
| Top 10% | 168 / 407 | **41.3%** | **4.13×** |
| Top 20% | 255 / 407 | 62.7% | 3.13× |

**Key Insight:** Targeting just the top 10% highest-risk customers captures over **40% of all churners**, making interventions highly efficient.

---

## Retention ROI Simulation

A business-facing **retention impact simulator** converts churn probabilities into expected financial outcomes.

### Assumptions
- Retention campaign reduces churn probability by **25%** for targeted customers
- Contact cost: **$8 per customer**
- Profit saved per retained customer: **$120**

### Results

| Target % | Net Profit ($) | ROI |
|--------|---------------|-----|
| **5%** | **$1,903** | **2.38×** |
| 10% | $3,177 | 1.99× |
| 20% | $4,180 | 1.31× |

**Key Insight:** The highest ROI is achieved by targeting a **small, high-risk segment**, illustrating diminishing returns as targeting expands.

---

## Key Takeaways
- Traditional ML models can achieve strong churn discrimination (**ROC-AUC 0.86**) on structured banking data
- Lift analysis is critical for translating predictive accuracy into operational decisions
- Optimal business outcomes are driven by **precision targeting**, not maximum coverage
- Integrating ML outputs with financial assumptions enables direct estimation of campaign ROI

---

## Project Structure
bank-churn-ml/
configs/
data/
outputs/
scripts/
src/

---

## How to Run

1. Place dataset at:


data/raw/Churn_Modelling.csv


2. Install dependencies and run training:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m scripts.train
```
Outputs (metrics, plots, ROI tables) are saved under the outputs/ directory.

Conclusion

This project demonstrates how traditional machine learning models can be operationalized for decision-making and profitability, bridging the gap between predictive performance and real-world business impact — a core requirement for data science roles.