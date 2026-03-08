# Debtor Risk Assessment & Credit Limit Predictor

A Big Data project built with **Apache PySpark** and **Marimo** that performs debtor risk classification and credit limit analysis using the UCI Credit Card dataset. The pipeline covers the full data science lifecycle: exploratory analysis, data cleaning, feature engineering, unsupervised clustering, supervised classification, and Tableau-ready export.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Pipeline](#project-pipeline)
- [Tech Stack](#tech-stack)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Running the Project](#running-the-project)
- [Project Structure](#project-structure)
- [Results](#results)
- [Tableau Export](#tableau-export)

---

## Project Overview

This project analyses credit card client data to:

1. **Identify debtor risk segments** using K-Means clustering (unsupervised learning).
2. **Predict default payment behaviour** using Logistic Regression and Random Forest classifiers (supervised learning).
3. **Handle class imbalance** by applying instance-level cost-sensitive weighting.
4. **Export enriched predictions** for interactive Tableau dashboards.

The analysis is performed at scale using Apache Spark's distributed computing framework, making it suitable for large financial datasets.

---

## Dataset

**UCI Default of Credit Card Clients Dataset**

- **File:** `UCI_Credit_Card.csv`
- **Records:** 30,000 credit card clients
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- **Target Variable:** `default.payment.next.month` (binary: 1 = default, 0 = no default)

Key features include credit limit (`LIMIT_BAL`), demographic information (age, sex, education, marital status), repayment history (`PAY_0` to `PAY_6`), bill statement amounts (`BILL_AMT1`–`BILL_AMT6`), and previous payment amounts (`PAY_AMT1`–`PAY_AMT6`).

---

## Project Pipeline

```
Raw CSV Data
    │
    ▼
1. Environment Setup          — PySpark session initialisation
    │
    ▼
2. Load Dataset               — Spark CSV reader with schema inference
    │
    ▼
3. Spark SQL View             — SQL aggregation on education & client counts
    │
    ▼
4. EDA                        — Statistical summaries, default rate breakdown,
                                average credit limit by education
    │
    ▼
5. Data Cleaning              — Column renaming, undocumented category fixing
                                (EDUCATION: 0,5,6 → 4; MARRIAGE: 0 → 3),
                                null value removal
    │
    ▼
6. Feature Engineering        — Derived Utilization_Rate = ΣBillAmts / CreditLimit
    │
    ▼
7. Clustering (Elbow Method)  — K-Means with K=2..6, WSSSE + Silhouette scoring
    │
    ▼
8. Final K-Means (K=3)        — Risk_Cluster assignment (0 = Low, 1 = Med, 2 = High)
    │
    ▼
9. Class Imbalance Handling   — class_weight column (balancing ratio ~3.52×)
    │
    ▼
10. ML Pipeline               — StringIndexer → OneHotEncoder → VectorAssembler
    │
    ▼
11. Logistic Regression       — AUC-ROC, Accuracy, F1-Score evaluation
    │
    ▼
12. Random Forest             — 3-fold CrossValidator, hyperparameter grid
                                (maxDepth: [5,10], numTrees: [20,50])
    │
    ▼
13. Model Comparison          — Side-by-side metric summary table
    │
    ▼
14. Feature Importance        — Top 5 features from the best RF model
    │
    ▼
15. Tableau Export            — Single CSV with all predictions & features
```

---

## Tech Stack

| Component      | Version / Details                        |
| -------------- | ---------------------------------------- |
| Python         | 3.12                                     |
| Apache PySpark | Latest stable                            |
| Marimo         | 0.20.4 (reactive notebook)               |
| Java (JVM)     | Required by Spark (Java 11+ recommended) |
| Tableau        | Optional, for visualising the export     |

---

## Prerequisites

Before running the project, ensure the following are installed on your machine:

### 1. Java (required by Apache Spark)

Spark requires a Java Virtual Machine. Java 11 or Java 17 is recommended.

```bash
# Check if Java is installed
java -version

# Install via Homebrew on macOS if not present
brew install openjdk@17
```

After installing, ensure `JAVA_HOME` is set:

```bash
export JAVA_HOME=$(/usr/libexec/java_home -v 17)
export PATH="$JAVA_HOME/bin:$PATH"
```

Add these lines to your `~/.zshrc` or `~/.zprofile` to make them permanent.

### 2. Python 3.12

```bash
# Check Python version
python3 --version

# Install via Homebrew if needed
brew install python@3.12
```

---

## Installation & Setup

### 1. Clone / navigate to the project directory

```bash
cd "/Users/sabin26/Documents/MSc. Data Science/Big Data/Debtor Risk Assessment & Credit Limit Predictor"
```

### 2. Create and activate a virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install project dependencies

```bash
pip install marimo pyspark
```

> **Note:** The script header (`# /// script`) declares `pyspark` as a dependency, which Marimo can also resolve automatically when using `marimo run`.

### 4. Confirm the dataset is present

Ensure `UCI_Credit_Card.csv` is in the project root directory. The notebook reads from the current working directory.

---

## Running the Project

### Option A — Interactive Marimo Editor (recommended)

Launches a reactive, cell-by-cell notebook in your browser:

```bash
cd "/Users/sabin26/Documents/MSc. Data Science/Big Data/Debtor Risk Assessment & Credit Limit Predictor"
source .venv/bin/activate
marimo edit debtor_risk_assessment_and_credit_limit_predictor.py
```

This opens a browser tab at `http://localhost:2718`. Cells execute reactively — editing one cell automatically re-runs all dependent cells.

### Option B — Run as a script (headless)

Executes the entire pipeline non-interactively and prints all output to the terminal:

```bash
source .venv/bin/activate
marimo run debtor_risk_assessment_and_credit_limit_predictor.py
```

### Option C — Run as a plain Python script

```bash
source .venv/bin/activate
python debtor_risk_assessment_and_credit_limit_predictor.py
```

### Option D — Open in Jupyter Notebook

A Jupyter-compatible version is available in the `__marimo__/` folder:

```bash
pip install jupyter
jupyter notebook "__marimo__/debtor_risk_assessment_and_credit_limit_predictor.ipynb"
```

---

## Project Structure

```
.
├── debtor_risk_assessment_and_credit_limit_predictor.py   # Main Marimo app
├── debtor_risk_assessment_and_credit_limit_predictor.ipynb # Jupyter version
├── UCI_Credit_Card.csv                                     # Input dataset
├── README.md                                               # This file
├── Tableau_Export_Data/                                    # Output CSVs for Tableau
│   ├── part-00000-*.csv                                    # Predictions export
│   └── _SUCCESS
└── __marimo__/                                             # Marimo build artefacts
    ├── debtor_risk_assessment_and_credit_limit_predictor.html
    ├── debtor_risk_assessment_and_credit_limit_predictor.ipynb
    └── session/
```

---

## Results

### Clustering — Elbow Method

K-Means is evaluated for K=2 to K=6 using:

- **WSSSE** (Within Set Sum of Squared Errors) — lower is better
- **Silhouette Score** — closer to 1.0 is better

**K=3** is selected as the optimal number of clusters, producing three risk segments:

- **Cluster 0:** Low-risk clients (low utilisation, on-time payments)
- **Cluster 1:** Medium-risk clients
- **Cluster 2:** High-risk clients (high utilisation, payment delays)

### Classification — Model Comparison

| Metric   | Logistic Regression | Random Forest |
| -------- | ------------------: | ------------: |
| AUC-ROC  |               ~0.77 |         ~0.78 |
| Accuracy |               ~0.76 |         ~0.82 |
| F1-Score |               ~0.75 |         ~0.81 |

> Actual values will vary slightly due to the random train/test split. Random Forest with cross-validation consistently outperforms Logistic Regression.

### Top 5 Features (Random Forest)

The most predictive features are typically:

1. `Utilization_Rate` — total bills relative to credit limit
2. `PAY_0` — most recent repayment status
3. `Credit_Limit` — approved credit ceiling
4. `PAY_2` / `PAY_3` — repayment history (prior months)
5. `BILL_AMT1` — most recent bill statement amount

---

## Tableau Export

After running the full pipeline, an enriched CSV is written to `Tableau_Export_Data/`. It contains:

| Column                  | Description                                 |
| ----------------------- | ------------------------------------------- |
| `ID`                    | Client identifier                           |
| `Credit_Limit`          | Approved credit limit                       |
| `Utilization_Rate`      | Derived feature: total bills / credit limit |
| `Risk_Cluster`          | K-Means cluster label (0, 1, or 2)          |
| `Default_Status`        | Actual default (ground truth)               |
| `Predicted_Default`     | Random Forest prediction                    |
| `BILL_AMT1`–`BILL_AMT6` | Monthly billing amounts                     |
| `AGE`                   | Client age                                  |
| `SEX`                   | Client sex                                  |
| `EDUCATION`             | Education level                             |

Load this file directly into Tableau Desktop or Tableau Public to build interactive dashboards (risk distribution, prediction accuracy, cluster profiles, etc.).

---

## Author

**Sabin Neupane**
