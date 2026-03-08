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
cd "Debtor Risk Assessment & Credit Limit Predictor"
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
cd "Debtor Risk Assessment & Credit Limit Predictor"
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

## Author

**Sabin Neupane**
