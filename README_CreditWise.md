# CreditWise — Loan Approval Prediction

A machine-learning classification project that predicts whether a loan application is likely to be approved (`1`) or rejected (`0`) using applicant, financial, employment, credit, and loan information.

> **Project type:** Binary classification  
> **Notebook:** `Credit_Wise.ipynb`  
> **Target column:** `Loan_Approved`

## Problem

Manual loan application reviews can be slow and inconsistent. CreditWise explores how historical applicant data can be used to support an initial loan-risk assessment by identifying patterns associated with past approval decisions.

The model output should be treated as **decision support**, not as an automatic or final lending decision. Real lending systems require human review, explainability, privacy safeguards, fairness testing, and regulatory compliance.

## Dataset

Each row represents a loan applicant. The dataset contains the following fields:

| Column | Description |
|---|---|
| `Applicant_ID` | Unique applicant identifier (removed before modelling) |
| `Applicant_Income` | Applicant's monthly income |
| `Coapplicant_Income` | Co-applicant's monthly income |
| `Employment_Status` | Salaried, self-employed, or business |
| `Age` | Applicant age |
| `Marital_Status` | Married or single |
| `Dependents` | Number of dependents |
| `Credit_Score` | Credit bureau score |
| `Existing_Loans` | Number of existing loans |
| `DTI_Ratio` | Debt-to-income ratio |
| `Savings` | Savings balance |
| `Collateral_Value` | Value of collateral |
| `Loan_Amount` | Requested loan amount |
| `Loan_Term` | Loan duration in months |
| `Loan_Purpose` | Home, education, personal, or business |
| `Property_Area` | Urban, semi-urban, or rural |
| `Education_Level` | Applicant's education level |
| `Gender` | Applicant gender |
| `Employer_Category` | Government, private, or self-employed |
| `Loan_Approved` | Target: `1` approved, `0` rejected |

**Dataset setup:** The original notebook reads `loan_approval_data.csv` from a local Windows path. Place the dataset in the project directory (or update the path in the notebook) before running it. The dataset itself is not included in this repository unless you have permission to redistribute it.

## Workflow

1. **Data inspection:** Review columns, data types, summary statistics, samples, and missing values.
2. **Missing-value treatment:** Impute numerical columns using the mean and categorical columns using the most frequent value.
3. **Exploratory data analysis:** Examine approval distribution, applicant demographics, income distributions, and relationships involving income, credit score, DTI ratio, and savings.
4. **Feature preparation:**
   - Remove `Applicant_ID`.
   - Label-encode `Education_Level` and the target.
   - One-hot encode selected categorical fields.
   - Inspect correlations with the target.
5. **Train/test split:** Use an 80/20 split with `random_state=42`.
6. **Scaling:** Apply `StandardScaler` to the training and test features.
7. **Model training and evaluation:** Train Logistic Regression, K-Nearest Neighbors, and Gaussian Naive Bayes; compare precision, recall, accuracy, F1-score, and confusion matrices.
8. **Feature engineering experiment:** Create `DTI_Ratio_sq`, `Credit_Score_sq`, and `Applicant_Income_log`, then evaluate a revised Gaussian Naive Bayes setup.

## Models and recorded results

The following values are recorded in the notebook's existing outputs for its 80/20 test split:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 86.50% | 78.33% | 77.05% | 77.69% |
| K-Nearest Neighbors (k=5) | 76.00% | 62.75% | 52.46% | 57.14% |
| Gaussian Naive Bayes | 86.50% | 80.36% | 73.77% | 76.92% |
| Gaussian Naive Bayes (feature-engineering experiment) | 86.50% | 80.36% | 73.77% | 76.92% |

These are results from the notebook run, not a guarantee of performance on new applicants. The feature-engineering experiment has the same recorded metrics as the initial Naive Bayes run.

## Tech stack

- Python
- Jupyter Notebook
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn

## Run locally

1. Clone this repository.
2. Create and activate a Python environment.
3. Install the dependencies.
4. Put `loan_approval_data.csv` in the project folder, if you are permitted to use/share it.
5. Update the CSV path in `Credit_Wise.ipynb` if necessary.
6. Open and run the notebook.

```bash
git clone https://github.com/<your-username>/creditwise-loan-approval-prediction.git
cd creditwise-loan-approval-prediction

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

## Limitations and possible improvements

- The notebook imputes missing values and encodes categorical data before the train/test split. This can introduce information leakage. A stronger version should put imputation, encoding, scaling, and modelling inside a Scikit-learn `Pipeline`/`ColumnTransformer` fitted only on training data.
- Use a stratified split and cross-validation, and compare models using class-specific precision, recall, F1-score, ROC-AUC, and PR-AUC where appropriate.
- Tune model hyperparameters and validate on a separate holdout set.
- Assess fairness and disparate error rates across relevant groups. Do not use protected attributes as a basis for discriminatory lending decisions.
- Add explainability, calibration, monitoring, secure data handling, and human review before any real-world use.
- This repository documents an educational ML experiment; it is not a production lending or credit-scoring service.

## Repository contents

```text
creditwise-loan-approval-prediction/
├── Credit_Wise.ipynb
├── loan_approval_data.csv    # optional; only if redistribution is permitted
└── README.md
```

## Author

**Sparsh Anand**  
B.Tech — Computer Science and Engineering  
[LinkedIn](<your-linkedin-url>) · [GitHub](https://github.com/<your-username>)
