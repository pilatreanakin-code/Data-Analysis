# Credit Card Approval — Delinquency Prediction

Logistic regression model predicting whether a credit card applicant will become a bad client (60+ days past due), built as a group assignment for an Applied Business Statistics course.

## Dataset

[Credit Card Approval Prediction — Kaggle](https://www.kaggle.com/datasets/rikdifos/credit-card-approval-prediction/data)

Two files are required (place them in the same folder as the script):

| File | Contents |
|---|---|
| `application_record.csv` | One row per applicant — demographics, income, family info |
| `credit_record.csv` | Monthly repayment status per applicant |

## Model overview

| Step | Detail |
|---|---|
| Target | Binary: bad client = ever 60+ days past due (STATUS 2–5) |
| Features | Age, employment, income, family size, gender, car/realty ownership, education, marital status |
| Algorithm | Logistic regression (`statsmodels.Logit`) |
| Split | Stratified 60 / 20 / 20 (train / validation / test) |
| Threshold | Youden's J optimum on validation set (not default 0.5) |

## Results

- AUC is 0.551 on the test set (0.607 on training, 0.532 on validation), only slightly better than chance. The features are demographic and financial, with no credit history.
- Only 1.69% of the 36,457 applicants are bad clients, so the default 0.5 threshold flags nobody.
- With the threshold chosen on the validation set (0.020), the model catches 43 of the 123 bad clients in the test set (35%) and wrongly flags 27% of the good ones.

## Requirements

```
pandas
numpy
matplotlib
seaborn
statsmodels
scikit-learn
```

Install with:

```bash
pip install pandas numpy matplotlib seaborn statsmodels scikit-learn
```

## Usage

```bash
python credit_approval_model.py
```

The script prints the full model summary, AUC scores, and confusion matrices, and saves three figures to the current directory: `fig_roc.png`, `fig_confusion.png`, `fig_coefs.png`.

## Report

See `Report.pdf` for the full write-up including methodology, visualisations, and interpretation.
