# Data-Analysis

Two classification projects in Python, both on public Kaggle datasets.

| Folder | What it is |
|---|---|
| `credit-card-approval-model` | Logistic regression that predicts which credit card applicants fall 60+ days behind on payments. University group assignment, with a written report. |
| `titanic survivors challenge` | Notebook for the Kaggle Titanic competition: exploration, feature engineering, logistic regression and random forest. |

The credit model is a weak predictor (test AUC 0.55), which is part of what the report discusses. On Titanic, both models reach about 83% accuracy in 5-fold cross-validation.

## Running

Python 3.10+.

```
git clone https://github.com/pilatreanakin-code/Data-Analysis.git
cd Data-Analysis
pip install pandas numpy matplotlib seaborn statsmodels scikit-learn notebook ipykernel
```

The datasets are not in the repo. Download them from Kaggle and put them where each project's README says:

- [Credit Card Approval Prediction](https://www.kaggle.com/datasets/rikdifos/credit-card-approval-prediction/data)
- [Titanic](https://www.kaggle.com/competitions/titanic/data)

## Stack

pandas, numpy, statsmodels, scikit-learn, matplotlib, seaborn, Jupyter.

## License

MIT, see [LICENSE](LICENSE).
