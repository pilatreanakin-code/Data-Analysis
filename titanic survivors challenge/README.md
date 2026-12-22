# Titanic survival prediction

Notebook for the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic): explore the data, build features, compare two models and write a submission file.

## Results

| Model | 5-fold CV accuracy |
|---|---|
| Logistic regression | 0.829 ± 0.016 |
| Random forest (used for the submission) | 0.829 ± 0.019 |

The two models score the same in cross-validation, so the random forest is not a real improvement here.

What the data shows:

- 74% of women survived, against 19% of men.
- Survival drops with class: 63% in 1st, 47% in 2nd, 24% in 3rd.
- Passengers with the title `Master` (young boys) survived 57% of the time, against 16% for `Mr`.
- Families of 2 to 4 did better than people travelling alone (30%) or in groups of 5 or more.
- The random forest relies most on the title `Mr` and on sex, then on fare and class.

The statsmodels logit in the notebook does not converge, because `FamilySize` is an exact sum of `SibSp` and `Parch` and the titles overlap with sex. Its coefficients for those variables should not be interpreted.

## Files

- `notebooks/titanic_survival_prediction.ipynb`: the full pipeline, with outputs.
- `output/`: charts and `kaggle_submission.csv` (418 predictions).
- `models/titanic_rf_model.joblib`: the trained random forest, saved with scikit-learn 1.8.0. `model_info.json` has its parameters and feature importances.

## Method

- **Features:** title taken from the name, family size, travelling alone, deck letter from the cabin, age and fare bins.
- **Missing values:** age gets the median for the passenger's title, port gets the most common value, fare gets the median.
- **Models:** logistic regression (statsmodels for the summary, scikit-learn for cross-validation) and a random forest with 200 trees and a maximum depth of 6.

## Running

From this folder:

```
pip install -r requirements.txt
```

Download `train.csv` and `test.csv` from [Kaggle](https://www.kaggle.com/competitions/titanic/data) into a `data/` folder here, then:

```
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/titanic_survival_prediction.ipynb
```

The notebook writes `submission.csv` and its charts to `output/`. The committed copies have slightly different names, such as `kaggle_submission.csv` and `eda_survival_rates.png`. It does not save the model file.
