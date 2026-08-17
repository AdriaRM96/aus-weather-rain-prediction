# Rainfall Prediction Classifier

Predicting whether it will rain, using historical weather observations from the Melbourne, Australia area.

## Problem Statement

Given a day's weather readings (temperature, humidity, pressure, wind, etc.), can we predict whether it rains? This is framed as a binary classification problem, and evaluated primarily on precision/recall rather than raw accuracy, since rain is the minority class.

## Dataset

- **Source**: [weatherAUS-2.csv](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/_0eYOqji3unP1tDNKWZMjg/weatherAUS-2.csv), daily observations from the Australian Bureau of Meteorology (2008–2017).
- **Scope**: filtered down to three nearby Melbourne-area stations (Melbourne, Melbourne Airport, Watsonia) to keep weather patterns localized and consistent, leaving ~7,500 records.
- Not committed to this repo — see [`data/README.md`](data/README.md) for download instructions.

## Methodology

- **Preprocessing**: dropped rows with missing values, scaled numeric features, one-hot encoded categorical features via a `ColumnTransformer`.
- **Feature engineering**: derived a `Season` feature from the date; reframed the target from "will it rain tomorrow" to "did it rain today" (using yesterday's data) to avoid leaking same-day, full-day-summary features like `Sunshine` and `WindGustSpeed`.
- **Models tried**: `RandomForestClassifier` (tuned via `GridSearchCV` with stratified k-fold CV) and `LogisticRegression` as a baseline comparison.

## Results

The Random Forest was the better-performing model:

| Metric | Random Forest | Logistic Regression |
|---|---|---|
| Test accuracy | 84% | 83% |
| Recall on "rain" (true positive rate) | 51% | 51% |
| Precision on "rain" | 74% | 68% |

`Humidity3pm` was by far the most important predictor, followed by afternoon/morning pressure and sunshine hours.

![Feature Importance](images/feature_importance.png)

Both models catch only about half of actual rain days — a direct effect of the class imbalance (rain occurs on ~24% of days).

## Running Locally

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download the dataset per [`data/README.md`](data/README.md), then:

```bash
jupyter notebook notebooks/rain_prediction_analysis.ipynb
```

## What I'd Improve Next

- Address class imbalance directly (class weighting, SMOTE/resampling) rather than relying on stratification alone.
- Expand the hyperparameter grid and try gradient-boosted models (XGBoost/LightGBM).
- Engineer interaction features (e.g. humidity × pressure trends) or short-term rolling averages.
- Extend beyond the Melbourne-area subset to test generalization across other climates.
