# Pakistan Real Estate Valuation Engine

A data science and machine learning project focused on analyzing Pakistan's real estate market and predicting property prices through statistical analysis, regression models, and an interactive web dashboard.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://pakistan-real-estate-valuation.streamlit.app/)

## Project Overview

This project aims to bring transparency to Pakistan's real estate market by providing data-driven property price estimates based on location, property type, area, bedrooms, and bathrooms.

## Objectives

- Perform exploratory data analysis (EDA).
- Handle missing values, duplicate records, and outliers.
- Identify the major factors influencing property prices.
- Train and compare Multiple Linear Regression and KNN models.
- Optimize KNN using 5-fold cross-validation.
- Develop an interactive property valuation dashboard.
- Deploy the application using Streamlit Community Cloud.

## Dataset

**Source:** Zameen.com Property Data Pakistan

**Dataset:** [Kaggle](https://www.kaggle.com/datasets/huzzefakhan/zameencom-property-data-pakistan)

### Key Features

- City
- Province
- Location
- Property Type
- Area
- Bedrooms
- Bathrooms
- Price (PKR)

**Target Variable:** Property Price (PKR)

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning |
| Jupyter Notebook | Data exploration |
| Streamlit | Web application |
| Git & GitHub | Version control |

## Project Structure

```text
pakistan-real-estate-valuation/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_data_inspection.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_exploratory_data_analysis.ipynb
├── src/
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluation_plots.py
│   ├── feature_engineering.py
│   ├── knn.py
│   ├── model_evaluation.py
│   ├── preprocessing.py
│   └── train_models.py
├── models/
├── reports/
│   ├── figures/
│   └── metrics/
├── tests/
│   ├── test_feature_engineering.py
│   ├── test_model_evaluation.py
│   ├── test_preprocessing.py
│   └── test_train_models.py
├── .streamlit/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Methodology

1. Data collection
2. Data cleaning and preprocessing
3. Outlier detection using IQR
4. Exploratory data analysis
5. Feature engineering and scaling
6. Model training
7. Hyperparameter tuning
8. Model evaluation
9. Dashboard development
10. Deployment

## Machine Learning Models

- Multiple Linear Regression
- K-Nearest Neighbors (KNN) Regression

### Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

## Installation

From the repository root, create and activate a Python 3.13 virtual environment,
then install the project dependencies.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Method 1 — Manual Download

Download the ZIP from [Zameen.com Property Data Pakistan on Kaggle](https://www.kaggle.com/datasets/huzzefakhan/zameencom-property-data-pakistan).
Extract `Property.csv` directly to `data/raw/Property.csv`. The inspection
notebook can also read `data/raw/Property_with_Feature_Engineering.csv` if you
extract it. The pipeline uses `Property.csv`.

```bash
python -m src.preprocessing
```

### Method 2 — KaggleHub

Install KaggleHub and run the pipeline with `--download`. KaggleHub extracts the
dataset to its local cache (`~/.cache/kagglehub/` by default, or the directory set
by `KAGGLEHUB_CACHE`). The pipeline reads `Property.csv` from the versioned
directory KaggleHub returns. This public dataset can be downloaded without
authentication. [KaggleHub documentation](https://github.com/Kaggle/kagglehub#usage)

```bash
python -m pip install "kagglehub>=1,<2"
python -m src.preprocessing --download
```

Both methods write `data/processed/cleaned_properties.csv`. The CSV contains
cleaned residential sale listings before imputation or IQR treatment. Run
[the EDA notebook](notebooks/03_exploratory_data_analysis.ipynb) from top to bottom
to analyze that CSV and regenerate the figures in `reports/figures/`.
The preprocessing notebook shows how to split by listing group, fit medians
and Tukey fences on the training partition, and preserve the holdout prices and
rows. The data contains historical asking prices.

To open the notebooks, install JupyterLab with
`python -m pip install jupyterlab` and start it with `python -m jupyterlab`.
In the inspection and preprocessing notebooks, set `use_kagglehub = True` in
the setup cell to use KaggleHub's cache. Run the tests with `python -m pytest`.

### Phase 5 — Feature Engineering

`src.feature_engineering` uses city, neighborhood, property type, area in
square feet, bedrooms, and bathrooms to predict asking price in PKR. City
already determines province in this snapshot. The input list excludes identifiers,
listing metadata, duplicate area representations, coordinates, and target-derived
columns such as price per square foot.

```python
import pandas as pd

from src.feature_engineering import (
    build_feature_pipeline,
    select_features_target,
    split_listings,
    validation_groups,
)

listings = pd.read_csv("data/processed/cleaned_properties.csv")
train, test = split_listings(listings)
X_train, y_train = select_features_target(train)
groups = validation_groups(train)
features = build_feature_pipeline()
```

The seed-42 split targets an 80/20 row ratio while keeping matching listing
attributes together, even if listing IDs, location IDs, dates, or prices differ.
The pipeline median-imputes numeric values, preserves plot room zeros before
scaling, applies `log1p` to area, and uses `StandardScaler`. Sparse one-hot
encoding caps city-scoped neighborhood columns at 128 and pools infrequent
neighborhoods. IQR filtering stays in the exploratory workflow.

### Phase 6 — Model Training

After generating the cleaned CSV and installing the requirements, run:

```bash
python -m src.train_models
```

Training uses the Phase 5 split and the same five group-disjoint folds for both
regressors. Each fold fits a fresh feature pipeline. The KNN search compares
`K = 3, 5, 7, 9, 11, 15, 21, 31` with uniform and distance weights. It reuses
one sparse 31-neighbor search per fold, with the same neighbor-prefix rule in
the saved model for ties. The search runs sequentially on all training rows.
Mean fold RMSE selects the KNN configuration. The Phase 5 test partition is
reserved for Phase 7.

Both regressors are refit on the full training partition and saved with their
preprocessing in `models/linear_regression.joblib` and
`models/knn_regressor.joblib`. The files are ignored by Git because KNN stores
training vectors and asking prices. [The training report](reports/metrics/training_cv.json)
records fold scores, configurations, timings, dependency versions, and artifact
sizes. Use the recorded dependency versions when reloading the pipelines.

### Phase 7 — Model Evaluation and Selection

With the cleaned CSV and both Phase 6 artifacts available, run:

```bash
python -m src.model_evaluation
```

Both fitted models were evaluated on the same 22,252 reserved listings. Batch
time includes preprocessing and prediction on one native thread.

| Model | CV RMSE (PKR) | Test MAE (PKR) | Test MSE (PKR²) | Test RMSE (PKR) | Test R² | Batch time | Artifact size |
|---|---:|---:|---:|---:|---:|---:|---:|
| Multiple Linear Regression | 27,565,127 | 12,446,303 | 8.636 × 10¹⁴ | 29,386,400 | 0.5128 | 0.051 s | 19.0 KiB |
| KNN, K=15, distance weights | 20,302,683 | 6,185,001 | 4.726 × 10¹⁴ | 21,739,515 | 0.7334 | 16.06 s | 919.5 KiB |

**Phase 7 public deployment baseline:** Multiple Linear Regression. Selection used the
lowest training CV RMSE among public-release-eligible pipelines. KNN won the
accuracy comparison but retains 89,532 training vectors and their asking prices.
The verified public copy is `models/best_model.joblib`, with its input schema,
evaluation results, dependency versions, and limitations in
[the model metadata](models/best_model.metadata.json).

Linear Regression returned nonpositive predictions for 13.6% of the holdout.
This motivated the positive-price experiment below. For Community Cloud, use
the Python and dependency versions recorded with the deployed artifact.
[Streamlit deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy),
[scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence).

See [the evaluation report](reports/metrics/test_evaluation.json) for metrics
by city, property type, price band, neighborhood training support, and
anonymized high-error cases. Figures are in `reports/figures/`.

### Production Model Optimization

Run `python -m src.optimize_models` to compare models using the original
training partition. The 22,252 listings from the Phase 7 benchmark are excluded.
Five-fold grouped CV on 70,783 development listings ranks the candidates by mean
RMSE. A separate group split of 18,749 original training listings assesses the
selected specification alongside the original algorithms. The KNN configuration
was inherited from Phase 6, where it was tuned on the larger training partition.

| Model | Development CV RMSE | Internal MAE | Internal RMSE | Internal R² | Nonpositive estimates |
|---|---:|---:|---:|---:|---:|
| Linear Regression (PKR target) | PKR 27.48M | PKR 12.41M | PKR 28.05M | 0.5306 | 2,839 |
| KNN, K=15, distance weights | PKR 19.95M | PKR 6.44M | PKR 22.19M | 0.7063 | 0 |
| Histogram gradient boosting, Gamma loss | PKR 19.66M | PKR 6.10M | PKR 20.71M | 0.7442 | 0 |

The selected model uses Gamma loss with a log link to produce positive prices.
Among the 682 internal assessment listings asking at least PKR 10 crore, RMSE
fell from PKR 127.05M to PKR 96.44M against Linear Regression. The selected
model still underestimated those listings by PKR 32.22M on average.
Log-target Linear Regression and Ridge produced positive values but extrapolated
poorly on extreme-area listings. See the [optimization report](reports/metrics/model_optimization.json)
for the full candidate comparison, error breakdown, and timings.

The new [production pipeline](models/production_model.joblib) was refit on all
89,532 original training listings. The [production metadata](models/production_model.metadata.json)
records the schema, configuration, dependency versions, and release audit.
Use the recorded environment on Community Cloud and call the validated
prediction API:

```python
from src.prediction import load_production_model, predict_prices

model = load_production_model()
prices_pkr = predict_prices(model, listings_df)
```

Pass a DataFrame with `city`, `location`, `property_type`, `area_sqft`,
`bedrooms`, and `baths`. The API requires an observed city and property type
and a measured positive area. The model can handle an unfamiliar neighborhood
or missing room counts. Invalid inputs or outputs raise an error. Use fresh,
later-period listings for current-market validation.

### Phase 8 — Streamlit Dashboard

From the repository root, install the requirements in a Python 3.13 environment
and start the app.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard uses the checked-in production Joblib pipeline, metadata, and
aggregate market summary. It starts without downloading or reading the raw or
cleaned CSV. **Property Valuation** offers city-specific neighborhood selection.
**Market Analytics** provides interactive market comparisons. **About** includes
the Phase 7.1 internal assessment and the separately labeled Phase 6 tuning chart.

For Streamlit Community Cloud, select this repository, branch
`release/production-readiness`, and `app.py` as the main file. Set the Python
version to 3.13 in Advanced settings; the production artifact requires the
scikit-learn version pinned in `requirements.txt`. No secrets are required.

Porcelain & Indigo is the light design. Use **Theme** in Streamlit’s app menu
to choose **Light**, **Dark**, or **System**.

Valuations describe asking prices for August 2018 to August 2019. The dashboard
uses 272.25 sq ft per Marla and 5,445 sq ft per Kanal. When the entered area
falls outside the central training range for the selected city and property
type, the result includes a coverage warning. Residential plots are outside
the model’s training coverage.

To regenerate the [market summary](reports/dashboard/market_summary.json)
locally, run `python -m src.build_dashboard_data` with the matching cleaned CSV.
Published distributions contain grouped counts and omit cells with fewer than
10 listings. The dashboard exposes no listing-level rows.

See the [desktop and mobile screenshots](reports/screenshots/) for both
themes and the [previous design](reports/screenshots/before/).
