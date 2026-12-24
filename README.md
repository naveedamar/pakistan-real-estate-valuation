# Pakistan Real Estate Valuation Engine

A machine learning-powered platform for estimating historical residential property prices and exploring Pakistan's real estate market through interactive data analytics.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://pakistan-real-estate-valuation.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)

## Overview

The Pakistan Real Estate Valuation Engine combines statistical analysis, machine learning, and interactive visualizations to provide data-driven residential property price estimates.

Built using historical property listings, the platform explores pricing patterns across five Pakistani cities and compares multiple regression algorithms to identify a suitable prediction model.

## Features

- Residential property price estimation
- City-specific neighborhood selection
- Multiple property types and area measurement units
- Interactive historical market analytics
- Machine learning model comparison
- Responsive light and dark themes
- Validated prediction pipeline

## Dataset

[Zameen.com Property Data Pakistan — Kaggle](https://www.kaggle.com/datasets/huzzefakhan/zameencom-property-data-pakistan)

| Attribute | Details |
|---|---|
| Cleaned listings | 111,784 |
| Training records | 89,532 |
| Reserved test records | 22,252 |
| Data period | August 2018 – August 2019 |
| Target variable | Historical asking price (PKR) |
| Problem type | Supervised learning — Regression |

### Supported Cities

Karachi, Lahore, Islamabad, Rawalpindi, and Faisalabad.

### Input Features

| Feature | Description |
|---|---|
| City | Property's metropolitan area |
| Location | Neighborhood or locality |
| Property type | Residential property category |
| Area | Property size in square feet |
| Bedrooms | Number of bedrooms |
| Bathrooms | Number of bathrooms |

## Machine Learning

Three regression algorithms were implemented and compared:

- Multiple Linear Regression
- K-Nearest Neighbors (KNN)
- Histogram Gradient Boosting

### Model Performance

| Model | CV RMSE | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Multiple Linear Regression | PKR 27.48M | PKR 12.41M | PKR 28.05M | 0.5306 |
| KNN Regression | PKR 19.95M | PKR 6.44M | PKR 22.19M | 0.7063 |
| **Histogram Gradient Boosting** | **PKR 19.66M** | **PKR 6.10M** | **PKR 20.71M** | **0.7442** |

MAE, RMSE, and R² are measured on the same internal assessment partition of 18,749 listings. CV RMSE is obtained from five-fold grouped cross-validation on the development partition.

Histogram Gradient Boosting with Gamma loss was selected for deployment because of its stronger performance, positive price estimates, and lightweight model artifact.

Detailed results are available in [evaluation reports](reports/metrics/).

## Architecture

```mermaid
flowchart TD
    A[Raw Property Data] --> B[Data Preprocessing]
    B --> C[Exploratory Data Analysis]
    B --> D[Feature Engineering]
    D --> E[Model Training]
    E --> F[Evaluation and Optimization]
    F --> G[Production Model]
    G --> H[Prediction Engine]
    C --> I[Market Analytics]
    H --> J[Streamlit Dashboard]
    I --> J
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, SciPy |
| Visualization | Matplotlib, Seaborn |
| Development | Jupyter Notebook |
| Frontend | Streamlit |
| Model Persistence | Joblib |
| Testing | Pytest |
| Deployment | Streamlit Community Cloud |
| Version Control | Git, GitHub |

## Project Structure

```text
pakistan-real-estate-valuation/
├── .streamlit/             # Application configuration
├── data/
│   ├── raw/                # Original dataset
│   └── processed/          # Cleaned dataset
├── models/                 # Trained models and metadata
├── notebooks/              # Data exploration and preprocessing
├── reports/
│   ├── dashboard/          # Aggregated market data
│   ├── figures/            # Statistical visualizations
│   ├── metrics/            # Model evaluation results
│   └── screenshots/        # Application screenshots
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── knn.py
│   ├── train_models.py
│   ├── model_evaluation.py
│   ├── evaluation_plots.py
│   ├── optimize_models.py
│   ├── prediction.py
│   ├── build_dashboard_data.py
│   ├── dashboard_data.py
│   ├── dashboard_charts.py
│   ├── dashboard.py
│   └── dashboard.css
├── tests/                  # Automated tests
├── app.py                  # Application entry point
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### Installation

Python 3.13 is recommended for compatibility with the trained model.

```bash
git clone https://github.com/naveedamar/pakistan-real-estate-valuation.git
cd pakistan-real-estate-valuation

python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Run the Application

```bash
python -m streamlit run app.py
```

The application uses the bundled production model and aggregated market data. Downloading the original dataset or retraining the model is not required to run the dashboard.

## Reproducing the Machine Learning Pipeline

### Dataset Setup

Choose either of the following methods.

**Option 1 — Manual Download**

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/huzzefakhan/zameencom-property-data-pakistan).
2. Extract `Property.csv` into `data/raw/`.
3. Run preprocessing.

```bash
python -m src.preprocessing
```

**Option 2 — KaggleHub**

```bash
python -m pip install "kagglehub>=1,<2"
python -m src.preprocessing --download
```

Both methods generate:

```text
data/processed/cleaned_properties.csv
```

### Model Training and Evaluation

```bash
python -m src.train_models
python -m src.model_evaluation
python -m src.optimize_models
```

The training pipeline uses grouped data splitting, categorical encoding, numerical feature transformations, and five-fold cross-validation to reduce data leakage and support reproducible evaluation.

### Exploratory Data Analysis

```bash
python -m pip install jupyterlab
python -m jupyterlab
```

Open the notebooks in `notebooks/` to explore dataset inspection, preprocessing, and statistical analysis.

### Regenerate Market Analytics

```bash
python -m src.build_dashboard_data
```

### Testing

```bash
python -m pytest
```

## Application

The dashboard consists of three main sections:

- **Property Valuation** — Generate property price estimates from user inputs.
- **Market Analytics** — Explore historical property pricing trends and distributions.
- **About** — Review the project methodology, model performance, and limitations.

View the [application screenshots](reports/screenshots/).

## Deployment

The application is hosted on Streamlit Community Cloud.

**Live application:** https://pakistan-real-estate-valuation.streamlit.app/

| Configuration | Value |
|---|---|
| Branch | `main` |
| Entry point | `app.py` |
| Python version | 3.13 |
| Production model | `models/production_model.joblib` |

No credentials or external database are required to run the application.

## Limitations

- The dataset contains historical advertised asking prices, not verified transaction prices or current market values.
- Predictions are limited to supported cities and residential property types.
- Residential plots are not supported.
- High-value or uncommon properties may have larger prediction errors.

The application is intended for academic, analytical, and research purposes rather than official property appraisal.