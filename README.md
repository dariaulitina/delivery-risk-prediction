# Delivery Risk Prediction with Customer Segmentation

A ML-project for predicting delivery delays at order placement and evaluating whether customer segmentation improves classification performance.

## Data

Two historical datasets containing customer profiles and order records were provided. Features include shipping mode, product category, order price and time, customer coordinates, purchase frequency, sales, discounts and returns. The binary target indicates whether an order was delivered late.

The datasets are not included in this repository. The original data-loading links are retained in the notebook.

## Methodology

- Data quality checks, exploratory analysis and geographic anomaly filtering.
- Customer-grouped train, validation and test splits using `GroupShuffleSplit`.
- Dummy classifier, logistic regression and CatBoost baselines.
- Geographic and behavioral K-Means clustering (four and five clusters, respectively).
- Cluster labels and distances to centroids as additional features.
- Optuna hyperparameter optimization and a cluster-count experiment.
- Held-out test evaluation, confusion matrix and SHAP feature importance.

## Results

| Model | Validation ROC-AUC without clustering | Validation ROC-AUC with clustering |
|---|---:|---:|
| Dummy classifier | 0.5000 | 0.5000 |
| Logistic regression | 0.7338 | 0.7506 |
| CatBoost | 0.7648 | 0.7847 |

The final CatBoost model achieved **0.7681 ROC-AUC** on the held-out test set, exceeding the project target of 0.75.

| Test metric | Value |
|---|---:|
| Accuracy | 71.27% |
| Precision (delay) | 84.58% |
| Recall (delay) | 57.51% |
| F1 (delay) | 68.47% |

The validation results show an improvement of 0.0199 ROC-AUC for CatBoost after adding cluster features. Behavioral cluster features contributed to the model alongside shipping mode and other order characteristics.

### Confusion matrix

![Test confusion matrix](clm.png)

### Feature importance

![Global SHAP feature importance](shap.png)

## Business implications

The model can support prioritization of potentially delayed orders. The decision threshold should be evaluated against the operational costs of missed delays and false alarms before deployment. SHAP results also motivate further investigation of shipping modes and customer segments.

## Repository structure

- `delivery_risk_prediction.ipynb` — original research in Russian, prepared for portfolio publication, with saved outputs.
- `clm.png`, `shap.png` — original figures extracted from notebook outputs.
- `requirements.txt` — proposed Python dependencies.

## Running the notebook

Use Python 3.9 and install the dependencies in a virtual environment from `requirements.txt`. Full reproduction requires authorized access to the source data.
