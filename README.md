# Microstructure Signal Lab: Supervised ML for HFT

Educational project using a fully synthetic order-book-style dataset to compare supervised learning models for short-horizon price direction and return estimation.

**Important:** Data is synthetic. This is not a live trading system, investment recommendation, or evidence of profitability.

## Features
Spread, bid/ask depth, order imbalance, trade intensity, realized volatility, five-event momentum, queue imbalance, microprice deviation, and time of session.

## Models
Classification: Logistic Regression, KNN, Decision Tree, Random Forest.
Regression: Linear Regression, Random Forest Regressor.

## Validation
Chronological 80/20 train-test split. Classification metrics: accuracy, precision, recall, F1, ROC-AUC. Regression: MAE, RMSE, R-squared.

## Run
```bash
python -m pip install -r requirements.txt
python src/main.py
```

Outputs are saved in `reports/`. Real HFT research requires timestamped exchange data, walk-forward validation, leakage controls, execution-cost modelling, and latency-aware simulation.
