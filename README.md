# Customer Churn Prediction System
Predicts whether a telecom customer will leave. Built with Python, scikit-learn and Flask.

- Data: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) (sample data, fictional company). Downloaded by the training script.
- Model: class-balanced Logistic Regression in a preprocessing pipeline.
- Results: shown in the app and saved in `model/metrics.json`.

## Run locally
    pip install -r requirements.txt
    python app.py
Open http://127.0.0.1:5000

## Retrain
    pip install matplotlib seaborn
    python train.py
