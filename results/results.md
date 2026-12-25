# Customer Churn Prediction — Results

Dataset: 2000 synthetic customers, churn rate 22.7%. Train/test split: 1500/500 rows (stratified).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.676 | 0.382 | 0.699 | 0.494 | 0.749 |
| Random Forest | 0.724 | 0.413 | 0.522 | 0.461 | 0.717 |

## Logistic Regression — confusion matrix (test set)

|  | Predicted: stay | Predicted: churn |
|---|---|---|
| Actual: stay | 259 | 128 |
| Actual: churn | 34 | 79 |

## Random Forest — confusion matrix (test set)

|  | Predicted: stay | Predicted: churn |
|---|---|---|
| Actual: stay | 303 | 84 |
| Actual: churn | 54 | 59 |

## Top 10 churn drivers (Random Forest feature importance)

| Feature | Importance |
|---|---|
| total_charges | 0.144 |
| tenure_months | 0.133 |
| monthly_charges | 0.103 |
| usage_gb | 0.083 |
| contract_Month-to-month | 0.074 |
| support_tickets | 0.073 |
| contract_Two year | 0.049 |
| contract_One year | 0.024 |
| internet_service_DSL | 0.018 |
| partner_Yes | 0.018 |
