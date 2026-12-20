# Model Registry

| Version | File | Training_Data | Model_Type | Key_Hyperparameters | Test_ROC_AUC | Test_F1 | Date |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | models/model_v1.pkl | data/processed/orders_model.csv | Logistic Regression | default untuned baseline | 0.7901 | 0.3429 | 2026-12-20 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv | XGBoost (Tuned) | {'subsample': 1.0, 'n_estimators': 150, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.7} | 0.7959 | 0.3462 | 2026-12-20 |
