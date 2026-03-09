# Titanic Survival Predictor

Predicts passenger survival on the Titanic using advanced feature engineering and ensemble models.

## Features
- Feature engineering: family size, fare per person, title extraction, age bands
- Survival analysis visualizations (by sex, class, age, fare, embarked port)
- Four models: Logistic Regression, Random Forest, Gradient Boosting, XGBoost
- Cross-validated accuracy comparison

## Setup

```bash
pip install -r requirements.txt
python main.py
```

## Output
- `survival_analysis.png` — 6-panel survival analysis
- `feature_importance.png` — top predictive features
- `titanic_model.pkl` — saved model
