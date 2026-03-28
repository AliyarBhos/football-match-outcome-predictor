# ⚽ Football Match Outcome Predictor

A machine learning project that predicts international football match outcomes (Win / Draw / Loss) using historical match data from 1872 to 2020.

Built as a hands-on application of **Chapters 1–4** of *Hands-On Machine Learning* by Aurélien Géron.

---

## 📊 Dataset

**International Football Results (1872–2020)**
- Source: [martj42/international_results](https://github.com/martj42/international_results)
- 41,586 international matches
- Features: home team, away team, tournament, country, date

---

## 🧠 Models Used

| Model | Accuracy |
|---|---|
| SGDClassifier | ~67% |
| RandomForestClassifier | ~64% |

> SGD outperformed Random Forest, suggesting the relationship between available features and match outcomes is approximately linear — a genuine insight from the data.

---

## 🏗️ Project Structure

```
football_predictor/
│
├── data/
│   └── results.csv
│
├── notebooks/
│   └── main.ipynb
│
└── README.md
```

---

## ⚙️ Feature Engineering

Raw features were transformed into model-ready inputs:

- **Date** → extracted `year`, `month`, `days_since` (days since first recorded match in 1872)
- **Categorical** → `home_team`, `away_team`, `tournament`, `country` encoded with OneHotEncoder
- **Target** → `outcome` engineered from scores: Win / Draw / Loss

---

## 🔧 Pipeline

```python
# Numerical pipeline
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical pipeline
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combined preprocessing
preprocessing = ColumnTransformer([
    ('num', num_pipeline, ['year', 'month', 'days_since']),
    ('cat', cat_pipeline, ['home_team', 'away_team', 'tournament', 'country'])
])

# Full pipeline
pipeline = make_pipeline(preprocessing, RandomForestClassifier(random_state=123))
```

---

## 🔮 Sample Predictions (2022 World Cup)

| Match | Actual Result | Predicted | Correct? |
|---|---|---|---|
| Argentina vs France (Final) | Draw after 90min | Draw | ✅ |
| England vs France (QF) | Loss | Win | ❌ |
| Croatia vs Brazil (QF) | Draw after 90min | Draw | ✅ |
| Morocco vs Portugal (QF) | Win | Win | ✅ |

**3/4 correct** — including Morocco's biggest upset of the tournament 🤯

---
---

## 📚 Key Learnings

- Building end-to-end ML pipelines with `ColumnTransformer` and `make_pipeline`
- Preventing data leakage by keeping preprocessing inside the pipeline
- Comparing linear vs tree-based models
- Feature engineering from raw date and categorical columns
- Evaluating models with cross-validation

---

## 🛠️ Built With

- Python 3.11
- scikit-learn 1.6.1
- pandas
- numpy
- Jupyter Notebook

---

## 📖 Reference

Géron, A. (2023). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly Media.