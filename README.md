# Urban Noise Pollution Predictor

**Live app: https://urbannoisepollution-upxtgurebrs8k6b5ct5ius.streamlit.app/**

A machine learning project that predicts urban noise levels and checks whether a location breaches its legal noise limit. It uses a synthetic dataset for 10 Indian cities (2011-2018) with four zone types: Industrial, Commercial, Residential and Silence.

## What the app does

- **Predict:** expected daytime noise (dB) for a city, zone and year, compared with the legal limit
- **Check a reading:** enter a measured day and night level and see whether it is likely a breach
- **Compare:** predicted noise across all cities, and the trend over the years
- **Model and charts:** test scores and the project's charts

## Models

| Task | Model | Test result |
|---|---|---|
| Predict day noise (regression) | Linear Regression | MAE 2.43 dB, R2 0.915 |
| Predict breach yes/no (classification) | Random Forest | Accuracy 0.988, F1 0.992 |

## Note on the data

The data is synthetic. It was generated from simple rules plus random variation, so the high scores show that the models learned those rules. They don't show how the models would perform on real measurements.

## Run it locally

```
pip install -r requirements.txt
streamlit run app.py
```