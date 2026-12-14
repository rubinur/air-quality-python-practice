"""ML Lesson 5: correcting a model NO2 forecast with a random forest (bias correction).

Setup (once, in your met environment):  conda install -c conda-forge scikit-learn pandas
Run:                                    python ml_lesson5.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

rng = np.random.default_rng(1)
n = 3000
df = pd.DataFrame({
    "hour": rng.integers(0, 24, n),
    "temp": rng.normal(2, 6, n),        # deg C
    "wind": rng.gamma(2, 1.5, n),       # m/s
})
traffic = 15 * np.exp(-((df.hour - 8) ** 2) / 8) + 15 * np.exp(-((df.hour - 17) ** 2) / 8)
df["model_no2"] = 15 + traffic + rng.normal(0, 3, n)                 # "EMEP forecast"
inversion = np.where((df.temp < 0) & (df.wind < 2), 20, 0)           # effect the model misses
df["measured_no2"] = df.model_no2 + inversion + rng.normal(0, 3, n)  # "station measurement"

# Split in time: first 80% train, last 20% test (no random shuffling!)
cut = int(0.8 * n)
X = df[["hour", "temp", "wind", "model_no2"]]
y = df["measured_no2"]
rf = RandomForestRegressor(n_estimators=200, random_state=0).fit(X[:cut], y[:cut])

print("Error of raw model forecast:", round(mean_absolute_error(y[cut:], df.model_no2[cut:]), 2))
print("Error after ML correction:  ", round(mean_absolute_error(y[cut:], rf.predict(X[cut:])), 2))
print("Feature importances:", dict(zip(X.columns, rf.feature_importances_.round(2))))

# Try next:
# 1. Remove 'temp' or 'wind' from the features - how much worse does it get?
# 2. Compare with sklearn.linear_model.LinearRegression - why does it do worse here?
# 3. Plot measured vs raw forecast vs corrected forecast for the test period.
