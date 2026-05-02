import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load data
df = pd.read_csv("data/dataset.csv")

# Clean data
df = df.dropna()
df = df.drop_duplicates()

# Features & target
X = df.drop("carbon", axis=1)
y = df["carbon"]

# Encoding
X = pd.get_dummies(X)
columns = X.columns

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

# Save
pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(columns, open("model/columns.pkl", "wb"))