import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

df = pd.read_csv("insurance_cleaned.csv")

print("Dataset Shape:")
print(df.shape)

x = df.drop("charges", axis=1)
y = df["charges"]

print("\nInput Features:")
print(x.columns.tolist())

print("\nTarget Column:")
print("charges")

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

print("\nTraining Data Shape:")
print(x_train.shape)
print("\nTesting Data Shape:")
print(x_test.shape)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
model.fit(x_train, y_train)
print("\nModelTraining Completed!")

y_pred = model.predict(x_test)

print("\nPredictions:")
print(y_pred[:10])

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

r2 = r2_score(y_test, y_pred)
print("\nModel Evaluation Results:")
print("MAE:", mae)
print("RMSE", rmse)
print("R-sqaured:", r2)

joblib.dump(model, "insurance_model.joblib")
print("\nTrained Model Saved Successfully!")