import pandas as pd
df = pd.read_csv("insurance.csv")

print("First 5 rows:")
print(df.head())

print("\n Last 5 rows:")
print(df.tail())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Columns:")
print(df.columns)

target = "charges"

inputs = ["age", "sex", "bmi", "children", "smoker", "region"]

print("\nTarget Column:")
print(target)

print("\nInput Columns:")
print(inputs)