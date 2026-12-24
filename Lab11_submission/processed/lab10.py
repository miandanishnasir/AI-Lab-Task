import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("insurance.csv")


print("Dattaset Shape:")
print(df.shape)

print("\nDataset Columns:")
print(df.columns)

print("\nDataset Information")
df.info()

print("\nStatistical Description:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

plt.figure(figsize=(8, 5))
plt.hist(df["charges"], bins=30, edgecolor="black")
plt.title("Distribution of Medical Insurance Charges")
plt.xlabel("Insurance Charges")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("Charges_distribution.png")
plt.show()

df_clean = df.drop_duplicates().copy()
numeric_columns = ["age", "bmi", "children", "charges"]
for col in numeric_columns:
    df_clean[col] = pd.to_numeric(df_clean[col], errors = "coerce")

categorical_columns = ["sex", "smoker", "region"]

for col in categorical_columns:
    df_clean[col] = df_clean[col].astype("string").str.strip()
    df_clean[col] = df_clean[col].replace("", pd.NA)

for col in numeric_columns:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

for col in categorical_columns:
    mode_value = df_clean[col].mode()
    if not mode_value.empty:
        df_clean[col] = df_clean[col].fillna(mode_value[0])
    else:
        df_clean[col] = df_clean[col].fillna("unknown")

    df_clean = pd.get_dummies(
        df_clean,
        columns = categorical_columns,
        drop_first= True,
        dtype=int)

    print("\nCleaned Dataset Shape:")
    print(df_clean.shape)

    print("\nMissing values After Cleaning:")
    print(df_clean.isnull().sum())

    print("\nDuplicates After Cleaning:")
    print(df_clean.duplicated().sum())
    print("\nCleaned Dataset Information:")
    df_clean.info()

    df_clean.to_csv("insurance_cleaned.csv", index=False)
    print("\nCleaned Dataset Saved Successfully!")