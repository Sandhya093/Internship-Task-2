import pandas as pd
import numpy as np

# -------------------------------
# Load Cleaned Dataset
# -------------------------------
df = pd.read_csv("cleaned_data.csv")

print("Original Shape:", df.shape)

# -------------------------------
# Select Categorical Columns
# -------------------------------
categorical_columns = df.select_dtypes(include=["object", "string"]).columns

print("\nCategorical Columns:")
print(categorical_columns)

# -------------------------------
# One-Hot Encoding
# -------------------------------
df = pd.get_dummies(df, columns=categorical_columns, dtype=int)

print("\nShape After One-Hot Encoding:", df.shape)

# -------------------------------
# Manual Min-Max Scaling
# -------------------------------
numeric_columns = df.select_dtypes(include=np.number).columns

for col in numeric_columns:
    min_value = df[col].min()
    max_value = df[col].max()

    if max_value != min_value:
        df[col] = (df[col] - min_value) / (max_value - min_value)

print("\nMin-Max Scaling Completed!")

# -------------------------------
# Create Two New Features
# -------------------------------
df["Zip_Phone_Sum"] = df["Zip"] + df["Phone"]

df["Zip_Phone_Ratio"] = np.where(
    df["Phone"] != 0,
    df["Zip"] / df["Phone"],
    0
)

print("\nTwo New Features Created!")

# -------------------------------
# Correlation Matrix
# (Only Original Numeric Columns)
# -------------------------------

original_numeric = ["Id", "Zip", "Phone"]

correlation_matrix = df[original_numeric].corr()

print("\nCorrelation Matrix:")
print(correlation_matrix)

correlation_matrix.to_csv("correlation_matrix.csv")

print("\nCorrelation Matrix Saved!")

# -------------------------------
# Save Final Engineered Dataset
# -------------------------------
df.to_csv("engineered_data.csv", index=False)

print("\nFeature Engineering Completed Successfully!")
print("engineered_data.csv saved.")
print("correlation_matrix.csv saved.")