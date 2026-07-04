# Predictive Insight Feature Generator

## Objective
This project performs feature engineering on a cleaned dataset to prepare it for machine learning.

## Technologies Used
- Python
- Pandas
- NumPy

## Tasks Performed
- Loaded the cleaned dataset
- Performed One-Hot Encoding on categorical features
- Applied Manual Min-Max Scaling without using scikit-learn
- Generated a Pearson Correlation Matrix
- Created two new engineered features:
  - Zip_Phone_Sum
  - Zip_Phone_Ratio
- Saved the engineered dataset
- Exported the correlation matrix

## Output Files
- engineered_data.csv
- correlation_matrix.csv

## How to Run

```bash
python feature_generator.py
```