
import pandas as pd

# Load our generated dataset
df = pd.read_csv("dataset/MediCare_120K_Dataset.csv")

print("========== MEDICARE AI DATASET ==========")

# 1. Dataset dimensions
print("\n1. Dataset Shape:")
print(df.shape)

# 2. Total records
print("\n2. Total Records:")
print(len(df))

# 3. Column names
print("\n3. Dataset Columns:")
print(df.columns.tolist())

# 4. First five records
print("\n4. First Five Records:")
print(df.head())

# 5. Missing values
print("\n5. Missing Values:")
print(df.isnull().sum().sum())

# 6. Duplicate records
print("\n6. Duplicate Records:")
print(df.duplicated().sum())

# 7. Disease distribution
print("\n7. Disease Distribution:")
print(df["disease"].value_counts())

# 8. Year-wise records
print("\n8. Year Distribution:")
print(df["year"].value_counts().sort_index())

# 9. Data types
print("\n9. Data Types:")
print(df.dtypes)

# 10. Dataset information
print("\n10. Dataset Information:")
df.info()

print("\nDataset Validation Completed!")
