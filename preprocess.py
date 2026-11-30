
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Load dataset
df = pd.read_csv("dataset/MediCare_120K_Dataset.csv")

print("========== MEDICARE AI PREPROCESSING ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst Five Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nDataset Loaded Successfully!")
