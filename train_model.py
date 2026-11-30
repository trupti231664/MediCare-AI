
# ==========================================
# MEDICARE AI - DISEASE PREDICTION MODEL
# ==========================================
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import pandas as pd
import joblib
import os

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("========== MEDICARE AI MODEL TRAINING ==========")

# 1. Load Dataset
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "MediCare_120K_Dataset.csv"

df = pd.read_csv(DATA_PATH)

print("\nDataset Shape:", df.shape)
print("\nDataset Loaded Successfully!")

# 2. Select Features
numeric_features = [
    "age",
    "fever",
    "cough",
    "fatigue",
    "headache",
    "nausea",
    "vomiting",
    "diarrhea",
    "body_pain",
    "sore_throat",
    "breathing_difficulty",
    "chest_pain",
    "rash",
    "joint_pain",
    "frequent_urination",
    "excessive_thirst",
    "symptom_duration_days"
]

categorical_features = [
    "gender",
    "blood_pressure_category",
    "glucose_category",
    "allergy_status"
]

features = numeric_features + categorical_features

X = df[features]
y = df["disease"]

print("\nTotal Features:", len(features))
print("Target Variable: disease")

# 3. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 4. Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 5. Create Random Forest Model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# 6. Train Model
print("\nTraining Random Forest Model...")
model.fit(X_train, y_train)

print("Model Training Completed!")

# 7. Predictions
y_pred = model.predict(X_test)

# 8. Model Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 9. Save Model
MODEL_PATH = BASE_DIR / "best_model.pkl"

joblib.dump(model, MODEL_PATH)

print("\nModel Saved Successfully!")
print("Saved Location:", MODEL_PATH)

print("\n========== TRAINING COMPLETED ==========")


# ==========================================
# 10. FEATURE IMPORTANCE ANALYSIS
# ==========================================

output_dir = BASE_DIR / "dataset" / "eda_outputs"
output_dir.mkdir(parents=True, exist_ok=True)

classifier = model.named_steps["classifier"]
preprocessor = model.named_steps["preprocessor"]

feature_names = preprocessor.get_feature_names_out()
importances = classifier.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Important Features:")
print(importance_df.head(15))

# Save feature importance
importance_df.to_csv(
    output_dir / "feature_importance.csv",
    index=False
)

plt.figure(figsize=(12, 7))

top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 15 Important Healthcare Features")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    output_dir / "feature_importance.png",
    dpi=300
)

plt.show()


# ==========================================
# 11. CONFUSION MATRIX VISUALIZATION
# ==========================================

fig, ax = plt.subplots(figsize=(18, 15))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    xticks_rotation=90,
    cmap="Blues",
    values_format="d",
    include_values=False,
    ax=ax
)

ax.set_title("Medicare AI - Confusion Matrix", fontsize=16)
ax.set_xlabel("Predicted Disease", fontsize=12)
ax.set_ylabel("Actual Disease", fontsize=12)

plt.xticks(fontsize=8)
plt.yticks(fontsize=8)

plt.tight_layout()

plt.savefig(
    output_dir / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nConfusion Matrix Saved Successfully!")
