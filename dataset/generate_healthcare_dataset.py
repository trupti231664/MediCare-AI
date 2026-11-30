
import pandas as pd
import numpy as np
import os

# ==========================================
# MEDICARE AI
# 120,000 SYNTHETIC HEALTHCARE RECORDS
# ==========================================

np.random.seed(42)

TOTAL_RECORDS = 120000
START_YEAR = 2015
END_YEAR = 2030

YEARS = list(range(START_YEAR, END_YEAR + 1))
RECORDS_PER_YEAR = TOTAL_RECORDS // len(YEARS)

# ==========================================
# 1. DISEASES AND SYMPTOMS
# ==========================================

symptoms = [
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
    "excessive_thirst"
]

# Symptom probabilities are illustrative synthetic assumptions.
# They are NOT clinical diagnostic rules.

patterns = {
    "Common Cold": [
        .10,.85,.35,.25,.05,.01,.02,.20,.75,.02,.01,.05,.02,.02,.02
    ],
    "Influenza": [
        .85,.65,.90,.65,.25,.08,.10,.80,.45,.08,.03,.04,.10,.02,.02
    ],
    "COVID-19": [
        .65,.65,.80,.45,.25,.08,.12,.35,.35,.20,.05,.02,.05,.02,.02
    ],
    "Dengue": [
        .90,.05,.85,.80,.35,.15,.15,.90,.05,.03,.02,.50,.55,.02,.02
    ],
    "Malaria": [
        .90,.05,.85,.65,.40,.25,.15,.70,.05,.05,.02,.05,.15,.02,.02
    ],
    "Typhoid": [
        .85,.05,.75,.45,.50,.20,.40,.35,.05,.03,.02,.05,.05,.02,.02
    ],
    "Pneumonia": [
        .80,.85,.85,.35,.15,.05,.05,.45,.20,.65,.15,.02,.05,.02,.02
    ],
    "Asthma": [
        .10,.75,.35,.15,.03,.01,.01,.10,.15,.65,.05,.02,.02,.02,.02
    ],
    "Allergic Rhinitis": [
        .05,.30,.20,.15,.02,.01,.01,.05,.35,.05,.01,.08,.02,.02,.02
    ],
    "Bronchitis": [
        .35,.85,.60,.20,.05,.02,.02,.20,.30,.20,.05,.02,.02,.02,.02
    ],
    "Gastroenteritis": [
        .45,.02,.55,.15,.80,.60,.80,.25,.02,.02,.02,.05,.05,.02,.02
    ],
    "Migraine": [
        .02,.01,.35,.90,.65,.25,.02,.10,.02,.01,.02,.02,.02,.02,.02
    ],
    "Type 2 Diabetes": [
        .05,.02,.55,.20,.10,.02,.05,.20,.02,.02,.03,.02,.05,.75,.80
    ],
    "Hypertension": [
        .02,.02,.20,.35,.02,.01,.01,.05,.01,.05,.10,.01,.02,.02,.02
    ],
    "Anemia": [
        .02,.02,.85,.45,.10,.02,.02,.35,.02,.10,.02,.01,.02,.02,.02
    ],
    "Urinary Tract Infection": [
        .35,.01,.30,.10,.25,.08,.05,.10,.01,.01,.01,.01,.02,.80,.02
    ],
    "Arthritis": [
        .02,.01,.45,.20,.02,.01,.01,.40,.01,.02,.02,.01,.85,.02,.02
    ],
    "COPD": [
        .15,.85,.75,.15,.02,.01,.01,.15,.05,.70,.15,.01,.02,.02,.02
    ]
}

diseases = list(patterns.keys())

# ==========================================
# 2. SIMULATED YEARLY DISEASE WEIGHTS
# ==========================================

def get_year_weight(disease, year):

    weight = 1.0

    # COVID-19 introduced from 2020
    if disease == "COVID-19":
        if year < 2020:
            return 0
        elif year <= 2022:
            weight = 1.5
        else:
            weight = 0.8

    # Hypothetical trends
    if disease == "Dengue":
        weight *= 1 + (year - 2015) * 0.025

    if disease in ["Type 2 Diabetes", "Hypertension"]:
        weight *= 1 + (year - 2015) * 0.025

    if disease == "COPD":
        weight *= 1 + (year - 2015) * 0.01

    return weight


# ==========================================
# 3. GENERATE PATIENT RECORDS
# ==========================================

all_records = []

for year in YEARS:

    print("Generating year:", year)

    # Disease selection probabilities
    weights = np.array([
        get_year_weight(disease, year)
        for disease in diseases
    ], dtype=float)

    weights = weights / weights.sum()

    selected_diseases = np.random.choice(
        diseases,
        size=RECORDS_PER_YEAR,
        p=weights
    )

    # Generate dates
    start_date = pd.Timestamp(f"{year}-01-01")

    days_in_year = (
        366 if pd.Timestamp(f"{year}-12-31").dayofyear == 366
        else 365
    )

    dates = start_date + pd.to_timedelta(
        np.random.randint(
            0, days_in_year, RECORDS_PER_YEAR
        ),
        unit="D"
    )

    # Patient demographics
    ages = np.random.randint(
        1, 91, RECORDS_PER_YEAR
    )

    genders = np.random.choice(
        ["Male", "Female", "Other"],
        size=RECORDS_PER_YEAR,
        p=[0.48, 0.48, 0.04]
    )

    # Create initial DataFrame
    df_year = pd.DataFrame({
        "patient_id": [
            f"P{year}{i:06d}"
            for i in range(1, RECORDS_PER_YEAR + 1)
        ],
        "record_date": dates,
        "year": year,
        "year_period": (
            "Historical" if year <= 2025
            else "Current" if year == 2026
            else "Future_Scenario"
        ),
        "age": ages,
        "gender": genders,
        "disease": selected_diseases
    })

    # ======================================
    # 4. GENERATE SYMPTOMS
    # ======================================

    for index, symptom in enumerate(symptoms):

        symptom_values = np.zeros(
            RECORDS_PER_YEAR,
            dtype=int
        )

        for disease in diseases:

            mask = selected_diseases == disease

            if mask.any():

                probability = patterns[disease][index]

                symptom_values[mask] = np.random.binomial(
                    1,
                    probability,
                    mask.sum()
                )

        df_year[symptom] = symptom_values

    # ======================================
    # 5. ADD ADDITIONAL HEALTH FEATURES
    # ======================================

    df_year["symptom_duration_days"] = np.random.randint(
        1, 31, RECORDS_PER_YEAR
    )

    df_year["severity"] = np.random.choice(
        ["Mild", "Moderate", "Severe"],
        size=RECORDS_PER_YEAR,
        p=[0.45, 0.40, 0.15]
    )

    df_year["blood_pressure_category"] = np.random.choice(
        ["Normal", "Elevated", "High"],
        size=RECORDS_PER_YEAR,
        p=[0.55, 0.20, 0.25]
    )

    df_year["glucose_category"] = np.random.choice(
        ["Normal", "Elevated", "High"],
        size=RECORDS_PER_YEAR,
        p=[0.60, 0.20, 0.20]
    )

    df_year["allergy_status"] = np.random.choice(
        ["Yes", "No"],
        size=RECORDS_PER_YEAR,
        p=[0.20, 0.80]
    )

    df_year["data_source"] = "Synthetic"

    all_records.append(df_year)


# ==========================================
# 6. COMBINE ALL YEARS
# ==========================================

final_df = pd.concat(
    all_records,
    ignore_index=True
)

# Shuffle records
final_df = final_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# ==========================================
# 7. SAVE DATASET
# ==========================================

os.makedirs("dataset", exist_ok=True)

output_file = "dataset/MediCare_120K_Dataset.csv"

final_df.to_csv(
    output_file,
    index=False
)


# ==========================================
# 8. DATASET SUMMARY
# ==========================================

print("\n===================================")
print("MEDICARE AI DATASET CREATED")
print("===================================")

print("Total Records:", len(final_df))
print("Total Columns:", len(final_df.columns))

print("\nDisease Distribution:")
print(final_df["disease"].value_counts())

print("\nYear Distribution:")
print(final_df["year"].value_counts().sort_index())

print("\nMissing Values:")
print(final_df.isnull().sum().sum())

print("\nDuplicate Records:")
print(final_df.duplicated().sum())

print("\nData Period Distribution:")
print(final_df["year_period"].value_counts())

print("\nSaved Successfully:")
print(output_file)

print("\nDataset Generation Completed!")
