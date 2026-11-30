import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

# ==========================================
# MEDICARE AI - EXPLORATORY DATA ANALYSIS
# ZIDIO INTERNSHIP PROJECT
# ==========================================

# Load dataset
df = pd.read_csv("dataset/MediCare_120K_Dataset.csv")

# Create output folder
OUTPUT_DIR = "dataset/eda_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("========== MEDICARE AI - ADVANCED EDA ==========")

print("\nDataset Shape:", df.shape)
print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())


# ==========================================
# 1. DISEASE DISTRIBUTION
# ==========================================

disease_counts = df["disease"].value_counts()
disease_percent = df["disease"].value_counts(normalize=True) * 100

disease_summary = pd.DataFrame({
    "Patient_Count": disease_counts,
    "Percentage": disease_percent.round(2)
})

print("\nDisease Distribution:")
print(disease_summary)

disease_summary.to_csv(
    f"{OUTPUT_DIR}/disease_distribution.csv"
)

plt.figure(figsize=(12, 7))

disease_counts.sort_values().plot(
    kind="barh",
    title="Patient Distribution by Disease"
)

plt.xlabel("Number of Patients")
plt.ylabel("Disease")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/disease_distribution.png", dpi=300)
plt.show()


# ==========================================
# 2. YEAR-WISE DISEASE TREND
# ==========================================

year_trend = pd.crosstab(df["year"], df["disease"])

# Keep the original trend graph readable
top_diseases = disease_counts.head(8).index

plt.figure(figsize=(13, 7))

for disease in top_diseases:
    plt.plot(
        year_trend.index,
        year_trend[disease],
        marker="o",
        label=disease
    )

plt.title("Year-wise Disease Trends - Top 8 Diseases")
plt.xlabel("Year")
plt.ylabel("Number of Records")
plt.xticks(sorted(df["year"].unique()), rotation=45)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/yearly_disease_trend.png", dpi=300)
plt.show()

year_trend.to_csv(f"{OUTPUT_DIR}/yearly_disease_analysis.csv")


# ==========================================
# 3. YEAR-WISE DISEASE HEATMAP
# ==========================================

plt.figure(figsize=(16, 9))

plt.imshow(year_trend.T, aspect="auto", cmap="YlOrRd")

plt.title("Year-wise Disease Distribution Heatmap")
plt.xlabel("Year")
plt.ylabel("Disease")

plt.xticks(
    range(len(year_trend.index)),
    year_trend.index,
    rotation=45
)

plt.yticks(
    range(len(year_trend.columns)),
    year_trend.columns
)

plt.colorbar(label="Number of Patients")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/yearly_disease_heatmap.png", dpi=300)
plt.show()


# ==========================================
# 4. PATIENT AGE DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

plt.hist(
    df["age"],
    bins=20,
    edgecolor="black"
)

plt.title("Patient Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Patients")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/age_distribution.png", dpi=300)
plt.show()


# ==========================================
# 5. AGE GROUP ANALYSIS
# ==========================================

df["age_group"] = pd.cut(
    df["age"],
    bins=[-1, 18, 35, 50, 65, 120],
    labels=["0-18", "19-35", "36-50", "51-65", "Above 65"]
)

age_disease = pd.crosstab(
    df["age_group"],
    df["disease"]
)

print("\nAge Group vs Disease:")
print(age_disease)

age_disease.to_csv(
    f"{OUTPUT_DIR}/age_disease_analysis.csv"
)

plt.figure(figsize=(16, 7))

plt.imshow(age_disease.T, aspect="auto", cmap="Blues")

plt.title("Age Group vs Disease Heatmap")
plt.xlabel("Age Group")
plt.ylabel("Disease")

plt.xticks(
    range(len(age_disease.index)),
    age_disease.index
)

plt.yticks(
    range(len(age_disease.columns)),
    age_disease.columns
)

plt.colorbar(label="Number of Patients")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/age_disease_heatmap.png", dpi=300)
plt.show()


# ==========================================
# 6. SEVERITY DISTRIBUTION
# ==========================================

severity_counts = df["severity"].value_counts()

severity_summary = pd.DataFrame({
    "Patient_Count": severity_counts,
    "Percentage": (
        df["severity"].value_counts(normalize=True) * 100
    ).round(2)
})

print("\nSeverity Distribution:")
print(severity_summary)

severity_summary.to_csv(
    f"{OUTPUT_DIR}/severity_analysis.csv"
)

plt.figure(figsize=(8, 6))

plt.pie(
    severity_counts,
    labels=severity_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Patient Severity Distribution")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/severity_distribution.png", dpi=300)
plt.show()


# ==========================================
# 7. DISEASE VS SEVERITY ANALYSIS
# ==========================================

disease_severity = pd.crosstab(
    df["disease"],
    df["severity"]
)

print("\nDisease vs Severity:")
print(disease_severity)

disease_severity.to_csv(
    f"{OUTPUT_DIR}/disease_severity_analysis.csv"
)

disease_severity.plot(
    kind="bar",
    stacked=True,
    figsize=(15, 7)
)

plt.title("Disease-wise Severity Distribution")
plt.xlabel("Disease")
plt.ylabel("Number of Patients")
plt.xticks(rotation=60, ha="right")
plt.legend(title="Severity")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/disease_severity.png", dpi=300)
plt.show()


# ==========================================
# 8. SYMPTOM FREQUENCY ANALYSIS
# ==========================================

symptom_columns = [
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

symptom_columns = [
    col for col in symptom_columns if col in df.columns
]

if symptom_columns:

    symptom_frequency = df[symptom_columns].sum().sort_values(
        ascending=False
    )

    symptom_summary = pd.DataFrame({
        "Patient_Count": symptom_frequency,
        "Percentage": (
            symptom_frequency / len(df) * 100
        ).round(2)
    })

    print("\nSymptom Frequency:")
    print(symptom_summary)

    symptom_summary.to_csv(
        f"{OUTPUT_DIR}/symptom_frequency.csv"
    )

    plt.figure(figsize=(12, 7))

    symptom_frequency.sort_values().plot(
        kind="barh"
    )

    plt.title("Most Common Symptoms Among Patients")
    plt.xlabel("Number of Patients")
    plt.ylabel("Symptoms")
    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/symptom_frequency.png",
        dpi=300
    )

    plt.show()


# ==========================================
# 9. GENDER VS DISEASE ANALYSIS
# ==========================================

gender_disease = pd.crosstab(
    df["disease"],
    df["gender"]
)

print("\nGender vs Disease:")
print(gender_disease)

gender_disease.to_csv(
    f"{OUTPUT_DIR}/gender_disease_analysis.csv"
)

gender_disease.plot(
    kind="bar",
    stacked=True,
    figsize=(15, 7)
)

plt.title("Gender-wise Disease Distribution")
plt.xlabel("Disease")
plt.ylabel("Number of Patients")
plt.xticks(rotation=60, ha="right")
plt.legend(title="Gender")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/gender_disease.png",
    dpi=300
)

plt.show()


# ==========================================
# 10. SYMPTOM CORRELATION ANALYSIS
# ==========================================

if len(symptom_columns) > 1:

    symptom_corr = df[symptom_columns].corr()

    symptom_corr.to_csv(
        f"{OUTPUT_DIR}/symptom_correlation.csv"
    )

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        symptom_corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.3
    )

    plt.title("Symptom Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/symptom_correlation.png",
        dpi=300
    )

    plt.show()

# ==========================================
# 11. HISTORICAL, CURRENT AND FUTURE ANALYSIS
# ==========================================

# These are synthetic future scenarios, not real forecasts.
df["analysis_period"] = np.select(
    [
        df["year"] <= 2025,
        df["year"] == 2026,
        df["year"] >= 2027
    ],
    [
        "Historical (2015-2025)",
        "Current (2026)",
        "Simulated Future (2027-2030)"
    ],
    default="Other"
)

period_summary = pd.crosstab(
    df["analysis_period"],
    df["disease"]
)

period_summary.to_csv(
    f"{OUTPUT_DIR}/historical_future_analysis.csv"
)

print("\nHistorical / Current / Simulated Future Analysis:")
print(period_summary)

period_order = [
    "Historical (2015-2025)",
    "Current (2026)",
    "Simulated Future (2027-2030)"
]

period_summary = period_summary.reindex(period_order).fillna(0)

period_summary.plot(
    kind="bar",
    figsize=(14, 7)
)

plt.title("Disease Distribution Across Time Periods")
plt.xlabel("Time Period")
plt.ylabel("Number of Records")
plt.xticks(rotation=15)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/historical_future_trends.png",
    dpi=300
)

plt.show()


# ==========================================
# 12. TOP 10 DISEASES
# ==========================================

print("\nTop 10 Diseases:")
print(disease_counts.head(10))


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n========== EDA SUMMARY ==========")

print("Total Patients:", len(df))
print("Total Diseases:", df["disease"].nunique())
print("Total Symptoms Analyzed:", len(symptom_columns))
print("Years Covered:", df["year"].min(), "-", df["year"].max())

print("\nEDA Analysis Completed Successfully!")
print("All graphs and CSV files saved inside:", OUTPUT_DIR)
