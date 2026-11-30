
import requests

url = "http://127.0.0.1:5000/predict"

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

print("\nMEDICARE AI - SYMPTOM VALIDATION TEST")
print("--------------------------------------")

for symptom in symptoms:

    data = {
        "age": 24,
        "symptom_duration_days": 4
    }

    # Set every symptom to 0
    for item in symptoms:
        data[item] = 0

    # Give one symptom an invalid value
    data[symptom] = 2

    response = requests.post(url, json=data)

    if response.status_code == 400:
        result = "PASSED"
    else:
        result = "FAILED"

    print(f"{symptom}: HTTP {response.status_code} - {result}")

print("--------------------------------------")
