
import requests

url = "http://127.0.0.1:5000/predict"

data = {
    "age": 24,
    "gender": "Male",
    "blood_pressure_category": "Normal",
    "glucose_category": "Normal",
    "allergy_status": "No",
    "symptom_duration_days": 4,

    "fever": 1,
    "cough": 0,
    "fatigue": 1,
    "headache": 0,
    "nausea": 0,
    "vomiting": 0,
    "diarrhea": 0,
    "body_pain": 1,
    "sore_throat": 0,
    "breathing_difficulty": 0,
    "chest_pain": 0,
    "rash": 0,
    "joint_pain": 0,
    "frequent_urination": 0,
    "excessive_thirst": 0
}

response = requests.post(url, json=data)

print("HTTP Status:", response.status_code)
print("Response:", response.json())
