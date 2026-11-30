
import requests

url = "http://127.0.0.1:5000/predict"

base_data = {
    "age": 24,
    "symptom_duration_days": 4,
    "gender": "Male",
    "blood_pressure_category": "Normal",
    "glucose_category": "Normal",
    "allergy_status": "No"
}

categories = {
    "gender": ["Invalid"],
    "blood_pressure_category": ["Invalid"],
    "glucose_category": ["Invalid"],
    "allergy_status": ["Invalid"]
}

print("\nMEDICARE AI - CATEGORY VALIDATION")
print("----------------------------------")

for field, invalid_values in categories.items():

    for invalid_value in invalid_values:

        data = base_data.copy()
        data[field] = invalid_value

        response = requests.post(url, json=data)

        result = "PASSED" if response.status_code == 400 else "FAILED"

        print(f"{field}: HTTP {response.status_code} - {result}")
        print("Response:", response.json())

print("----------------------------------")
