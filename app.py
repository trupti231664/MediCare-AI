
# ==========================================
# MEDICARE AI - FLASK BACKEND
# ==========================================

from flask import Flask, request, jsonify, render_template
from pathlib import Path
import pandas as pd
import joblib

from db_config import get_db_connection


app = Flask(__name__)

# ==========================================
# 1. PROJECT PATH AND ML MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.pkl"

try:
    model = joblib.load(MODEL_PATH)
    print("MediCare AI model loaded successfully!", flush=True)

except Exception as e:
    model = None
    print("Model loading failed:", repr(e), flush=True)


# ==========================================
# 2. MODEL FEATURES
# ==========================================

SYMPTOM_FEATURES = [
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

NUMERIC_FEATURES = [
    "age",
    *SYMPTOM_FEATURES,
    "symptom_duration_days"
]

CATEGORICAL_FEATURES = [
    "gender",
    "blood_pressure_category",
    "glucose_category",
    "allergy_status"
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ==========================================
# 3. HOME PAGE
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================
# 4. HEALTH CHECK
# ==========================================

@app.route("/health")
def health_check():

    connection = None
    cursor = None

    try:
        connection = get_db_connection()

        if connection is None:
            raise Exception("Database connection failed.")

        cursor = connection.cursor()
        cursor.execute("SELECT DATABASE(), 1")

        result = cursor.fetchone()

        return jsonify({
            "status": "healthy",
            "model_loaded": model is not None,
            "database_connected": True,
            "database_name": result[0],
            "backend_version": "validation-update-3"
        }), 200

    except Exception as e:

        print("HEALTH CHECK ERROR:", repr(e), flush=True)

        return jsonify({
            "status": "unhealthy",
            "model_loaded": model is not None,
            "database_connected": False,
            "error": str(e),
            "backend_version": "validation-update-3"
        }), 500

    finally:

        if cursor is not None:
            cursor.close()

        if connection is not None:
            connection.close()


# ==========================================
# 5. DASHBOARD
# ==========================================

@app.route("/dashboard")
def dashboard():

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        if connection is None:
            return "Database connection failed", 500

        cursor = connection.cursor(dictionary=True)

        cursor.execute(
            "SELECT COUNT(*) AS total FROM patients"
        )
        total_patients = cursor.fetchone()["total"]

        cursor.execute(
            "SELECT COUNT(*) AS total FROM predictions"
        )
        total_predictions = cursor.fetchone()["total"]

        cursor.execute("""
            SELECT predicted_disease, COUNT(*) AS total
            FROM predictions
            GROUP BY predicted_disease
            ORDER BY total DESC
        """)

        disease_stats = cursor.fetchall()

        cursor.execute("""
            SELECT
                p.patient_id,
                p.age,
                p.gender,
                pr.predicted_disease,
                pr.prediction_date
            FROM patients p
            LEFT JOIN predictions pr
                ON p.patient_id = pr.patient_id
            ORDER BY p.patient_id DESC
            LIMIT 10
        """)

        recent_patients = cursor.fetchall()

        return render_template(
            "dashboard.html",
            total_patients=total_patients,
            total_predictions=total_predictions,
            disease_stats=disease_stats,
            recent_patients=recent_patients
        )

    except Exception as e:

        print("DASHBOARD ERROR:", repr(e), flush=True)

        return "Dashboard could not be loaded.", 500

    finally:

        if cursor is not None:
            cursor.close()

        if connection is not None:
            connection.close()


# ==========================================
# 6. PATIENT DETAILS
# ==========================================

@app.route("/patient/<int:patient_id>")
def patient_details(patient_id):

    connection = None
    cursor = None

    try:

        connection = get_db_connection()

        if connection is None:
            return "Database connection failed", 500

        cursor = connection.cursor(dictionary=True)

        cursor.execute("""
            SELECT
                p.patient_id,
                p.age,
                p.gender,
                p.blood_pressure_category,
                p.glucose_category,
                p.allergy_status,
                p.created_at,

                sr.fever,
                sr.cough,
                sr.fatigue,
                sr.headache,
                sr.nausea,
                sr.vomiting,
                sr.diarrhea,
                sr.body_pain,
                sr.sore_throat,
                sr.breathing_difficulty,
                sr.chest_pain,
                sr.rash,
                sr.joint_pain,
                sr.frequent_urination,
                sr.excessive_thirst,
                sr.symptom_duration_days,

                pr.predicted_disease,
                pr.model_score_percent,
                pr.prediction_date

            FROM patients p

            LEFT JOIN symptom_records sr
                ON p.patient_id = sr.patient_id

            LEFT JOIN predictions pr
                ON p.patient_id = pr.patient_id

            WHERE p.patient_id = %s

            ORDER BY pr.prediction_date DESC

            LIMIT 1
        """, (patient_id,))

        patient = cursor.fetchone()

        if patient is None:
            return "Patient record not found", 404

        return render_template(
            "patient_details.html",
            patient=patient
        )

    except Exception as e:

        print("PATIENT DETAILS ERROR:", repr(e), flush=True)

        return "Patient details could not be loaded.", 500

    finally:

        if cursor is not None:
            cursor.close()

        if connection is not None:
            connection.close()


# ==========================================
# 7. DISEASE PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    connection = None
    cursor = None

    try:

        # --------------------------------------
        # CHECK MODEL
        # --------------------------------------

        if model is None:
            return jsonify({
                "success": False,
                "error": "ML model is not loaded."
            }), 500

        # --------------------------------------
        # GET JSON DATA
        # --------------------------------------

        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "success": False,
                "error": "Please provide valid JSON input."
            }), 400

        # --------------------------------------
        # VALIDATE AGE
        # --------------------------------------

        raw_age = data.get("age")

        if raw_age is None or str(raw_age).strip() == "":
            return jsonify({
                "success": False,
                "error": "Age is required."
            }), 400

        try:
            age_value = float(raw_age)

        except (ValueError, TypeError):
            return jsonify({
                "success": False,
                "error": "Age must be a valid number."
            }), 400

        if not age_value.is_integer():
            return jsonify({
                "success": False,
                "error": "Age must be a whole number."
            }), 400

        age = int(age_value)

        if age < 1 or age > 120:
            return jsonify({
                "success": False,
                "error": "Please enter age between 1 and 120."
            }), 400

        # --------------------------------------
        # VALIDATE SYMPTOM DURATION
        # --------------------------------------

        raw_duration = data.get("symptom_duration_days")

        if raw_duration is None or str(raw_duration).strip() == "":
            return jsonify({
                "success": False,
                "error": "Symptom duration is required."
            }), 400

        try:
            duration_value = float(raw_duration)

        except (ValueError, TypeError):
            return jsonify({
                "success": False,
                "error": "Symptom duration must be a valid number."
            }), 400

        if not duration_value.is_integer():
            return jsonify({
                "success": False,
                "error": "Symptom duration must be a whole number."
            }), 400

        duration = int(duration_value)

        if duration < 0 or duration > 365:
            return jsonify({
                "success": False,
                "error": "Symptom duration must be between 0 and 365 days."
            }), 400

        # --------------------------------------
        # PREPARE INPUT DATA
        # --------------------------------------

        input_data = {
            "age": age,
            "symptom_duration_days": duration
        }

        # --------------------------------------
        # VALIDATE SYMPTOMS
        # --------------------------------------

        for symptom in SYMPTOM_FEATURES:

            try:
                value = int(data.get(symptom, 0))

            except (ValueError, TypeError):
                return jsonify({
                    "success": False,
                    "error": f"Invalid value for {symptom}."
                }), 400

            if value not in [0, 1]:
                return jsonify({
                    "success": False,
                    "error": f"{symptom} must be 0 or 1."
                }), 400

            input_data[symptom] = value

        # --------------------------------------
        # CATEGORICAL INPUTS
        # --------------------------------------

        input_data["gender"] = data.get(
            "gender", "Female"
        )

        input_data["blood_pressure_category"] = data.get(
            "blood_pressure_category", "Normal"
        )

        input_data["glucose_category"] = data.get(
            "glucose_category", "Normal"
        )

        input_data["allergy_status"] = data.get(
            "allergy_status", "No"
        )

        allowed_values = {
            "gender": ["Female", "Male", "Other"],

            "blood_pressure_category": [
                "Normal", "High", "Elevated"
            ],

            "glucose_category": [
                "Normal", "High", "Elevated"
            ],

            "allergy_status": ["No", "Yes"]
        }

        for column, allowed in allowed_values.items():

            if input_data[column] not in allowed:
                return jsonify({
                    "success": False,
                    "error": f"Invalid value for {column}."
                }), 400

        # --------------------------------------
        # CREATE MODEL INPUT
        # --------------------------------------

        input_df = pd.DataFrame(
            [input_data],
            columns=ALL_FEATURES
        )

        # --------------------------------------
        # MODEL PREDICTION
        # --------------------------------------

        prediction = model.predict(input_df)[0]

        # --------------------------------------
        # MODEL SCORE
        # --------------------------------------

        model_score = None

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            model_score = round(
                float(max(probabilities) * 100),
                2
            )

        # --------------------------------------
        # CONNECT TO MYSQL
        # --------------------------------------

        print("Connecting to MySQL...", flush=True)

        connection = get_db_connection()

        if connection is None:
            raise Exception("Database connection failed.")

        cursor = connection.cursor()

        # --------------------------------------
        # SAVE PATIENT
        # --------------------------------------

        cursor.execute("""
            INSERT INTO patients
            (
                age,
                gender,
                blood_pressure_category,
                glucose_category,
                allergy_status
            )
            VALUES (%s, %s, %s, %s, %s)
        """, (
            age,
            input_data["gender"],
            input_data["blood_pressure_category"],
            input_data["glucose_category"],
            input_data["allergy_status"]
        ))

        patient_id = cursor.lastrowid

        # --------------------------------------
        # SAVE SYMPTOMS
        # --------------------------------------

        symptom_columns = SYMPTOM_FEATURES + [
            "symptom_duration_days"
        ]

        columns = ", ".join(
            ["patient_id"] + symptom_columns
        )

        placeholders = ", ".join(
            ["%s"] * (len(symptom_columns) + 1)
        )

        symptom_query = f"""
            INSERT INTO symptom_records
            ({columns})
            VALUES ({placeholders})
        """

        symptom_values = (
            patient_id,
            *[
                input_data[column]
                for column in symptom_columns
            ]
        )

        cursor.execute(
            symptom_query,
            symptom_values
        )

        # --------------------------------------
        # SAVE PREDICTION
        # --------------------------------------

        cursor.execute("""
            INSERT INTO predictions
            (
                patient_id,
                predicted_disease,
                model_score_percent
            )
            VALUES (%s, %s, %s)
        """, (
            patient_id,
            str(prediction),
            model_score
        ))

        # --------------------------------------
        # COMMIT TRANSACTION
        # --------------------------------------

        connection.commit()

        print("Patient saved:", patient_id, flush=True)
        print("Prediction:", prediction, flush=True)

        # --------------------------------------
        # SEND RESPONSE
        # --------------------------------------

        return jsonify({
            "success": True,
            "patient_id": patient_id,
            "predicted_disease": str(prediction),
            "model_score_percent": model_score,
            "message": (
                "Experimental prediction from a "
                "synthetic-data model. "
                "This is not a medical diagnosis."
            )
        }), 200

    except Exception as e:

        if connection is not None:
            try:
                connection.rollback()
            except Exception as rollback_error:
                print("ROLLBACK ERROR:", repr(rollback_error), flush=True)

        print("PREDICTION ERROR:", repr(e), flush=True)

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

    finally:

        if cursor is not None:
            cursor.close()

        if connection is not None:
            connection.close()


# ==========================================
# 8. REGISTER ROUTES
# ==========================================

print("========== REGISTERED ROUTES ==========", flush=True)
print(app.url_map, flush=True)


# ==========================================
# 9. START SERVER
# ==========================================

if __name__ == "__main__":

    print("RUNNING FILE:", Path(__file__).resolve(), flush=True)

    print("===================================")
    print("       MEDICARE AI SERVER")
    print("===================================")

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000,
        use_reloader=False
    )
