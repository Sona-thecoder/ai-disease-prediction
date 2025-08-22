import pandas as pd
import joblib
from .symptom_extractor import extract_symptoms
import os

# Base directory paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_PATH = os.path.join(BASE_DIR, "models", "disease_model.pkl")
SYMPTOM_LIST_PATH = os.path.join(BASE_DIR, "models", "symptom_list.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
DATA_DIR = os.path.join(BASE_DIR, "data")

# Load model and other resources
model = joblib.load(MODEL_PATH)
SYMPTOM_LIST = joblib.load(SYMPTOM_LIST_PATH)
label_encoder = joblib.load(ENCODER_PATH)

# Load CSV mapping files
severity_df = pd.read_csv(os.path.join(DATA_DIR, "Disease_Severity.csv"))
precaution_df = pd.read_csv(os.path.join(DATA_DIR, "DiseasePrecaution.csv"))
medicine_df = pd.read_csv(os.path.join(DATA_DIR, "medicine_mapping.csv"))

# -----------------------------
# Helper Functions
# -----------------------------

def get_severity(disease):
    entry = severity_df[severity_df['Disease'].str.lower() == disease.lower()]
    if not entry.empty:
        return entry['Severity'].values[0].capitalize()
    return "Unknown"

def get_precautions(disease):
    entry = precaution_df[precaution_df['Disease'].str.lower() == disease.lower()]
    if not entry.empty:
        return entry.iloc[0].drop('Disease').dropna().tolist()
    return ["No specific precautions found."]

def get_medicines(disease):
    entry = medicine_df[medicine_df['Disease'].str.lower() == disease.lower()]
    if not entry.empty:
        return entry.iloc[0].drop('Disease').dropna().tolist()
    return ["No medicine recommendation available."]

def encode_symptoms(symptom_list):
    return [1 if symptom in symptom_list else 0 for symptom in SYMPTOM_LIST]

# -----------------------------
# Core Predictor Function
# -----------------------------

def predict_disease_response(user_input):
    print("All model symptoms:", SYMPTOM_LIST)

    # Extract and clean symptoms
    extracted_symptoms = extract_symptoms(user_input)
    print("Extracted symptoms:", extracted_symptoms)

    # Filter to valid symptoms only
    valid_symptoms = [s for s in extracted_symptoms if s in SYMPTOM_LIST]
    print("Filtered symptoms used for prediction:", valid_symptoms)

    # Encode for prediction
    encoded_vector = encode_symptoms(valid_symptoms)
    print("Encoded vector:", encoded_vector)

    if not valid_symptoms:
        return {
            "symptoms": extracted_symptoms,
            "prediction": None,
            "severity": None,
            "medicines": [],
            "precautions": [],
            "message": "Sorry, I couldn't understand your symptoms. Try rephrasing.",
            # "encoded_vector": encoded_vector
        }

    # Predict disease (encoded label)
    encoded_prediction = model.predict([encoded_vector])[0]
    prediction = label_encoder.inverse_transform([encoded_prediction])[0]

    return {
        "symptoms": extracted_symptoms,
        "prediction": prediction,
        "severity": get_severity(prediction),
        "medicines": get_medicines(prediction),
        "precautions": get_precautions(prediction),
        "message": f"Prediction complete. Detected condition: {prediction}. Stay strong! 💛",
        # "encoded_vector": encoded_vector
    }

