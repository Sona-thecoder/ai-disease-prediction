import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

# === Load Dataset ===
DATA_PATH = os.path.join(os.path.dirname(__file__), 'data/DiseaseAndSymptoms.csv')
df = pd.read_csv(DATA_PATH)

# === Clean Data ===
# Strip whitespace from all symptom columns
for col in df.columns:
    df[col] = df[col].astype(str).str.strip().str.lower()

# === Create symptom set ===
symptom_columns = [col for col in df.columns if col.startswith("Symptom")]
all_symptoms = set()

for col in symptom_columns:
    all_symptoms.update(df[col].dropna().unique())

# Remove 'nan' strings or blanks
all_symptoms = sorted(symptom for symptom in all_symptoms if symptom and symptom != 'nan')
print(f"Unique symptoms found: {len(all_symptoms)}")

# === Encode symptoms into binary vectors ===
def encode_symptoms(row):
    symptoms = row[symptom_columns].values
    return [1 if symptom in symptoms else 0 for symptom in all_symptoms]

X = df.apply(encode_symptoms, axis=1, result_type="expand")
X.columns = all_symptoms  # Set symptom names as column headers

# === Encode Disease Labels ===
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df['Disease'].str.strip().str.lower())

# === Train-Test Split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === Train Model ===
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# === Evaluate Model ===
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy: {accuracy:.2f}")

# === Save Model and Symptom List ===
joblib.dump(model, os.path.join(os.path.dirname(__file__), 'disease_model.pkl'))
joblib.dump(list(all_symptoms), os.path.join(os.path.dirname(__file__), 'symptom_list.pkl'))
joblib.dump(label_encoder, os.path.join(os.path.dirname(__file__), 'label_encoder.pkl'))

print("Model, symptom list, and label encoder saved successfully.")
print("Model training and saving completed successfully.")
# === Save CSV mapping files ===