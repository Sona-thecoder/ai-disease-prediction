import spacy
import joblib
import json
import os
import re
from fuzzywuzzy import fuzz

# Load spaCy model once
nlp = spacy.load("en_core_web_sm")

# Constants
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SYMPTOM_LIST_PATH = os.path.join(CURRENT_DIR, "..", "models", "symptom_list.pkl")
MANUAL_MAP_PATH = os.path.join(CURRENT_DIR, "manual_symptom_map.json")

# Load data
with open(MANUAL_MAP_PATH, "r") as f:
    manual_map = json.load(f)

ALL_SYMPTOMS = joblib.load(open(SYMPTOM_LIST_PATH, "rb"))

# Build a normalized synonym -> canonical map
normalized_map = {}
for canonical, synonyms in manual_map.items():
    for synonym in synonyms:
        normalized_map[synonym.lower()] = canonical

def clean_text(text):
    """Cleans input text by removing punctuation and lowercasing."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def extract_symptoms(text, fuzzy_threshold=92, debug=False):
    """
    Extract symptoms from free text using manual mapping and fuzzy matching.
    
    Args:
        text (str): User input text.
        fuzzy_threshold (int): Fuzzy matching strength (default 89).
        debug (bool): If True, prints debug information.
    
    Returns:
        List[str]: List of normalized symptoms.
    """
    cleaned_text = clean_text(text)
    doc = nlp(cleaned_text)
    extracted = set()

    # 1. Token-based and noun_chunk based manual matching
    for token in doc:
        word = token.text.strip().lower()
        if word in normalized_map:
            extracted.add(normalized_map[word])

    for chunk in doc.noun_chunks:
        phrase = chunk.text.strip().lower()
        if phrase in normalized_map:
            extracted.add(normalized_map[phrase])

    manual_matches = extracted.copy()

    # 2. Fuzzy matching to ALL_SYMPTOMS (only if not already captured)
    for symptom in ALL_SYMPTOMS:
        readable_symptom = symptom.replace("_", " ")
        score = fuzz.partial_ratio(readable_symptom, cleaned_text)
        if score >= fuzzy_threshold:
            extracted.add(symptom)

    if debug:
        print(f"\n[DEBUG] Input text: {text}")
        print(f"[DEBUG] Manual matches only: {sorted(list(manual_matches))}")
        print(f"[DEBUG] Final extracted symptoms: {sorted(list(extracted))}\n")

    return sorted(list(extracted))
