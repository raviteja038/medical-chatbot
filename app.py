# app.py
from flask import Flask, request, jsonify, render_template
import pandas as pd
from joblib import load
import numpy as np

app = Flask(__name__)

# Load trained model and MultiLabelBinarizer
model = load("model.pkl")
mlb = load("mlb.pkl")
mapping = pd.read_csv("disease_mappings.csv")

# Disease-symptom mapping
disease_sym_map = {
    "Flu": ["fever","cough","fatigue"],
    "COVID-19": ["fever","dry cough","loss of smell"],
    "Common Cold": ["runny nose","sneezing","sore throat"],
    "Gastroenteritis": ["stomach pain","diarrhea","vomiting"],
    "Type 2 Diabetes": ["frequent urination","increased thirst","fatigue"],
    "Heart Attack": ["chest pain","shortness of breath","sweating"],
    "Migraine": ["headache","sensitivity to light","nausea"],
    "Arthritis": ["joint pain","stiffness","swelling"],
    "Allergic Rhinitis": ["itchy eyes","sneezing","runny nose"],
    "Tuberculosis": ["fever","night sweats","weight loss","persistent cough"],
    "Urinary Tract Infection": ["burning urination","lower abdominal pain","frequent urination"],
    "Hepatitis": ["yellow skin","abdominal pain","fatigue"],
    "Dengue Fever": ["skin rash","joint pain","fever"],
    "Hypertension": ["high blood pressure","headache","vision problems"],
    "Asthma": ["chest tightness","wheezing","shortness of breath"],
    "Stroke": ["sudden weakness","difficulty speaking","blurred vision"],
    "Chronic Bronchitis": ["chronic cough","phlegm","shortness of breath"],
    "Chronic Kidney Disease": ["night urination","fatigue","ankle swelling"],
    "Type 1 Diabetes": ["weight loss","excessive hunger","increased thirst"],
    "Arrhythmia": ["irregular heartbeat","dizziness","chest discomfort"],
    "Irritable Bowel Syndrome": ["abdominal bloating","gas","indigestion"],
    "Diabetic Neuropathy": ["numbness in feet","slow wound healing","blurred vision"],
    "Chickenpox": ["fever","skin blisters","painful rash"],
    "Mononucleosis": ["muscle pain","fatigue","swollen lymph nodes"]
}

RED_FLAGS = {"chest pain","shortness of breath","severe bleeding","unconsciousness","severe breathlessness"}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json or {}
    user_symptoms = [s.strip().lower() for s in (data.get("symptoms") or [])]
    text = data.get("text") or " ".join(user_symptoms)

    # Emergency check
    present_flags = [s for s in user_symptoms if s in RED_FLAGS]
    if present_flags:
        return jsonify({
            "emergency": True,
            "message": f"Red-flag symptom(s) detected: {', '.join(present_flags)}. Seek immediate medical attention."
        }), 200

    # Predict probabilities
    probs = model.predict_proba([text])
    probs = np.array(probs[0]) if hasattr(probs, 'shape') and probs.ndim == 2 else np.array(probs)

    classes = list(mlb.classes_)
    pairs = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
    topk = pairs[:3]

    out = []
    for disease, p in topk:
        row = mapping[mapping['disease']==disease]
        diet = row['diet'].values[0] if not row.empty else "No diet info"
        med = row['med_suggestion'].values[0] if not row.empty else "No med suggestion"
        notes = row['notes'].values[0] if not row.empty else ""

        matching_symptoms = list(set(user_symptoms).intersection(set(disease_sym_map.get(disease, []))))

        out.append({
            "disease": disease,
            "probability": float(p),
            "diet": diet,
            "medication_suggestion": med,
            "notes": notes,
            "matching_symptoms": matching_symptoms
        })

    uncertain = out[0]['probability'] < 0.4
    message = "Model uncertain, please consult a healthcare professional." if uncertain else "Prediction generated."

    return jsonify({
        "emergency": False,
        "uncertain": uncertain,
        "message": message,
        "predictions": out
    }), 200

if __name__ == "__main__":
    app.run(debug=True, port=5000)
