# train.py
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from joblib import dump

# Dataset with symptoms and diseases
data = [
    (["fever","cough","fatigue"], ["Flu"]),
    (["fever","dry cough","loss of smell"], ["COVID-19"]),
    (["runny nose","sneezing","sore throat"], ["Common Cold"]),
    (["stomach pain","diarrhea","vomiting"], ["Gastroenteritis"]),
    (["frequent urination","increased thirst","fatigue"], ["Type 2 Diabetes"]),
    (["chest pain","shortness of breath","sweating"], ["Heart Attack"]),
    (["headache","sensitivity to light","nausea"], ["Migraine"]),
    (["joint pain","stiffness","swelling"], ["Arthritis"]),
    (["itchy eyes","sneezing","runny nose"], ["Allergic Rhinitis"]),
    (["fever","night sweats","weight loss","persistent cough"], ["Tuberculosis"]),
    (["burning urination","lower abdominal pain","frequent urination"], ["Urinary Tract Infection"]),
    (["yellow skin","abdominal pain","fatigue"], ["Hepatitis"]),
    (["skin rash","joint pain","fever"], ["Dengue Fever"]),
    (["high blood pressure","headache","vision problems"], ["Hypertension"]),
    (["chest tightness","wheezing","shortness of breath"], ["Asthma"]),
    (["sudden weakness","difficulty speaking","blurred vision"], ["Stroke"]),
    (["chronic cough","phlegm","shortness of breath"], ["Chronic Bronchitis"]),
    (["night urination","fatigue","ankle swelling"], ["Chronic Kidney Disease"]),
    (["weight loss","excessive hunger","increased thirst"], ["Type 1 Diabetes"]),
    (["irregular heartbeat","dizziness","chest discomfort"], ["Arrhythmia"]),
    (["abdominal bloating","gas","indigestion"], ["Irritable Bowel Syndrome"]),
    (["numbness in feet","slow wound healing","blurred vision"], ["Diabetic Neuropathy"]),
    (["fever","skin blisters","painful rash"], ["Chickenpox"]),
    (["muscle pain","fatigue","swollen lymph nodes"], ["Mononucleosis"])
]

df = pd.DataFrame(data, columns=["symptoms","diseases"])
df['sym_text'] = df['symptoms'].apply(lambda x: " ".join(x))

# Multi-label binarizer
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(df['diseases'])

# Save symptom list
symptom_list = sorted({s for row in df['symptoms'] for s in row})
pd.DataFrame({"symptom": symptom_list}).to_csv("symptom_list.csv", index=False)

# Pipeline: CountVectorizer + OneVsRest Logistic Regression
pipeline = Pipeline([
    ('vec', CountVectorizer()),
    ('clf', OneVsRestClassifier(LogisticRegression(solver='liblinear')))
])
pipeline.fit(df['sym_text'], Y)

# Save artifacts
dump(pipeline, "model.pkl")
dump(mlb, "mlb.pkl")
print("Saved model.pkl, mlb.pkl, symptom_list.csv")
