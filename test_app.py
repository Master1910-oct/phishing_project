import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import joblib
from src.preprocess import clean_text
from src.url_analysis import analyze_url

# Load the models
model_path = os.path.join(os.path.dirname(__file__), 'model', 'phishing_model.pkl')
tfidf_path = os.path.join(os.path.dirname(__file__), 'model', 'tfidf.pkl')

model = joblib.load(model_path)
tfidf = joblib.load(tfidf_path)

# Test with sample data
test_message = "Click here to verify your account"
test_url = "http://example.com/fake-bank"

text_prob = model.predict_proba(
    tfidf.transform([clean_text(test_message)])
)[0][1]

url_score = analyze_url(test_url)
final_score = (text_prob*2 + url_score)/3

result = "Phishing" if final_score > 0.6 else "Safe"
confidence = round(final_score*100, 2)

print(f"Message: {test_message}")
print(f"URL: {test_url}")
print(f"Text Probability: {text_prob}")
print(f"URL Score: {url_score}")
print(f"Result: {result}")
print(f"Confidence: {confidence}%")
