import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
from src.preprocess import clean_text
from src.url_analysis import analyze_url

app = Flask(__name__)
CORS(app)

model_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'phishing_model.pkl')
tfidf_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'tfidf.pkl')

model = joblib.load(model_path)
tfidf = joblib.load(tfidf_path)

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()

    msg = data.get("message", "")
    url = data.get("url", "")

    text_prob = model.predict_proba(
        tfidf.transform([clean_text(msg)])
    )[0][1]

    url_score = analyze_url(url)
    final_score = (text_prob * 2 + url_score) / 3

    return jsonify({
        "text_probability": round(text_prob, 4),
        "url_score": round(url_score, 4),
        "final_prediction": "Phishing" if final_score > 0.6 else "Safe"
    })

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
