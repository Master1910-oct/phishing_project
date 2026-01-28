import joblib
from preprocess import clean_text

# Load saved files
model = joblib.load("model/phishing_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

def predict_message(message):
    cleaned = clean_text(message)
    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]
    probability = model.predict_proba(vector)[0][1]

    result = {
        "prediction": "Phishing" if prediction == 1 else "Safe",
        "confidence": round(probability * 100, 2)
    }

    return result


# Test
if __name__ == "__main__":
    msg = "Congratulations! You won a free gift. Click here now."
    print(predict_message(msg))
