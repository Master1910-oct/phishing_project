import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from src.preprocess import clean_text

df = pd.read_csv("../data/spam.csv", encoding="latin-1")[["v1","v2"]]
df.columns = ["label","message"]
df["label"] = df["label"].map({"ham":0,"spam":1})
df["clean"] = df["message"].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"], test_size=0.2, stratify=df["label"]
)

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train = tfidf.fit_transform(X_train)

model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

joblib.dump(model, "../model/phishing_model.pkl")
joblib.dump(tfidf, "../model/tfidf.pkl")

print("Model trained and saved")
