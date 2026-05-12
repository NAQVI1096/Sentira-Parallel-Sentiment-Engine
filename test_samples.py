import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

base_path = r'D:\Study\6th Semester\Labs\PDC LAB\Project'

STOP_WORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    words = text.split()
    return " ".join([LEMMATIZER.lemmatize(w) for w in words if w not in STOP_WORDS])

model = joblib.load(rf'{base_path}\parallel_rf_model.pkl')
vectorizer = joblib.load(rf'{base_path}\tfidf_vectorizer.pkl')

sentences = [
    "Global markets hit record highs as inflation drops unexpectedly.",
    "New cancer treatment shows incredibly promising results in early clinical trials.",
    "Community comes together to beautifully rebuild the local park after a successful fundraiser.",
    "Tech giant announces massive bonus for all its employees this year.",
    "Australia wins world cup with amazing performance",
    "Great success in the new space mission",
    "Hero saves child from burning building",
    "Beautiful sunny weather for the weekend festival"
]

for s in sentences:
    cleaned = clean_text(s)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    print(f"Pred: {pred: <10} | Cleaned: {cleaned: <60} | Orig: {s}")
