import pandas as pd
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer

base_path = r'D:\Study\6th Semester\Labs\PDC LAB\Project'

print("Loading NLTK resources...")
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('vader_lexicon', quiet=True)
STOP_WORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()
sia = SentimentIntensityAnalyzer()

def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    words = text.split()
    return " ".join([LEMMATIZER.lemmatize(w) for w in words if w not in STOP_WORDS])

def get_vader_sentiment(text):
    score = sia.polarity_scores(text)['compound']
    if score >= 0.05:
        return 'Positive'
    elif score <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'

print("Loading data...")
df = pd.read_csv(rf'{base_path}\Dataset.csv', encoding='latin-1')
# Take a smaller sample to compute VADER quickly
df_sample = df.sample(10000, random_state=42).copy()

print("Cleaning text...")
df_sample['cleaned'] = df_sample['headline_text'].apply(clean_text)

print("Getting ground truth (VADER)...")
df_sample['true_label'] = df_sample['headline_text'].apply(get_vader_sentiment)

print("Loading model and vectorizer...")
model = joblib.load(rf'{base_path}\parallel_rf_model.pkl')
vectorizer = joblib.load(rf'{base_path}\tfidf_vectorizer.pkl')

print("Predicting...")
X = vectorizer.transform(df_sample['cleaned'])
df_sample['pred_label'] = model.predict(X)

from sklearn.metrics import accuracy_score, classification_report
acc = accuracy_score(df_sample['true_label'], df_sample['pred_label'])
print(f"\nAccuracy against VADER: {acc:.4f}")
print("\nClassification Report:")
print(classification_report(df_sample['true_label'], df_sample['pred_label']))
