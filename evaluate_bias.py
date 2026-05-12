import pandas as pd
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

base_path = r'D:\Study\6th Semester\Labs\PDC LAB\Project'

print("Loading NLTK resources...")
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
STOP_WORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    words = text.split()
    return " ".join([LEMMATIZER.lemmatize(w) for w in words if w not in STOP_WORDS])

print("Loading data...")
df = pd.read_csv(rf'{base_path}\Dataset.csv', encoding='latin-1')
# Take a sample of 50000
df_sample = df.sample(50000, random_state=42).copy()

print("Cleaning text...")
df_sample['cleaned'] = df_sample['headline_text'].apply(clean_text)

print("Loading model and vectorizer...")
model = joblib.load(rf'{base_path}\parallel_rf_model.pkl')
vectorizer = joblib.load(rf'{base_path}\tfidf_vectorizer.pkl')

print("Transforming and predicting...")
X = vectorizer.transform(df_sample['cleaned'])
preds = model.predict(X)

df_sample['prediction'] = preds
print("\nPrediction distribution:")
print(df_sample['prediction'].value_counts(normalize=True) * 100)

print("\nPrediction counts:")
print(df_sample['prediction'].value_counts())
