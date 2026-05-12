from nltk.sentiment import SentimentIntensityAnalyzer
import nltk
nltk.download('vader_lexicon', quiet=True)
sia = SentimentIntensityAnalyzer()
print("Score for 'We got a lottery':", sia.polarity_scores("We got a lottery"))
