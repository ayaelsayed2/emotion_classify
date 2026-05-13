import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

df = pd.read_csv('Emotion_classify_Data.csv')

model_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english')),
    ('nb', MultinomialNB())
])

model_pipeline.fit(df['Comment'], df['Emotion'])

joblib.dump(model_pipeline, 'emotion_model.pkl')
print("Model Saved Successfully!")