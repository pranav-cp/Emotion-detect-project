import pandas as pd
import re
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("tweet_emotions.csv")

print("Dataset loaded")
print(data.head())

# Keep only major emotions to reduce imbalance
emotions = ['happiness','sadness','anger','love','surprise']
data = data[data['sentiment'].isin(emotions)]

print("\nEmotion counts:")
print(data['sentiment'].value_counts())

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text

data['content'] = data['content'].apply(clean_text)

X = data['content']
y = data['sentiment']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF
vectorizer = TfidfVectorizer(stop_words='english', max_features=6000)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = LogisticRegression(max_iter=300)
model.fit(X_train_vec, y_train)

# Predictions
y_pred = model.predict(X_test_vec)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Interactive prediction
while True:

    sentence = input("\nEnter sentence (type quit to stop): ")

    if sentence.lower() == "quit":
        break

    sentence = clean_text(sentence)

    vec = vectorizer.transform([sentence])

    prediction = model.predict(vec)

    print("Predicted Emotion:", prediction[0])