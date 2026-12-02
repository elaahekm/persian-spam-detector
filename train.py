import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

with open("data.json") as f:
    df = pd.DataFrame(json.load(f))

print(df["Label"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    df["Text"], df["Label"], test_size=0.2, shuffle=True, stratify=df["Label"], random_state=42
)
print(len(X_train), len(X_test))

vec = TfidfVectorizer()
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(vec.fit_transform(X_train), y_train)
print("accuracy:", model.score(vec.transform(X_test), y_test))

pred = model.predict(vec.transform(X_test))
print(classification_report(y_test, pred))