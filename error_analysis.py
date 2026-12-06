import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

data = json.load(open("data.json"))
texts = [x["Text"] for x in data]

X = np.load("emb.npy")
y = np.load("labels.npy")

idx = np.arange(len(y))
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, idx, test_size=0.2, stratify=y, random_state=42
)

clf = LogisticRegression(max_iter=1000, class_weight="balanced")
clf.fit(X_train, y_train)
pred = clf.predict(X_test)

wrong = np.where(pred != y_test)[0]
print("wrong:", len(wrong), "of", len(y_test))

for w in wrong[:20]:
    true = "spam" if y_test[w] == 1 else "ham"
    guess = "spam" if pred[w] == 1 else "ham"
    print(f"[true={true} pred={guess}]", texts[idx_test[w]][:100])


    missed_spam = int(((y_test == 1) & (pred == 0)).sum())
false_alarm = int(((y_test == 0) & (pred == 1)).sum())
print("spam->ham:", missed_spam, "ham->spam:", false_alarm)


with open("errors.txt", "w") as f:
    for w in wrong:
        true = "spam" if y_test[w] == 1 else "ham"
        guess = "spam" if pred[w] == 1 else "ham"
        f.write(f"[true={true} pred={guess}] {texts[idx_test[w]]}\n")