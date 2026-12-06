import joblib
import requests
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
clf = joblib.load("model.joblib")


class Message(BaseModel):
    text: str


@app.post("/predict")
def predict(msg: Message):
    r = requests.post(
        "http://localhost:11434/api/embed",
        json={"model": "bge-m3", "input": [msg.text]},
    )
    emb = r.json()["embeddings"]
    label = int(clf.predict(emb)[0])
    return {"label": label, "result": "spam" if label == 1 else "ham"}