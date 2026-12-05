import json

import numpy as np
import requests

with open("data.json") as f:
    data = json.load(f)

texts = [x["Text"] for x in data]
labels = np.array([x["Label"] for x in data])

embs = []
for i in range(0, len(texts), 32):
    r = requests.post(
        "http://localhost:11434/api/embed",
        json={"model": "bge-m3", "input": texts[i : i + 32]},
    )
    embs.extend(r.json()["embeddings"])
    if i % 640 == 0:
        print(i, len(texts), flush=True)

np.save("emb.npy", np.array(embs))
np.save("labels.npy", labels)
print("done", len(embs))