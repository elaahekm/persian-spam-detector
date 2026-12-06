# persian-spam-detector

Persian SMS spam classifier: TF-IDF and bge-m3 embeddings + logistic regression.

## Data

Dataset: https://github.com/MahdiyarGHD/sms-spam-dataset (file `data.json`).
7612 messages: 5022 spam (label 1), 2590 ham (label 0).
The data is not included in this repo. Download it yourself and put `data.json` next to `train.py`.

## Results

Split: 80/20, stratified, random_state=42 (1523 test messages). Single run, so small differences may be noise.

| Model | Accuracy | Ham recall | Spam recall |
|---|---|---|---|
| TF-IDF + LogReg | 0.936 | 0.87 | 0.97 |
| TF-IDF + LogReg (class_weight=balanced) | 0.931 | 0.93 | 0.93 |
| bge-m3 embeddings + LogReg (class_weight=balanced) | 0.946 | 0.95 | 0.95 |

## API

Requirements: Ollama running with `bge-m3` pulled.

```bash
python train_bge.py   # makes emb.npy and labels.npy
python save_model.py  # makes model.joblib
uvicorn app:app --port 8000
```

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "your message"}'
```

Response: `{"label": 1, "result": "spam"}`

## Error analysis

On the 1523 test messages, the bge-m3 + LogReg (balanced) model makes 83 errors:

- 55 spam messages predicted as ham (missed spam)
- 28 ham messages predicted as spam (false alarms)

From reading the missed spam, most of them look like advertising messages written in a normal tone. This is a manual impression from reading about 10 messages, not a measured result.

Reproduce: `python error_analysis.py` (writes `errors.txt`).
